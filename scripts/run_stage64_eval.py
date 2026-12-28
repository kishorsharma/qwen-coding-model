#!/usr/bin/env python3
"""
Stage 6.4 — One-Command Held-Out Apples-to-Apples Coding Benchmark Suite (`PQEP50-v2`).

Evaluates `Qwen4-35B-A3B-Coding-PQEP50-v2-Q5_K_M.gguf` (or any GGUF) under the EXACT
same decoding & harness settings as Stage 4 (`results/iso_vram_showdown.md`):
  - `llama-server`: `-ngl 99 -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on`
    `--reasoning-format deepseek --reasoning-budget 0 -fa on`
  - Context: `16,384` tokens per slot (`-c 32768 --parallel 2` so `HumanEval` and `MBPP`
    run concurrently with mathematically identical greedy `temperature=0.0` outputs,
    cutting wall-clock time nearly in half on G4 / L4!)
  - Suites:
      1. 8-task local Python execution Smoke suite (measures single-stream decode tok/s + VRAM)
      2. Official `evalplus.evaluate` on `humaneval` (`HumanEval` + `HumanEval+`, 164 tasks)
      3. Official `evalplus.evaluate` on `mbpp` (`MBPP` + `MBPP+`, 378 tasks)
  - Emits both a structured JSON report AND a Markdown v1-vs-v2 Healing Delta Table.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_iso_vram import query_gpu_vram_mb, run_coding_smoke  # noqa: E402

# Verified Stage 4 apples-to-apples baselines from `results/iso_vram_showdown.md`
V1_BASELINES = [
    {
        "label": "Qwen4-PQEP50-v1 (Q5_K_M, Zero-Shot)",
        "tier": "16 GB",
        "vram_gib": 13.09,
        "he": 90.2,
        "he_plus": 85.4,
        "mbpp": 84.9,
        "mbpp_plus": 72.0,
    },
    {
        "label": "Qwen4-REAP50-v1 (Q5_K_M, 1-Shot FP8)",
        "tier": "16 GB",
        "vram_gib": 13.09,
        "he": 87.8,
        "he_plus": 84.8,
        "mbpp": 83.9,
        "mbpp_plus": 70.6,
    },
    {
        "label": "Qwen4-Unpruned (UD-IQ2_XS, 2-bit)",
        "tier": "16 GB",
        "vram_gib": 12.13,
        "he": 92.7,
        "he_plus": 88.4,
        "mbpp": 85.2,
        "mbpp_plus": 67.7,
    },
    {
        "label": "Qwen4-REAP25-v1 (Q5_K_M, 24 GB)",
        "tier": "24 GB",
        "vram_gib": 18.43,
        "he": 92.1,
        "he_plus": 87.2,
        "mbpp": 87.3,
        "mbpp_plus": 73.5,
    },
    {
        "label": "Qwen4-Unpruned (UD-Q3_K_XL, 24 GB)",
        "tier": "24 GB",
        "vram_gib": 18.10,
        "he": 91.5,
        "he_plus": 89.0,
        "mbpp": 88.1,
        "mbpp_plus": 73.3,
    },
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_for_health(url: str, proc: subprocess.Popen, timeout_s: int = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    log(f"llama-server READY at {url} ({time.time() - t0:.1f}s)")
                    return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def parse_evalplus_output(stdout_text: str) -> Tuple[Optional[float], Optional[float]]:
    """Extract `(base_pass_at_1, plus_pass_at_1)` floats in `[0, 1]` from EvalPlus stdout."""
    scores: List[float] = []
    for line in stdout_text.splitlines():
        m = re.search(r"pass@1:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m:
            val = float(m.group(1))
            if val > 1.0:
                val /= 100.0
            scores.append(val)
    base = scores[0] if len(scores) >= 1 else None
    plus = scores[1] if len(scores) >= 2 else None
    return base, plus


def estimate_evalplus_tokens(root_dir: Path, dataset: str) -> Dict[str, Any]:
    """Estimate output tokens (~chars / 4) from the EvalPlus generated samples JSONL."""
    ds_dir = root_dir / dataset
    if not ds_dir.exists():
        return {"samples": 0, "est_tokens": 0, "avg_est_tokens": 0.0}
    candidates = sorted(
        [p for p in ds_dir.glob("*.jsonl") if "eval_results" not in p.name and "sanitized" not in p.name],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return {"samples": 0, "est_tokens": 0, "avg_est_tokens": 0.0}
    total_chars = 0
    n = 0
    with candidates[0].open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sol = str(r.get("solution") or r.get("completion") or "")
            total_chars += len(sol)
            n += 1
    est = int(round(total_chars / 4.0))
    return {
        "file": candidates[0].name,
        "samples": n,
        "est_tokens": est,
        "avg_est_tokens": round(est / max(n, 1), 1),
    }


def run_evalplus_task(base_url: str, model: str, dataset: str, out_dir: Path) -> Dict[str, Any]:
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = env.get("OPENAI_API_KEY", "sk-local")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "evalplus.evaluate",
        "--model", model,
        "--dataset", dataset,
        "--backend", "openai",
        "--base-url", base_url.rstrip("/"),
        "--greedy",
        "--root", str(out_dir),
    ]
    t0 = time.time()
    log(f"Starting EvalPlus `{dataset}` -> {base_url}")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed_m = round((time.time() - t0) / 60.0, 2)
    combined = proc.stdout + "\n" + proc.stderr
    log_path = out_dir / f"evalplus_{dataset}.log"
    log_path.write_text(combined, encoding="utf-8")

    base_s, plus_s = parse_evalplus_output(combined)
    tok_info = estimate_evalplus_tokens(out_dir, dataset)
    log(
        f"Finished EvalPlus `{dataset}` in {elapsed_m:.1f}m | rc={proc.returncode} | "
        f"base={base_s} | plus={plus_s} | est_tok={tok_info['est_tokens']:,}"
    )
    return {
        "dataset": dataset,
        "returncode": proc.returncode,
        "elapsed_min": elapsed_m,
        "base_pass_at_1": base_s,
        "plus_pass_at_1": plus_s,
        "base_pct": round(base_s * 100.0, 1) if base_s is not None else None,
        "plus_pct": round(plus_s * 100.0, 1) if plus_s is not None else None,
        "token_stats": tok_info,
        "log_file": str(log_path),
    }


def render_delta_markdown(report: Dict[str, Any]) -> str:
    label = report["label"]
    vram_gib = round(report["vram_mb"] / 1024.0, 2) if report.get("vram_mb") else None
    he = report.get("evalplus_humaneval", {}).get("base_pct")
    he_p = report.get("evalplus_humaneval", {}).get("plus_pct")
    mb = report.get("evalplus_mbpp", {}).get("base_pct")
    mb_p = report.get("evalplus_mbpp", {}).get("plus_pct")

    def fmt(v: Optional[float]) -> str:
        return f"**{v:.1f}%**" if isinstance(v, (int, float)) else "—"

    def delta(new: Optional[float], old: float) -> str:
        if not isinstance(new, (int, float)):
            return ""
        d = new - old
        sign = "+" if d >= 0 else ""
        return f" ({sign}{d:.1f}%)"

    v1 = V1_BASELINES[0]
    lines = [
        f"## Stage 6.4 Held-Out EvalPlus Showdown: `{label}` vs. Zero-Shot v1 & Unpruned Baselines",
        "",
        "| Model Variant | VRAM Tier | GPU VRAM | **HumanEval** | **HumanEval+** | **MBPP** | **MBPP+** |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **`{label}`** | **16 GB** | "
            f"{f'{vram_gib:.2f} GiB' if vram_gib else '—'} | "
            f"{fmt(he)}{delta(he, v1['he'])} | "
            f"{fmt(he_p)}{delta(he_p, v1['he_plus'])} | "
            f"{fmt(mb)}{delta(mb, v1['mbpp'])} | "
            f"{fmt(mb_p)}{delta(mb_p, v1['mbpp_plus'])} |"
        ),
    ]
    for b in V1_BASELINES:
        lines.append(
            f"| `{b['label']}` | {b['tier']} | {b['vram_gib']:.2f} GiB | "
            f"{b['he']:.1f}% | {b['he_plus']:.1f}% | {b['mbpp']:.1f}% | {b['mbpp_plus']:.1f}% |"
        )
    lines.append("")
    lines.append(
        "> *Deltas in parentheses are vs. Zero-Shot `PQEP50-v1` (`Q5_K_M`, 128 experts, identical non-thinking greedy `EvalPlus` harness).*"
    )
    return "\n".join(lines) + "\n"


def self_test() -> None:
    sample_stdout = """
    Computing expected output...
    humaneval (base tests)
    pass@1: 0.933
    humaneval+ (base + extra tests)
    pass@1: 0.896
    """
    b, p = parse_evalplus_output(sample_stdout)
    assert b == 0.933 and p == 0.896, f"Unexpected parse: {b}, {p}"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "humaneval").mkdir()
        (root / "humaneval" / "model_eval.jsonl").write_text(
            json.dumps({"task_id": "HE/0", "solution": "x" * 400}) + "\n"
            + json.dumps({"task_id": "HE/1", "solution": "y" * 800}) + "\n",
            encoding="utf-8",
        )
        ts = estimate_evalplus_tokens(root, "humaneval")
        assert ts["samples"] == 2 and ts["est_tokens"] == 300 and ts["avg_est_tokens"] == 150.0, ts

    md = render_delta_markdown(
        {
            "label": "Qwen4-PQEP50-v2 (Q5_K_M, Healed)",
            "vram_mb": 13404,
            "evalplus_humaneval": {"base_pct": 93.3, "plus_pct": 89.6},
            "evalplus_mbpp": {"base_pct": 87.8, "plus_pct": 75.4},
        }
    )
    assert "(+3.1%)" in md and "(+4.2%)" in md and "(+3.4%)" in md, md
    print("run_stage64_eval.py --self-test PASSED (3/3 checks)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6.4 Held-Out Apples-to-Apples EvalPlus Suite.")
    parser.add_argument("--gguf", type=Path, help="Path to GGUF file (e.g. Qwen4-35B-A3B-Coding-PQEP50-v2-Q5_K_M.gguf).")
    parser.add_argument("--llama-server", type=Path, default=Path("/content/llama.cpp/build/bin/llama-server"))
    parser.add_argument("--label", type=str, default="Qwen4-PQEP50-v2 (Q5_K_M, Healed)")
    parser.add_argument("--model-name", type=str, default="qwen4-pqep50-v2-q5km")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/drive/MyDrive/qwen-coding-model/results/stage64_eval"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--suites", nargs="+", default=["smoke", "humaneval", "mbpp"], choices=["smoke", "humaneval", "mbpp"])
    parser.add_argument("--sequential", action="store_true", help="Run humaneval and mbpp sequentially (--parallel 1 -c 16384).")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.gguf or not args.gguf.exists():
        raise FileNotFoundError(f"GGUF not found: {args.gguf}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_json or (args.out_dir / "stage64_eval_pqep50_v2.json")
    server_log = args.out_dir / "stage64_eval_llama_server.log"

    both_ep = ("humaneval" in args.suites) and ("mbpp" in args.suites) and (not args.sequential)
    parallel = 2 if both_ep else 1
    ctx = 16384 * parallel

    cmd = [
        str(args.llama_server),
        "-m", str(args.gguf),
        "-ngl", "99",
        "-ot", "per_layer_token_embd=CPU",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "-c", str(ctx),
        "--parallel", str(parallel),
        "-cb",
        "-fa", "on",
        "--reasoning-format", "deepseek",
        "--reasoning-budget", "0",
        "-t", str(args.threads),
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    log("Launching llama-server: " + " ".join(cmd))
    base_url = f"http://127.0.0.1:{args.port}/v1"
    health_url = f"http://127.0.0.1:{args.port}/health"

    with server_log.open("w") as slf:
        srv = subprocess.Popen(cmd, stdout=slf, stderr=subprocess.STDOUT, start_new_session=True)

    try:
        wait_for_health(health_url, srv, timeout_s=300)
        vram_mb = query_gpu_vram_mb()
        report: Dict[str, Any] = {
            "label": args.label,
            "gguf": str(args.gguf),
            "gguf_size_gb": round(args.gguf.stat().st_size / 1e9, 2),
            "model_name": args.model_name,
            "parallel": parallel,
            "ctx_total": ctx,
            "ctx_per_slot": 16384,
            "vram_mb": vram_mb,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        if "smoke" in args.suites:
            log("Running 8-task single-stream coding smoke suite...")
            report["smoke"] = run_coding_smoke(base_url, args.model_name)
            log(
                f"Smoke: {report['smoke']['passed']}/{report['smoke']['total']} | "
                f"decode={report['smoke']['median_decode_tok_s']} tok/s | VRAM={vram_mb} MiB"
            )

        ep_root = args.out_dir / "evalplus_runs"
        ep_suites = [s for s in ("humaneval", "mbpp") if s in args.suites]
        if both_ep:
            log("Running EvalPlus `humaneval` & `mbpp` concurrently across 2 slots (16K ctx/slot, greedy)...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = {
                    ds: pool.submit(run_evalplus_task, base_url, args.model_name, ds, ep_root)
                    for ds in ep_suites
                }
                for ds, fut in futs.items():
                    report[f"evalplus_{ds}"] = fut.result()
        else:
            for ds in ep_suites:
                report[f"evalplus_{ds}"] = run_evalplus_task(base_url, args.model_name, ds, ep_root)

        md = render_delta_markdown(report)
        report["delta_markdown"] = md
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        (args.out_dir / "stage64_eval_delta.md").write_text(md, encoding="utf-8")
        print("\n" + md)
        log(f"Saved JSON report -> {out_json}")
    finally:
        log(f"Stopping llama-server (PID={srv.pid})...")
        try:
            os.killpg(os.getpgid(srv.pid), signal.SIGTERM)
        except Exception:
            srv.terminate()
        try:
            srv.wait(timeout=15)
        except Exception:
            srv.kill()


if __name__ == "__main__":
    main()
