#!/usr/bin/env python3
"""
Stage 4 (Step 4.5): Reproducible Iso-VRAM Coding Benchmark & Throughput Harness.

Evaluates any pruned or baseline Qwen4 GGUF served by `llama-server` (OpenAI-compatible
`/v1/chat/completions`) and records:
  1. Hardware & inference telemetry: model name, quantization, VRAM used (`nvidia-smi`),
     median decode tok/s, prompt-eval tok/s, and latency on a standardized coding probe.
  2. Standard automated coding suites (via EvalPlus / BigCodeBench / LiveCodeBench / BFCL):
       - HumanEval & HumanEval+ (`evalplus`)
       - MBPP & MBPP+ (`evalplus`)
       - Optional quick sanity smoke (8 stdlib coding tasks executed locally in Python)
         to catch broken templates, quantization collapse, or tokenizer bugs BEFORE
         spending hours on full suites!
  3. Aggregator mode (`--aggregate-dir`) to render a single publication-ready Iso-VRAM
     Markdown showdown table comparing 16 GB VRAM & 24 GB VRAM contenders plus BIM scores.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

SMOKE_CODING_TASKS = [
    {
        "id": "smoke_lru_cache",
        "prompt": (
            "Write a Python class `LRUCache` using only the standard library with `__init__(self, capacity: int)`, "
            "`get(self, key: int) -> int` (returns -1 if missing), and `put(self, key: int, value: int) -> None`. "
            "Return ONLY a single ```python code block."
        ),
        "test": """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
assert c.get(3) == 30
c.put(1, 11); c.put(4, 40)
assert c.get(3) == -1 and c.get(1) == 11 and c.get(4) == 40
""",
    },
    {
        "id": "smoke_merge_intervals",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that merges all overlapping or touching intervals and returns them sorted. "
            "Return ONLY a single ```python code block."
        ),
        "test": """
assert merge_intervals([]) == []
assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]
assert merge_intervals([(5, 7), (1, 4), (4, 5)]) == [(1, 7)]
""",
    },
    {
        "id": "smoke_topo_sort",
        "prompt": (
            "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` "
            "that returns a valid topological order of nodes `0..n-1` for directed edges `(u, v)` (`u` before `v`), "
            "or raises `ValueError` if a cycle exists. Return ONLY a single ```python code block."
        ),
        "test": """
order = topo_sort(4, [(0, 1), (0, 2), (1, 3), (2, 3)])
assert len(order) == 4 and set(order) == {0, 1, 2, 3}
pos = {v: i for i, v in enumerate(order)}
assert pos[0] < pos[1] < pos[3] and pos[0] < pos[2] < pos[3]
try:
    topo_sort(2, [(0, 1), (1, 0)])
    raise AssertionError("Should have raised ValueError on cycle")
except ValueError:
    pass
""",
    },
    {
        "id": "smoke_json_tool_call",
        "prompt": (
            "Write a Python function `parse_csv_totals(csv_text: str) -> dict[str, float]` using only the standard "
            "library that sums numeric `amount` values grouped by `category` from CSV text with headers `category,amount`, "
            "ignoring blank or malformed rows. Return ONLY a single ```python code block."
        ),
        "test": """
txt = "category,amount\\nsteel,10.5\\nconcrete,20\\nsteel,4.5\\nbadrow\\nconcrete,abc\\n"
out = parse_csv_totals(txt)
assert abs(out["steel"] - 15.0) < 1e-6 and abs(out["concrete"] - 20.0) < 1e-6
""",
    },
    {
        "id": "smoke_regex_semver",
        "prompt": (
            "Write a Python function `sort_semver(versions: list[str]) -> list[str]` that sorts semantic version "
            "strings like `'1.10.2'`, `'1.2.0'`, `'0.9.1'` in ascending numeric order. "
            "Return ONLY a single ```python code block."
        ),
        "test": """
assert sort_semver(["1.10.0", "1.2.9", "1.2.10", "0.9.1"]) == ["0.9.1", "1.2.9", "1.2.10", "1.10.0"]
""",
    },
    {
        "id": "smoke_binary_search_left",
        "prompt": (
            "Write a Python function `first_ge(arr: list[int], target: int) -> int` returning the smallest index `i` "
            "where `arr[i] >= target`, or `len(arr)` if none exists, in O(log n) without importing bisect. "
            "Return ONLY a single ```python code block."
        ),
        "test": """
assert first_ge([1, 2, 2, 2, 5], 2) == 1
assert first_ge([1, 2, 5], 0) == 0
assert first_ge([1, 2, 5], 9) == 3
assert first_ge([], 1) == 0
""",
    },
    {
        "id": "smoke_sql_sqlite",
        "prompt": (
            "Write a Python function `top_customers(rows: list[tuple[str, float]], k: int) -> list[tuple[str, float]]` "
            "that uses `sqlite3` in-memory to aggregate total spend per customer name and return the top `k` "
            "`(name, total)` ordered by total descending, then name ascending. Return ONLY a single ```python code block."
        ),
        "test": """
res = top_customers([("bob", 10.0), ("alice", 25.0), ("bob", 15.0), ("carol", 5.0)], 2)
assert res == [("alice", 25.0), ("bob", 25.0)]
""",
    },
    {
        "id": "smoke_diff_patch",
        "prompt": (
            "Write a Python function `find_duplicate_ids(records: list[dict]) -> list[str]` that returns a sorted list "
            "of `id` values appearing more than once across records (ignoring records missing `'id'` or with empty/whitespace IDs). "
            "Return ONLY a single ```python code block."
        ),
        "test": """
recs = [{"id": "W1"}, {"id": "W2"}, {"id": "W1"}, {"id": "  "}, {}, {"id": "W3"}, {"id": "W3"}]
assert find_duplicate_ids(recs) == ["W1", "W3"]
""",
    },
]


def query_gpu_vram_mb() -> Optional[int]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    timeout: int = 180,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are an expert software engineer. Be concise and exact."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.time() - t0
    content = data["choices"][0]["message"].get("content", "")
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        "content": content,
        "elapsed": elapsed,
        "completion_tokens": usage.get("completion_tokens", 0),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "predicted_per_second": timings.get("predicted_per_second"),
        "prompt_per_second": timings.get("prompt_per_second"),
    }


def extract_python_code(text: str) -> str:
    # Strip thinking blocks if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_coding_smoke(base_url: str, model: str) -> Dict[str, Any]:
    results = []
    passed = 0
    tok_rates = []
    prompt_rates = []

    for task in SMOKE_CODING_TASKS:
        resp = chat_completion(base_url, model, task["prompt"], max_tokens=1024, temperature=0.0)
        code = extract_python_code(resp["content"])
        if resp["predicted_per_second"]:
            tok_rates.append(float(resp["predicted_per_second"]))
        elif resp["completion_tokens"] and resp["elapsed"] > 0:
            tok_rates.append(resp["completion_tokens"] / resp["elapsed"])
        if resp["prompt_per_second"]:
            prompt_rates.append(float(resp["prompt_per_second"]))

        ok = False
        err = ""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code + "\n\n" + task["test"] + "\n")
            tmp_py = tf.name
        try:
            proc = subprocess.run(["python3", tmp_py], capture_output=True, text=True, timeout=10)
            ok = proc.returncode == 0
            err = (proc.stderr or proc.stdout).strip()[:400]
        except Exception as e:
            err = str(e)
        finally:
            try:
                os.unlink(tmp_py)
            except OSError:
                pass

        if ok:
            passed += 1
        results.append(
            {
                "id": task["id"],
                "passed": ok,
                "elapsed_s": round(resp["elapsed"], 2),
                "completion_tokens": resp["completion_tokens"],
                "error": "" if ok else err,
            }
        )
        print(f"  [{task['id']:24s}] {'PASS' if ok else 'FAIL'} ({resp['elapsed']:.1f}s)")

    tok_rates.sort()
    med_decode = tok_rates[len(tok_rates) // 2] if tok_rates else 0.0
    med_prompt = sorted(prompt_rates)[len(prompt_rates) // 2] if prompt_rates else 0.0
    return {
        "passed": passed,
        "total": len(SMOKE_CODING_TASKS),
        "pass_pct": round(100.0 * passed / len(SMOKE_CODING_TASKS), 1),
        "median_decode_tok_s": round(med_decode, 2),
        "median_prompt_tok_s": round(med_prompt, 2),
        "tasks": results,
    }


def run_evalplus_suite(base_url: str, model: str, dataset: str, out_dir: Path) -> Dict[str, Any]:
    """Run official `evalplus.evaluate` against an OpenAI-compatible llama-server endpoint."""
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = env.get("OPENAI_API_KEY", "sk-local")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "evalplus.evaluate",
        "--model",
        model,
        "--dataset",
        dataset,
        "--backend",
        "openai",
        "--base-url",
        base_url.rstrip("/"),
        "--greedy",
        "--root",
        str(out_dir),
    ]
    print(f"[EvalPlus] Running {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    log_path = out_dir / f"evalplus_{dataset}.log"
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")

    base_score = None
    plus_score = None
    for line in proc.stdout.splitlines():
        m = re.search(r"pass@1:\s*([0-9.]+)", line)
        if m:
            val = float(m.group(1))
            if base_score is None:
                base_score = val
            else:
                plus_score = val
    return {
        "dataset": dataset,
        "returncode": proc.returncode,
        "base_pass_at_1": base_score,
        "plus_pass_at_1": plus_score,
        "log_file": str(log_path),
    }


def aggregate_reports(agg_dir: Path, out_md: Path) -> None:
    rows = []
    for p in sorted(agg_dir.glob("bench_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append(d)

    lines = [
        "# Stage 4 — Iso-VRAM Coding Benchmark Showdown (`Qwen/Qwen4-35B-A3B`)",
        "",
        "| Model Variant | Quant | VRAM (GB) | Decode tok/s | Smoke (8) | HumanEval+ | MBPP+ | BIM (23) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        vram = f"{r['vram_mb'] / 1024:.1f}" if r.get("vram_mb") else "—"
        tps = f"{r.get('smoke', {}).get('median_decode_tok_s', 0):.1f}"
        smk = f"{r.get('smoke', {}).get('passed', 0)}/{r.get('smoke', {}).get('total', 8)}"
        he = r.get("evalplus_humaneval", {}).get("plus_pass_at_1")
        mb = r.get("evalplus_mbpp", {}).get("plus_pass_at_1")
        bim = r.get("bim_checks_passed")
        he_s = f"{he * 100:.1f}%" if isinstance(he, float) else "—"
        mb_s = f"{mb * 100:.1f}%" if isinstance(mb, float) else "—"
        bim_s = f"{bim}/23" if bim is not None else "—"
        lines.append(
            f"| `{r['label']}` | `{r['quant']}` | {vram} | {tps} | {smk} | {he_s} | {mb_s} | {bim_s} |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote Iso-VRAM showdown table to {out_md}")
    print("\n" + "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 Iso-VRAM Coding Benchmark Runner.")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", type=str, default="qwen4-pruned")
    parser.add_argument("--label", type=str, default="Qwen4-REAP50")
    parser.add_argument("--quant", type=str, default="Q6_K")
    parser.add_argument("--suites", nargs="+", default=["smoke"], choices=["smoke", "humaneval", "mbpp"])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--aggregate-dir", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    if args.aggregate_dir:
        aggregate_reports(args.aggregate_dir, args.out_md or (args.aggregate_dir / "iso_vram_showdown.md"))
        return

    out_path = args.out or Path(f"results/benchmarks/bench_{args.label}_{args.quant}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "label": args.label,
        "quant": args.quant,
        "model": args.model,
        "base_url": args.base_url,
        "vram_mb": query_gpu_vram_mb(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if "smoke" in args.suites:
        print(f"[Smoke] Running 8-task coding execution sanity suite on {args.label} ({args.quant})...")
        report["smoke"] = run_coding_smoke(args.base_url, args.model)
        print(
            f"[Smoke] Result: {report['smoke']['passed']}/{report['smoke']['total']} "
            f"| decode={report['smoke']['median_decode_tok_s']} tok/s | VRAM={report['vram_mb']} MiB"
        )

    if "humaneval" in args.suites:
        report["evalplus_humaneval"] = run_evalplus_suite(
            args.base_url, args.model, "humaneval", out_path.parent / f"evalplus_{args.label}_{args.quant}"
        )
    if "mbpp" in args.suites:
        report["evalplus_mbpp"] = run_evalplus_suite(
            args.base_url, args.model, "mbpp", out_path.parent / f"evalplus_{args.label}_{args.quant}"
        )

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved benchmark report to {out_path}")


if __name__ == "__main__":
    main()
