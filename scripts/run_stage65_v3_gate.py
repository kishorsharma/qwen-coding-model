#!/usr/bin/env python3
"""
Stage 6.5 (Steps 2 & 3) — Automated Round-3 Pure-BF16 Micro-DPO (`PQEP50-v3`)
+ Resource-Saving `Q5_K_M`-Only Build + EvalPlus Go/No-Go Gate.

Strict linear execution (zero wasted GPU credits, zero disk overflow):
  1. Waits cleanly for Step 1 (`star_cure_hard380.py`) to finish and release GPU.
  2. Runs gentle Round-3 Pure-BF16 micro-DPO/RPO (`LR=1.5e-6`, `rpo_alpha=0.25`)
     from Stage 6.3c `final_dpo/` on `hard_380_cured_pairs.jsonl`.
  3. Lossless FP32->BF16 merge (`merge_pqep50_bf16.py`) -> immediately frees `qwen4_pqep50_bf16`
     -> `convert_hf_to_gguf.py --no-mtp` -> immediately frees merged BF16 dir.
  4. Quantizes ONLY `Q5_K_M` first (`pqep50_v2_imatrix.dat` + `per_layer_token_embd=q4_0`
     + `ple_conv1d=bf16`) to save ~30 min of GPU/quant/upload time before the gate.
  5. Runs apples-to-apples EvalPlus Go/No-Go Gate (`run_stage64_eval.py`) vs. `PQEP50-v2`
     (`HE=92.7%, HE+=87.8%, MBPP=85.2%, MBPP+=72.8%`):
       - PASS (`v3` improves hardened average `(HE+ + MBPP+)/2` without regressing):
           quantizes `Q4_K_M`, `Q6_K`, `Q8_0` right off `pqep50_v3_bf16.gguf`, frees BF16 GGUF,
           uploads all 4 GGUFs to `brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF`,
           and writes `stage65_gate_decision.json` with `winner="v3"`.
       - FAIL (`v3 <= v2`):
           deletes `pqep50_v3_bf16.gguf` and `v3-Q5_K_M` immediately, preserves `v2-Q5_K_M`
           on SSD, and writes `stage65_gate_decision.json` with `winner="v2"`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DRIVE_ROOT = Path("/content/drive/MyDrive/qwen-coding-model")
SCRIPTS_DIR = DRIVE_ROOT / "scripts"
LLAMA_DIR = Path("/content/llama.cpp")
LLAMA_BIN = LLAMA_DIR / "build" / "bin"

V2_BASELINE = {
    "he": 92.7,
    "he_plus": 87.8,
    "mbpp": 85.2,
    "mbpp_plus": 72.8,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: List[str], env: Optional[dict] = None) -> None:
    log("EXEC: " + " ".join(cmd))
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}")


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    sp = Path(f"/proc/{pid}/stat")
    if sp.exists():
        txt = sp.read_text(encoding="utf-8", errors="ignore")
        rp = txt.rfind(")")
        if rp != -1 and txt[rp + 2 : rp + 3] in ("Z", "X"):
            return False
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def evaluate_gate(v3_scores: Dict[str, float]) -> Dict[str, Any]:
    """
    Strict Go/No-Go Gate comparing `PQEP50-v3` against `PQEP50-v2`:
      - Hardened average = `(HE+ + MBPP+) / 2`
      - Overall 4-metric average = `(HE + HE+ + MBPP + MBPP+) / 4`
      - PASS iff `v3` improves hardened average (or ties hardened and improves overall)
        AND does not drop more than 0.6% on either hardened metric.
    """
    v2_hard = (V2_BASELINE["he_plus"] + V2_BASELINE["mbpp_plus"]) / 2.0
    v3_hard = (v3_scores["he_plus"] + v3_scores["mbpp_plus"]) / 2.0
    v2_all = sum(V2_BASELINE.values()) / 4.0
    v3_all = sum(v3_scores.values()) / 4.0

    he_p_delta = round(v3_scores["he_plus"] - V2_BASELINE["he_plus"], 2)
    mb_p_delta = round(v3_scores["mbpp_plus"] - V2_BASELINE["mbpp_plus"], 2)
    hard_delta = round(v3_hard - v2_hard, 2)
    all_delta = round(v3_all - v2_all, 2)

    passed = (
        (hard_delta > 0.0 or (hard_delta == 0.0 and all_delta > 0.0))
        and he_p_delta >= -0.6
        and mb_p_delta >= -0.6
    )
    return {
        "passed": passed,
        "winner": "v3" if passed else "v2",
        "v2_scores": V2_BASELINE,
        "v3_scores": v3_scores,
        "hardened_avg_delta": hard_delta,
        "overall_avg_delta": all_delta,
        "he_plus_delta": he_p_delta,
        "mbpp_plus_delta": mb_p_delta,
    }


def upload_v3_ggufs(gguf_dir: Path, imatrix_path: Path, eval_delta_md: str, hf_token: str) -> str:
    from huggingface_hub import HfApi

    repo_id = "brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF"
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    readme = f"""---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
datasets:
- brijksharma/Qwen4-Coding-Verified-Dataset
tags:
- qwen4
- moe
- pruning
- pqep
- coding
- gguf
- imatrix
- dpo
- star
---

# Qwen4-35B-A3B-Coding-PQEP50-v3 (STaR Hard-380 Cured · Coding Imatrix · `q4_0`-PLE GGUFs)

Round-3 STaR Hard-380 cured upgrade to [`brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v2-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v2-GGUF) — promoted after strictly passing our held-out EvalPlus Go/No-Go gate!

{eval_delta_md}

## Recommended `llama.cpp` Launch (16 GB VRAM — `Q5_K_M`)
```bash
llama-server -hf {repo_id}:Q5_K_M \\
  -ngl 99 -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on \\
  -c 65536 -fa on --reasoning-format deepseek --port 8080
```
"""
    (gguf_dir / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    if imatrix_path.exists():
        shutil.copy2(imatrix_path, gguf_dir / "pqep50_v3_imatrix.dat")

    commit = api.upload_folder(
        folder_path=str(gguf_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Publish PQEP50-v3 STaR Hard-380 Cured + Coding Imatrix + q4_0-PLE GGUFs (passed EvalPlus gate)",
    )
    return commit.commit_url


def self_test() -> None:
    g_pass = evaluate_gate({"he": 93.3, "he_plus": 88.4, "mbpp": 86.0, "mbpp_plus": 73.8})
    assert g_pass["passed"] and g_pass["winner"] == "v3", g_pass
    g_fail = evaluate_gate({"he": 92.1, "he_plus": 86.6, "mbpp": 84.9, "mbpp_plus": 72.5})
    assert not g_fail["passed"] and g_fail["winner"] == "v2", g_fail
    print("run_stage65_v3_gate.py --self-test PASSED (2/2 gate checks)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Steps 2 & 3: PQEP50-v3 Round-3 DPO + Q5_K_M-Only EvalPlus Gate.")
    parser.add_argument("--wait-step1-pid", type=int, default=0)
    parser.add_argument("--wait-reslice-pid", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN", "")
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    star_dir = DRIVE_ROOT / "datasets" / "stage65_star_cured"
    star_stats = star_dir / "hard_380_cured_stats.json"
    pairs_file = star_dir / "hard_380_cured_pairs.jsonl"
    base_pqep50 = Path("/content/qwen4_pqep50_bf16")
    v2_dpo_ckpt = DRIVE_ROOT / "checkpoints" / "pqep50_v2_dpo_r2" / "final_dpo"
    v3_dpo_dir = DRIVE_ROOT / "checkpoints" / "pqep50_v3_dpo_r3"
    v3_final_ckpt = v3_dpo_dir / "final_dpo"
    v3_merged_dir = Path("/dev/shm/pqep50_v3_merged_bf16")
    v3_bf16_gguf = Path("/content/pqep50_v3_bf16.gguf")
    v3_gguf_dir = Path("/content/pqep50_v3_ggufs")
    v3_gguf_dir.mkdir(parents=True, exist_ok=True)
    v3_q5_gguf = v3_gguf_dir / "Qwen4-35B-A3B-Coding-PQEP50-v3-Q5_K_M.gguf"
    imatrix_dat = DRIVE_ROOT / "results" / "pqep50_v2_imatrix.dat"
    v2_q5_gguf = Path("/content/pqep50_v2_ggufs/Qwen4-35B-A3B-Coding-PQEP50-v2-Q5_K_M.gguf")
    eval_out_dir = DRIVE_ROOT / "results" / "stage65_v3_eval"
    eval_json = eval_out_dir / "stage65_eval_pqep50_v3.json"

    # 1. Wait cleanly for Step 1 (STaR) & BF16 re-slicer
    while (args.wait_step1_pid > 0 and pid_alive(args.wait_step1_pid)) or not star_stats.exists():
        log("Waiting 20s for Step 1 STaR rationalization to finish & release GPU...")
        time.sleep(20)
    while (args.wait_reslice_pid > 0 and pid_alive(args.wait_reslice_pid)) or not (base_pqep50 / "pruning_manifest.json").exists():
        log("Waiting 15s for BF16 re-slicer to finish...")
        time.sleep(15)
    time.sleep(5)

    n_pairs = sum(1 for l in pairs_file.open("r", encoding="utf-8") if l.strip()) if pairs_file.exists() else 0
    log(f"=== STEP 2A: Round-3 Pure-BF16 micro-DPO/RPO on {n_pairs} Hard-380 cured pairs ===")
    if n_pairs < 20:
        raise RuntimeError(f"Too few STaR cured pairs ({n_pairs}) to train Round-3 DPO!")

    if not (v3_final_ckpt / "healing_manifest.json").exists():
        run_cmd(
            [
                sys.executable, "-u", str(SCRIPTS_DIR / "train_pqep50_r2_dpo.py"),
                "--model-dir", str(base_pqep50),
                "--sft-ckpt-dir", str(v2_dpo_ckpt),
                "--pairs-file", str(pairs_file),
                "--out-dir", str(v3_dpo_dir),
                "--max-seq-len", "6144",
                "--grad-accum", "16",
                "--epochs", "1.0",
                "--lr", "1.5e-6",
                "--beta", "0.1",
                "--rpo-alpha", "0.25",
            ],
            env=env,
        )
    else:
        log(f"Reusing existing Round-3 DPO checkpoint: {v3_final_ckpt}")

    # 2. Lossless BF16 merge -> convert_hf_to_gguf --no-mtp -> quantize ONLY Q5_K_M!
    log("=== STEP 2B: Merging Round-3 DPO -> BF16 GGUF -> Q5_K_M ONLY (Gate Build) ===")
    if not (v3_bf16_gguf.exists() and v3_bf16_gguf.stat().st_size > 50_000_000_000):
        if not (v3_merged_dir / "merge_manifest.json").exists():
            run_cmd(
                [
                    sys.executable, "-u", str(SCRIPTS_DIR / "merge_pqep50_bf16.py"),
                    "--base-dir", str(base_pqep50),
                    "--ckpt-dir", str(v3_final_ckpt),
                    "--out-dir", str(v3_merged_dir),
                ],
                env=env,
            )
        # Immediately free 73.4 GB base_pqep50 before writing 74 GB BF16 GGUF!
        shutil.rmtree(base_pqep50, ignore_errors=True)

        run_cmd(
            [
                sys.executable, str(LLAMA_DIR / "convert_hf_to_gguf.py"),
                str(v3_merged_dir),
                "--outfile", str(v3_bf16_gguf),
                "--outtype", "bf16",
                "--no-mtp",
            ],
            env=env,
        )
        # Immediately free 73.4 GB merged BF16 dir!
        shutil.rmtree(v3_merged_dir, ignore_errors=True)

    if not (v3_q5_gguf.exists() and v3_q5_gguf.stat().st_size > 18_000_000_000):
        run_cmd(
            [
                str(LLAMA_BIN / "llama-quantize"),
                "--imatrix", str(imatrix_dat),
                "--tensor-type", "per_layer_token_embd=q4_0",
                "--tensor-type", "ple_conv1d=bf16",
                str(v3_bf16_gguf),
                str(v3_q5_gguf),
                "Q5_K_M",
                "48",
            ],
            env=env,
        )
    log(f"Gate build ready: {v3_q5_gguf.name} ({v3_q5_gguf.stat().st_size / 1e9:.2f} GB)")

    # 3. STEP 3: EvalPlus Go/No-Go Gate!
    log("=== STEP 3: Running Apples-to-Apples EvalPlus Go/No-Go Gate (v3 vs v2) ===")
    run_cmd(
        [
            sys.executable, "-u", str(SCRIPTS_DIR / "run_stage64_eval.py"),
            "--gguf", str(v3_q5_gguf),
            "--label", "Qwen4-PQEP50-v3 (Q5_K_M, STaR Hard-380 Cured)",
            "--model-name", "qwen4-pqep50-v3-q5km",
            "--port", "18080",
            "--threads", "24",
            "--out-dir", str(eval_out_dir),
            "--out-json", str(eval_json),
            "--suites", "smoke", "humaneval", "mbpp",
        ],
        env=env,
    )

    rep = json.loads(eval_json.read_text(encoding="utf-8"))
    v3_scores = {
        "he": float(rep["evalplus_humaneval"]["base_pct"]),
        "he_plus": float(rep["evalplus_humaneval"]["plus_pct"]),
        "mbpp": float(rep["evalplus_mbpp"]["base_pct"]),
        "mbpp_plus": float(rep["evalplus_mbpp"]["plus_pct"]),
    }
    decision = evaluate_gate(v3_scores)
    decision["v3_eval_json"] = str(eval_json)
    decision["elapsed_min"] = round((time.time() - t0) / 60.0, 1)

    if decision["passed"]:
        log(f"GATE PASSED! v3 beats v2 (hardened delta={decision['hardened_avg_delta']:+.2f}%)! Exporting remaining quants & uploading...")
        # Free v2-Q5_K_M first (-24 GB -> ~58 GB free on SSD); stage Q8_0 in /dev/shm then move after deleting BF16 GGUF!
        v2_q5_gguf.unlink(missing_ok=True)
        for qtype in ("Q4_K_M", "Q6_K", "Q8_0"):
            final_g = v3_gguf_dir / f"Qwen4-35B-A3B-Coding-PQEP50-v3-{qtype}.gguf"
            tmp_g = Path(f"/dev/shm/Qwen4-35B-A3B-Coding-PQEP50-v3-{qtype}.gguf") if qtype == "Q8_0" else final_g
            run_cmd(
                [
                    str(LLAMA_BIN / "llama-quantize"),
                    "--imatrix", str(imatrix_dat),
                    "--tensor-type", "per_layer_token_embd=q4_0",
                    "--tensor-type", "ple_conv1d=bf16",
                    str(v3_bf16_gguf),
                    str(tmp_g),
                    qtype,
                    "48",
                ],
                env=env,
            )
        v3_bf16_gguf.unlink(missing_ok=True)
        shm_q8 = Path("/dev/shm/Qwen4-35B-A3B-Coding-PQEP50-v3-Q8_0.gguf")
        if shm_q8.exists():
            shutil.move(str(shm_q8), str(v3_gguf_dir / shm_q8.name))
        if hf_token:
            decision["hf_commit_url"] = upload_v3_ggufs(
                v3_gguf_dir, imatrix_dat, rep.get("delta_markdown", ""), hf_token
            )
        decision["winning_q5_gguf"] = str(v3_q5_gguf)
    else:
        log(f"GATE NOT PASSED (hardened delta={decision['hardened_avg_delta']:+.2f}%). Discarding v3 weights & locking PQEP50-v2 as winner!")
        v3_bf16_gguf.unlink(missing_ok=True)
        v3_q5_gguf.unlink(missing_ok=True)
        decision["winning_q5_gguf"] = str(v2_q5_gguf)

    dec_path = DRIVE_ROOT / "results" / "stage65_gate_decision.json"
    dec_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    log("=== STEPS 2 & 3 COMPLETE ===")
    log(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
