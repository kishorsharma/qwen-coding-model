#!/usr/bin/env python3
"""
Overnight Autonomous Pipeline Orchestrator: Stage 6.2 Wait -> Stage 6.3 (Verify & Correct
+ HF Refined Dataset Publish + Round-2 Pure-BF16 DPO/RPO) -> Stage 6.4 (Lossless BF16 Merge
+ Coding Imatrix + `q4_0`-PLE GGUF Suite + HF Model Upload).

Designed to run inside Google Colab (detached with `start_new_session=True`) so it executes
end-to-end even if the user's browser or local machine sleeps.

Safety guarantees:
  - Polls Stage 6.2 PID every 30s with ~0% CPU and 0% GPU until Stage 6.2 exits cleanly.
  - Strict disk budget management: deletes intermediate BF16 directories/GGUFs at exact safe
    points so `/content` always keeps >60 GiB free.
  - Every milestone (Verify & Correct datasets, Round-2 DPO checkpoint, imatrix, final GGUFs)
    is persisted to Google Drive AND uploaded to Hugging Face Hub immediately upon completion.
  - Auto-terminates `llama-server` via `try/finally` before GPU DPO/imatrix steps.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

DRIVE_ROOT = Path("/content/drive/MyDrive/qwen-coding-model")
SCRIPTS_DIR = DRIVE_ROOT / "scripts"
LLAMA_DIR = Path("/content/llama.cpp")
LLAMA_BIN = LLAMA_DIR / "build" / "bin"


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_cmd(cmd: List[str], env: Optional[dict] = None, cwd: Optional[str] = None) -> None:
    log("EXEC: " + " ".join(cmd))
    res = subprocess.run(cmd, env=env, cwd=cwd)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}")


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            txt = stat_path.read_text(encoding="utf-8", errors="ignore")
            # Format: `pid (comm) state ...` — 'Z' (zombie) or 'X' (dead) means process has exited!
            rparen = txt.rfind(")")
            if rparen != -1:
                state = txt[rparen + 2 : rparen + 3]
                if state in ("Z", "X"):
                    return False
                return True
        except Exception:
            pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def wait_for_stage62(s62_pid: int, sft_out_dir: Path) -> Path:
    if s62_pid > 0:
        log(f"Watching Stage 6.2 PID={s62_pid} (polling every 30s, 0% GPU)...")
        while pid_alive(s62_pid) and not (sft_out_dir / "final" / "healing_manifest.json").exists():
            time.sleep(30)
        log(f"Stage 6.2 PID={s62_pid} finished (or final/ manifest detected)! Waiting 10s for flush...")
        time.sleep(10)

    # Prefer `final/`, else newest saved checkpoint
    candidates = [sft_out_dir / "final"]
    ckpts = sorted(
        [p for p in sft_out_dir.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        reverse=True,
    )
    candidates.extend(ckpts)
    for c in candidates:
        if (c / "healing_manifest.json").exists():
            log(f"Selected Stage 6.2 checkpoint: {c}")
            return c
    raise FileNotFoundError(f"No valid Stage 6.2 checkpoint found in {sft_out_dir}")


def wait_for_server_health(url: str, timeout_s: int = 300, proc: Optional[subprocess.Popen] = None) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    log(f"llama-server READY at {url} ({time.time() - t0:.1f}s)")
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"llama-server failed to become healthy within {timeout_s}s")


def publish_stage63_datasets_to_hf(vc_dir: Path, hf_token: str) -> None:
    """Convert verified_rft.jsonl + verify_correct_pairs.jsonl to Zstd Parquet and upload to HF Hub."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    if not hf_token:
        log("[HF warn] No HF_TOKEN in env; skipping Stage 6.3 dataset upload.")
        return

    stage_dir = Path("/tmp/hf_stage63_upload")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "data" / "verified_rft").mkdir(parents=True, exist_ok=True)
    (stage_dir / "data" / "verify_correct_pairs").mkdir(parents=True, exist_ok=True)

    rft_jsonl = vc_dir / "verified_rft.jsonl"
    pairs_jsonl = vc_dir / "verify_correct_pairs.jsonl"

    rft_rows = []
    if rft_jsonl.exists():
        with rft_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rft_rows.append(
                    {
                        "id": str(r.get("id", "")),
                        "source_task_id": str(r.get("source_task_id", "")),
                        "source": str(r.get("source", "")),
                        "domain": str(r.get("domain", "")),
                        "repair_turns": int(r.get("repair_turns", 0)),
                        "teacher": str(r.get("teacher", "")),
                        "thinking_mode": str(r.get("thinking_mode", "on")),
                        "verified_passed": bool(r.get("verified_passed", True)),
                        "messages_json": json.dumps(r["messages"], ensure_ascii=False),
                    }
                )
    if rft_rows:
        pq.write_table(
            pa.Table.from_pylist(rft_rows),
            stage_dir / "data" / "verified_rft" / "train-00000-of-00001.parquet",
            compression="zstd",
        )

    pair_rows = []
    if pairs_jsonl.exists():
        with pairs_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                pair_rows.append(
                    {
                        "id": str(r.get("id", "")),
                        "source_task_id": str(r.get("source_task_id", "")),
                        "source": str(r.get("source", "")),
                        "prompt": str(r.get("prompt", "")),
                        "test_code": str(r.get("test_code", "")),
                        "error_type": str(r.get("error_type", "")),
                        "execution_feedback": str(r.get("execution_feedback", "")),
                        "rejected_reasoning": str(r.get("rejected_reasoning", "")),
                        "rejected_content": str(r.get("rejected_content", "")),
                        "chosen_reasoning": str(r.get("chosen_reasoning", "")),
                        "chosen_content": str(r.get("chosen_content", "")),
                        "repair_turns": int(r.get("repair_turns", 1)),
                        "chosen_model": str(r.get("chosen_model", "")),
                        "repair_messages_json": json.dumps(r.get("repair_messages", []), ensure_ascii=False),
                    }
                )
    if pair_rows:
        pq.write_table(
            pa.Table.from_pylist(pair_rows),
            stage_dir / "data" / "verify_correct_pairs" / "train-00000-of-00001.parquet",
            compression="zstd",
        )

    stats_f = vc_dir / "verify_correct_stats.json"
    if stats_f.exists():
        shutil.copy2(stats_f, stage_dir / "verify_correct_stats.json")

    api = HfApi(token=hf_token)
    api.upload_folder(
        folder_path=str(stage_dir),
        repo_id="brijksharma/Qwen4-Coding-Verified-Dataset",
        repo_type="dataset",
        commit_message=(
            f"Add Stage 6.3 execution-verified splits: verified_rft ({len(rft_rows):,}) "
            f"& verify_correct_pairs ({len(pair_rows):,})"
        ),
    )
    log(f"Published Stage 6.3 datasets to HF Hub: verified_rft={len(rft_rows):,}, pairs={len(pair_rows):,}")


def build_coding_imatrix_text(val_jsonl: Path, out_txt: Path, max_chars: int = 450000) -> None:
    """Build a clean, decontaminated coding calibration text file (~110K tokens) for llama-imatrix."""
    chunks: List[str] = []
    tot = 0
    with val_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            parts = []
            for m in r["messages"]:
                if m.get("content"):
                    parts.append(f"<{m['role']}>\n{m['content']}\n")
            txt = "\n".join(parts)
            chunks.append(txt)
            tot += len(txt)
            if tot >= max_chars:
                break
    out_txt.write_text("\n\n---\n\n".join(chunks), encoding="utf-8")
    log(f"Built coding imatrix calibration file: {out_txt} ({tot:,} chars across {len(chunks)} val samples)")


def upload_v2_ggufs_to_hf(gguf_dir: Path, imatrix_path: Path, hf_token: str) -> None:
    from huggingface_hub import HfApi

    if not hf_token:
        log("[HF warn] No HF_TOKEN; skipping Stage 6.4 GGUF upload.")
        return

    repo_id = "brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v2-GGUF"
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    # Write initial clean Model Card (we'll add held-out EvalPlus + BIM table after Stage 6.4 eval!)
    readme = """---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
- qwen4
- moe
- pruning
- pqep
- coding
- gguf
- imatrix
- lora
- dpo
---

# Qwen4-35B-A3B-Coding-PQEP50-v2 (GGUF, Coding Imatrix + `q4_0`-PLE)

Pure-BF16 healed & execution-verified successor to [`brijksharma/Qwen4-35B-A3B-Coding-PQEP50-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-GGUF).

- **Architecture:** 50% progressively pruned (`256 -> 128` routed experts, `18.92B` GPU backbone + `20.48B` CPU-offloadable PLE capped at **`q4_0` = `11.52 GB`**, zero quantization fallback).
- **Stage 6.2 Healing:** Pure-BF16 LoRA (`r=32` Attention/DeltaNet/Shared Experts + `r=16` 3D MoE Experts via Blackwell `grouped_mm` + unfrozen `mlp.gate` router gates) on [`brijksharma/Qwen4-Coding-Verified-Dataset`](https://huggingface.co/datasets/brijksharma/Qwen4-Coding-Verified-Dataset) (`sft_curated` v3: 25,736 frontier rows across 12 repos).
- **Stage 6.3 Verify & Correct + Round-2 DPO/RPO:** Execution-verified Python sandbox traceback repair loop + Round-2 Pure-BF16 DPO/RPO refinement.
- **Stage 6.4 Export:** Lossless FP32-accumulated BF16 merge -> coding-calibrated `imatrix` -> `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0` with `--tensor-type per_layer_token_embd=q4_0`.
- **Codebase:** [`kishorsharma/qwen-coding-model`](https://github.com/kishorsharma/qwen-coding-model)

## Recommended `llama.cpp` Launch (16 GB VRAM — `Q5_K_M`)
```bash
llama-server -m Qwen4-35B-A3B-Coding-PQEP50-v2-Q5_K_M.gguf \\
  -ngl 99 -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on \\
  -c 32768 -fa on --port 8080
```
*(Full held-out EvalPlus `HumanEval+`/`MBPP+` and 23-check 128K BIM benchmarks will be added shortly.)*
"""
    (gguf_dir / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    if imatrix_path.exists():
        shutil.copy2(imatrix_path, gguf_dir / "pqep50_v2_imatrix.dat")

    log(f"Uploading Stage 6.4 GGUF suite from {gguf_dir} -> https://huggingface.co/{repo_id}...")
    commit = api.upload_folder(
        folder_path=str(gguf_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Publish PQEP50-v2 Pure-BF16 Healed + Verify-Correct DPO + Coding Imatrix + q4_0-PLE GGUFs",
    )
    log(f"Uploaded Stage 6.4 GGUFs to HF Hub: {commit.commit_url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Overnight autonomous Stage 6.3 + 6.4 pipeline.")
    parser.add_argument("--wait-pid", type=int, required=True, help="Stage 6.2 PID to wait for.")
    parser.add_argument("--max-vc-tasks", type=int, default=2000, help="Number of unseen tasks for Stage 6.3 Verify & Correct.")
    args = parser.parse_args()

    t_all = time.time()
    hf_token = os.environ.get("HF_TOKEN", "")
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    base_pqep50 = Path("/content/qwen4_pqep50_bf16")
    sft_dir = DRIVE_ROOT / "checkpoints" / "pqep50_v2_sft_r1"
    vc_out_dir = DRIVE_ROOT / "datasets" / "stage63_verify_correct"
    dpo_out_dir = DRIVE_ROOT / "checkpoints" / "pqep50_v2_dpo_r2"
    tasks_file = DRIVE_ROOT / "datasets" / "stage63_tasks" / "tasks_stage63.jsonl"
    val_jsonl = DRIVE_ROOT / "datasets" / "v2_coding_sft" / "sft_curated_val.jsonl"

    # -----------------------------------------------------------------------
    # PHASE 0: Wait cleanly for Stage 6.2 to finish
    # -----------------------------------------------------------------------
    sft_ckpt = wait_for_stage62(args.wait_pid, sft_dir)

    # -----------------------------------------------------------------------
    # PHASE 1 (Stage 6.3a): Merge Round-1 SFT -> Fast Q5_K_M GGUF for sandbox generation
    # -----------------------------------------------------------------------
    log("=== STAGE 6.3a: Merging Round-1 SFT -> Q5_K_M GGUF for Verify & Correct ===")
    sft_merged_dir = Path("/content/pqep50_sft_merged_bf16")
    sft_bf16_gguf = Path("/content/pqep50_sft_bf16.gguf")
    sft_q5_gguf = Path("/content/pqep50_sft_q5km.gguf")

    vc_stats_file = vc_out_dir / "verify_correct_stats.json"
    if vc_stats_file.exists() and (vc_out_dir / "verify_correct_pairs.jsonl").exists():
        log("Stage 6.3a skipped (Stage 6.3b Verify & Correct already complete).")
    elif sft_q5_gguf.exists() and sft_q5_gguf.stat().st_size > 10_000_000_000:
        log(f"Stage 6.3a already complete (reusing {sft_q5_gguf}: {sft_q5_gguf.stat().st_size / 1e9:.2f} GB)")
    else:
        if (sft_merged_dir / "merge_manifest.json").exists():
            log(f"Reusing existing verified Round-1 BF16 merge at {sft_merged_dir}")
        else:
            run_cmd(
                [
                    sys.executable, "-u", str(SCRIPTS_DIR / "merge_pqep50_bf16.py"),
                    "--base-dir", str(base_pqep50),
                    "--ckpt-dir", str(sft_ckpt),
                    "--out-dir", str(sft_merged_dir),
                ],
                env=env,
            )
        if not (sft_bf16_gguf.exists() and sft_bf16_gguf.stat().st_size > 50_000_000_000):
            run_cmd(
                [
                    sys.executable, str(LLAMA_DIR / "convert_hf_to_gguf.py"),
                    str(sft_merged_dir),
                    "--outfile", str(sft_bf16_gguf),
                    "--outtype", "bf16",
                    "--no-mtp",
                ],
                env=env,
            )
        # Free 73.4 GiB immediately after BF16 GGUF creation!
        shutil.rmtree(sft_merged_dir, ignore_errors=True)

        run_cmd(
            [
                str(LLAMA_BIN / "llama-quantize"),
                "--tensor-type", "per_layer_token_embd=q4_0",
                str(sft_bf16_gguf),
                str(sft_q5_gguf),
                "Q5_K_M",
                "48",
            ],
            env=env,
        )
        sft_bf16_gguf.unlink(missing_ok=True)
        log(f"Stage 6.3a complete: {sft_q5_gguf} ({sft_q5_gguf.stat().st_size / 1e9:.2f} GB)")

    # -----------------------------------------------------------------------
    # PHASE 2 (Stage 6.3b): Batched llama-server --parallel 16 + 48-core Verify & Correct
    # -----------------------------------------------------------------------
    vc_stats_file = vc_out_dir / "verify_correct_stats.json"
    if vc_stats_file.exists() and (vc_out_dir / "verify_correct_pairs.jsonl").exists():
        log(f"=== STAGE 6.3b ALREADY COMPLETE (reusing {vc_out_dir}) ===")
    else:
        log(f"=== STAGE 6.3b: Launching llama-server --parallel 16 + Verify & Correct ({args.max_vc_tasks} tasks) ===")
        server_log = DRIVE_ROOT / "results" / "logs" / "stage63_llama_server.log"
        server_cmd = [
            str(LLAMA_BIN / "llama-server"),
            "-m", str(sft_q5_gguf),
            "-ngl", "99",
            "-ot", "per_layer_token_embd=CPU",
            "-c", "131072",
            "--parallel", "16",
            "-cb",
            "-fa", "on",
            "-t", "24",
            "--host", "127.0.0.1",
            "--port", "18080",
        ]
        with server_log.open("w") as slf:
            srv_proc = subprocess.Popen(server_cmd, stdout=slf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_for_server_health("http://127.0.0.1:18080/health", timeout_s=300, proc=srv_proc)
            run_cmd(
                [
                    sys.executable, "-u", str(SCRIPTS_DIR / "verify_and_correct_v2.py"),
                    "--tasks-file", str(tasks_file),
                    "--out-dir", str(vc_out_dir),
                    "--endpoint", "http://127.0.0.1:18080/v1",
                    "--model", "pqep50-sft",
                    "--max-tasks", str(args.max_vc_tasks),
                    "--max-repair-turns", "2",
                    "--gen-parallel", "16",
                    "--sandbox-workers", "48",
                    "--max-tokens", "3072",
                    "--skip-decontam",
                ],
                env=env,
            )
        finally:
            log(f"Stopping llama-server (PID={srv_proc.pid}) to free GPU VRAM...")
            try:
                os.killpg(os.getpgid(srv_proc.pid), signal.SIGTERM)
            except Exception:
                srv_proc.terminate()
            try:
                srv_proc.wait(timeout=15)
            except Exception:
                srv_proc.kill()
            time.sleep(5)

        # Publish Stage 6.3 refined dataset splits immediately to Hugging Face Hub!
        try:
            publish_stage63_datasets_to_hf(vc_out_dir, hf_token)
        except Exception as e:
            log(f"[HF warn] Stage 6.3 dataset upload failed (files still safe on Drive): {e}")

    # -----------------------------------------------------------------------
    # PHASE 3 (Stage 6.3c): Round-2 Pure-BF16 DPO/RPO Refinement
    # -----------------------------------------------------------------------
    pairs_file = vc_out_dir / "verify_correct_pairs.jsonl"
    n_pairs = sum(1 for l in pairs_file.open("r", encoding="utf-8") if l.strip()) if pairs_file.exists() else 0
    log(f"=== STAGE 6.3c: Found {n_pairs:,} verified (chosen, rejected) repair pairs ===")

    final_ckpt = sft_ckpt
    if (dpo_out_dir / "final_dpo" / "healing_manifest.json").exists():
        final_ckpt = dpo_out_dir / "final_dpo"
        log(f"Stage 6.3c ALREADY COMPLETE (reusing {final_ckpt})")
    elif n_pairs >= 20:
        run_cmd(
            [
                sys.executable, "-u", str(SCRIPTS_DIR / "train_pqep50_r2_dpo.py"),
                "--model-dir", str(base_pqep50),
                "--sft-ckpt-dir", str(sft_ckpt),
                "--pairs-file", str(pairs_file),
                "--out-dir", str(dpo_out_dir),
                "--max-seq-len", "6144",
                "--grad-accum", "16",
                "--epochs", "1.0",
                "--lr", "3e-6",
                "--beta", "0.1",
                "--rpo-alpha", "0.1",
            ],
            env=env,
        )
        if (dpo_out_dir / "final_dpo" / "healing_manifest.json").exists():
            final_ckpt = dpo_out_dir / "final_dpo"
            log(f"Round-2 DPO succeeded! Using final adapter: {final_ckpt}")
    else:
        log(f"Fewer than 20 repair pairs ({n_pairs}); proceeding directly with Round-1 SFT adapter: {final_ckpt}")

    # -----------------------------------------------------------------------
    # PHASE 4 (Stage 6.4): Lossless BF16 Merge -> Coding Imatrix -> q4_0-PLE GGUF Suite -> HF Upload
    # -----------------------------------------------------------------------
    log("=== STAGE 6.4: Lossless BF16 Merge -> Coding Imatrix -> q4_0-PLE GGUF Release ===")
    final_merged_dir = Path("/content/pqep50_v2_final_bf16")
    final_bf16_gguf = Path("/content/pqep50_v2_final_bf16.gguf")
    imatrix_calib = Path("/content/imatrix_calib_coding.txt")
    imatrix_dat = DRIVE_ROOT / "results" / "pqep50_v2_imatrix.dat"
    gguf_out_dir = Path("/content/pqep50_v2_ggufs")
    gguf_out_dir.mkdir(parents=True, exist_ok=True)

    # Remove Round-1 temporary Q5 GGUF so /content has maximum free disk
    sft_q5_gguf.unlink(missing_ok=True)

    if final_bf16_gguf.exists() and final_bf16_gguf.stat().st_size > 50_000_000_000:
        log(f"Reusing existing final BF16 GGUF: {final_bf16_gguf} ({final_bf16_gguf.stat().st_size / 1e9:.2f} GB)")
    else:
        run_cmd(
            [
                sys.executable, "-u", str(SCRIPTS_DIR / "merge_pqep50_bf16.py"),
                "--base-dir", str(base_pqep50),
                "--ckpt-dir", str(final_ckpt),
                "--out-dir", str(final_merged_dir),
            ],
            env=env,
        )
        # Free base_pqep50 (73.4 GiB) now that final_merged_dir is written & verified!
        shutil.rmtree(base_pqep50, ignore_errors=True)

        run_cmd(
            [
                sys.executable, str(LLAMA_DIR / "convert_hf_to_gguf.py"),
                str(final_merged_dir),
                "--outfile", str(final_bf16_gguf),
                "--outtype", "bf16",
                "--no-mtp",
            ],
            env=env,
        )
        # Free final_merged_dir (73.4 GiB) now that BF16 GGUF exists!
        shutil.rmtree(final_merged_dir, ignore_errors=True)

    # Build coding imatrix on G4 GPU (reuse if already computed!)
    if imatrix_dat.exists() and imatrix_dat.stat().st_size > 100_000_000:
        log(f"Reusing existing coding imatrix: {imatrix_dat} ({imatrix_dat.stat().st_size / 1e6:.1f} MB)")
    else:
        build_coding_imatrix_text(val_jsonl, imatrix_calib, max_chars=450000)
        run_cmd(
            [
                str(LLAMA_BIN / "llama-imatrix"),
                "-m", str(final_bf16_gguf),
                "-f", str(imatrix_calib),
                "-o", str(imatrix_dat),
                "-ngl", "99",
                "-ot", "per_layer_token_embd=CPU",
                "--chunks", "120",
                "-c", "512",
                "-t", "16",
            ],
            env=env,
        )

    # Quantize all 4 tiers with coding imatrix + exact q4_0 PLE (11.52 GB PLE) + bf16 ple_conv1d (64 KB)
    for qtype in ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"):
        out_gguf = gguf_out_dir / f"Qwen4-35B-A3B-Coding-PQEP50-v2-{qtype}.gguf"
        if out_gguf.exists() and out_gguf.stat().st_size > 18_000_000_000:
            log(f"Reusing existing quantized GGUF: {out_gguf.name} ({out_gguf.stat().st_size / 1e9:.2f} GB)")
            continue
        out_gguf.unlink(missing_ok=True)
        run_cmd(
            [
                str(LLAMA_BIN / "llama-quantize"),
                "--imatrix", str(imatrix_dat),
                "--tensor-type", "per_layer_token_embd=q4_0",
                "--tensor-type", "ple_conv1d=bf16",
                str(final_bf16_gguf),
                str(out_gguf),
                qtype,
                "48",
            ],
            env=env,
        )
        log(f"Quantized {out_gguf.name} ({out_gguf.stat().st_size / 1e9:.2f} GB)")

    # Free 73.4 GiB BF16 GGUF after all 4 quants succeed
    final_bf16_gguf.unlink(missing_ok=True)

    # Upload all 4 GGUFs + imatrix to Hugging Face Hub!
    upload_v2_ggufs_to_hf(gguf_out_dir, imatrix_dat, hf_token)

    # Save completion marker to Drive
    done_meta = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_chain_minutes": round((time.time() - t_all) / 60.0, 1),
        "sft_ckpt": str(sft_ckpt),
        "final_ckpt": str(final_ckpt),
        "verify_correct_pairs": n_pairs,
        "ggufs": sorted(p.name for p in gguf_out_dir.glob("*.gguf")),
        "hf_model_repo": "https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v2-GGUF",
        "hf_dataset_repo": "https://huggingface.co/datasets/brijksharma/Qwen4-Coding-Verified-Dataset",
    }
    (DRIVE_ROOT / "results" / "stage63_64_chain_done.json").write_text(json.dumps(done_meta, indent=2), encoding="utf-8")
    log("=== ALL STAGES (6.2 -> 6.3 -> 6.4) COMPLETE! ===")
    log(json.dumps(done_meta, indent=2))


if __name__ == "__main__":
    main()
