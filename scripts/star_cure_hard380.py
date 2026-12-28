#!/usr/bin/env python3
"""
Stage 6.5 (Step 1) — On-Policy STaR Hint-Guided Rationalization for Remaining Hard-380 Tasks.

For the remaining unsolved competitive coding tasks (`268` tasks from `tasks_hard380.jsonl`
that failed both Stage 6.3b and the Stage 6.5 diagnostic):
  1. Fetches each task's upstream verified reference solution from `KodCode/KodCode-V1`.
  2. Pass A (Unassisted baseline @ max_tokens=3072): captures each task's true on-policy
     failing / over-thinking `rejected` trace + exact 48-core sandbox `error_type` & traceback.
  3. Pass B (On-Policy STaR Rationalization): prompts `PQEP50-v2` with the problem, its exact
     failure feedback, and the reference algorithm as a hint, instructing concise `<think>`
     reasoning + a clean self-contained Python solution (`max_tokens=3072`).
  4. Re-verifies 100% of Pass B outputs in the isolated `/dev/shm` Python sandbox.
  5. Strips all hints from the saved prompt and merges with the `60` already-repaired
     Hard-380 pairs from `stage65_hard380_diag/verify_correct_pairs.jsonl` to produce
     `hard_380_cured_pairs.jsonl` + `hard_380_cured_rft.jsonl`, then uploads the
     `hard_380_cured` split (Zstd Parquet) to `brijksharma/Qwen4-Coding-Verified-Dataset`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from verify_and_correct_v2 import (  # noqa: E402
    call_chat_completion,
    extract_python_code,
    verify_solution_in_sandbox,
)

DEFAULT_SYSTEM = (
    "You are an expert Python software engineer. Write complete, clean, bug-free Python code "
    "that satisfies every specification and edge case. Return your solution inside a single "
    "```python ... ``` code block."
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch_kodcode_reference_solutions(target_ids: set[str]) -> Dict[str, str]:
    """Fetch verified reference `solution` strings from `KodCode/KodCode-V1` for `target_ids`."""
    from datasets import load_dataset

    log(f"Fetching reference solutions for {len(target_ids)} IDs from KodCode/KodCode-V1...")
    t0 = time.time()
    ds = load_dataset("KodCode/KodCode-V1", split="train", streaming=True)
    refs: Dict[str, str] = {}
    for row in ds:
        qid = str(row.get("question_id") or row.get("id") or "")
        if qid in target_ids:
            sol = str(row.get("solution") or "").strip()
            if sol:
                refs[qid] = sol
            if len(refs) >= len(target_ids):
                break
    log(f"Matched {len(refs)}/{len(target_ids)} KodCode-V1 reference solutions in {time.time() - t0:.1f}s")
    return refs


def build_star_hint_prompt(
    clean_prompt: str,
    error_type: str,
    feedback: str,
    ref_solution: str,
) -> str:
    return (
        f"{clean_prompt}\n\n"
        f"---\n"
        f"[INTERNAL HINT FOR SELF-CORRECTION — DO NOT MENTION THIS HINT IN YOUR FINAL ANSWER]\n"
        f"Your previous attempt failed with `{error_type}`:\n```\n{feedback[:600]}\n```\n\n"
        f"Verified reference algorithm:\n```python\n{ref_solution}\n```\n\n"
        f"Instructions:\n"
        f"1. Inside `<think>...</think>`, write a CONCISE, structured step-by-step derivation "
        f"(under 500 words — identify the key insight, complexity, and edge cases; do NOT ramble or mention any hint).\n"
        f"2. Immediately close `</think>` and output a clean, complete, self-contained Python solution "
        f"inside a single ```python ... ``` code block that passes all unit tests."
    )


def generate_batch(
    items: List[Tuple[str, List[Dict[str, str]]]],
    endpoint: str,
    model: str,
    max_tokens: int,
    temperature: float,
    gen_parallel: int,
) -> Dict[str, Tuple[str, str]]:
    """Run concurrent chat completions; returns `{task_id: (reasoning, content)}`."""
    out: Dict[str, Tuple[str, str]] = {}

    def _one(item: Tuple[str, List[Dict[str, str]]]) -> Tuple[str, Optional[Tuple[str, str]]]:
        tid, msgs = item
        try:
            res = call_chat_completion(
                endpoint=endpoint,
                model_name=model,
                messages=msgs,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=240.0,
            )
            return tid, res
        except Exception as e:
            return tid, ("", f"__GEN_ERROR__: {e}")

    t0 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=gen_parallel) as pool:
        for tid, res in pool.map(_one, items):
            if res is not None:
                out[tid] = res
            done += 1
            if done % 50 == 0 or done == len(items):
                log(f"  generated {done}/{len(items)} ({time.time() - t0:.1f}s)")
    return out


def verify_batch(
    tasks: List[Dict[str, Any]],
    outputs: Dict[str, Tuple[str, str]],
    sandbox_workers: int,
) -> Dict[str, Tuple[bool, str, str]]:
    """Run isolated 48-core Python sandbox verification; returns `{task_id: (passed, err_type, feedback)}`."""
    ver_inputs: List[Tuple[str, str, str]] = []
    results: Dict[str, Tuple[bool, str, str]] = {}
    for t in tasks:
        tid = t["id"]
        reasoning, content = outputs.get(tid, ("", ""))
        if content.startswith("__GEN_ERROR__"):
            results[tid] = (False, "GenTimeout", content)
            continue
        code = extract_python_code(content)
        if not code:
            results[tid] = (False, "EmptyCode", "No Python code block found (over-thinking exhausted max_tokens).")
            continue
        ver_inputs.append((tid, code, t["test_code"]))

    with concurrent.futures.ProcessPoolExecutor(max_workers=sandbox_workers) as pool:
        futs = {
            pool.submit(verify_solution_in_sandbox, code, test_code, 8.0, 1024): tid
            for tid, code, test_code in ver_inputs
        }
        for fut in concurrent.futures.as_completed(futs):
            tid = futs[fut]
            try:
                res = fut.result()
                results[tid] = (bool(res["passed"]), str(res["error_type"]), str(res["feedback"]))
            except Exception as e:
                results[tid] = (False, "SandboxError", str(e)[:400])
    return results


def publish_hard380_to_hf(out_dir: Path, pairs: List[Dict[str, Any]], hf_token: str) -> None:
    if not hf_token or not pairs:
        log("[HF] Skipping upload (no HF_TOKEN or 0 pairs).")
        return
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    stage_dir = Path("/tmp/hf_hard380_upload")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "data" / "hard_380_cured").mkdir(parents=True, exist_ok=True)

    rows = []
    for r in pairs:
        rows.append(
            {
                "id": str(r.get("id", "")),
                "source_task_id": str(r.get("source_task_id", "")),
                "source": str(r.get("source", "")),
                "cure_method": str(r.get("cure_method", "star_hint")),
                "prompt": str(r.get("prompt", "")),
                "test_code": str(r.get("test_code", "")),
                "error_type": str(r.get("error_type", "")),
                "execution_feedback": str(r.get("execution_feedback", "")),
                "rejected_reasoning": str(r.get("rejected_reasoning", "")),
                "rejected_content": str(r.get("rejected_content", "")),
                "chosen_reasoning": str(r.get("chosen_reasoning", "")),
                "chosen_content": str(r.get("chosen_content", "")),
                "chosen_model": str(r.get("chosen_model", "")),
            }
        )
    pq.write_table(
        pa.Table.from_pylist(rows),
        stage_dir / "data" / "hard_380_cured" / "train-00000-of-00001.parquet",
        compression="zstd",
    )
    stats_f = out_dir / "hard_380_cured_stats.json"
    if stats_f.exists():
        shutil.copy2(stats_f, stage_dir / "hard_380_cured_stats.json")

    api = HfApi(token=hf_token)
    api.upload_folder(
        folder_path=str(stage_dir),
        repo_id="brijksharma/Qwen4-Coding-Verified-Dataset",
        repo_type="dataset",
        commit_message=f"Add Stage 6.5 hard_380_cured split ({len(rows)} sandbox-verified STaR + repair pairs)",
    )
    log(f"Published hard_380_cured ({len(rows)} pairs) -> https://huggingface.co/datasets/brijksharma/Qwen4-Coding-Verified-Dataset")


def self_test() -> None:
    p = build_star_hint_prompt("Write f(x)", "EmptyCode", "No code", "def f(x): return x + 1")
    assert "def f(x): return x + 1" in p and "CONCISE" in p and "Write f(x)" in p
    res = verify_solution_in_sandbox("def add(a, b):\n    return a + b\n", "from solution import add\nassert add(2, 3) == 5\n")
    assert res["passed"] and res["feedback"] == "ALL_TESTS_PASSED", res
    print("star_cure_hard380.py --self-test PASSED (2/2 checks)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6.5 Step 1 — On-Policy STaR Cure for Remaining Hard-380 Tasks.")
    parser.add_argument("--tasks-file", type=Path, help="tasks_hard380.jsonl (380 tasks)")
    parser.add_argument("--diag-dir", type=Path, help="stage65_hard380_diag directory")
    parser.add_argument("--out-dir", type=Path, help="Output directory on Drive")
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", type=str, default="pqep50-v2-q5km")
    parser.add_argument("--gen-parallel", type=int, default=16)
    parser.add_argument("--sandbox-workers", type=int, default=48)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--max-chosen-reasoning-chars", type=int, default=9000)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load already-passed IDs + 60 already-repaired Hard-380 pairs from diag_dir
    passed_diag_ids: set[str] = set()
    rft_diag = args.diag_dir / "verified_rft.jsonl"
    if rft_diag.exists():
        for l in rft_diag.open("r", encoding="utf-8"):
            if l.strip():
                passed_diag_ids.add(json.loads(l)["source_task_id"])

    existing_pairs: List[Dict[str, Any]] = []
    pairs_diag = args.diag_dir / "verify_correct_pairs.jsonl"
    if pairs_diag.exists():
        for l in pairs_diag.open("r", encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                r["cure_method"] = "self_repair_6k"
                existing_pairs.append(r)

    rem_tasks: List[Dict[str, Any]] = []
    for l in args.tasks_file.open("r", encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if r["id"] not in passed_diag_ids:
            rem_tasks.append(r)
    log(f"Loaded {len(rem_tasks)} remaining unsolved tasks (+ {len(existing_pairs)} existing Hard-380 self-repair pairs)")

    # 2. Fetch KodCode-V1 reference solutions for the 268 tasks
    refs = fetch_kodcode_reference_solutions({t["id"] for t in rem_tasks})

    # 3. Pass A: Capture clean unassisted baseline failures at max_tokens=3072
    log(f"=== PASS A: Capturing clean baseline traces ({len(rem_tasks)} tasks @ max_tokens={args.max_tokens}) ===")
    pass_a_items = [
        (t["id"], [{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": t["prompt"]}])
        for t in rem_tasks
    ]
    pass_a_out = generate_batch(pass_a_items, args.endpoint, args.model, args.max_tokens, 0.6, args.gen_parallel)
    pass_a_ver = verify_batch(rem_tasks, pass_a_out, args.sandbox_workers)

    pass_a_passed = [t for t in rem_tasks if pass_a_ver[t["id"]][0]]
    need_star = [t for t in rem_tasks if not pass_a_ver[t["id"]][0] and t["id"] in refs]
    log(
        f"Pass A complete: passed_unassisted={len(pass_a_passed)} | failed_with_ref_for_STaR={len(need_star)}"
    )

    # 4. Pass B: On-Policy STaR Hint-Guided Rationalization (concise <think> + verified code!)
    log(f"=== PASS B: On-Policy STaR Rationalization ({len(need_star)} tasks @ max_tokens={args.max_tokens}) ===")
    pass_b_items = []
    for t in need_star:
        _, err_type, fb = pass_a_ver[t["id"]]
        hint_prompt = build_star_hint_prompt(t["prompt"], err_type, fb, refs[t["id"]])
        pass_b_items.append(
            (t["id"], [{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": hint_prompt}])
        )
    pass_b_out = generate_batch(pass_b_items, args.endpoint, args.model, args.max_tokens, 0.4, args.gen_parallel)
    pass_b_ver = verify_batch(need_star, pass_b_out, args.sandbox_workers)

    # 5. Collect 100% sandbox-verified STaR pairs (strip hint from prompt!)
    star_pairs: List[Dict[str, Any]] = []
    star_rft: List[Dict[str, Any]] = []
    err_counter = Counter()
    dropped_long_think = 0

    for t in need_star:
        tid = t["id"]
        ok_b, et_b, _ = pass_b_ver[tid]
        if not ok_b:
            err_counter[f"star_still_failed_{et_b}"] += 1
            continue
        ch_reas, ch_cont = pass_b_out[tid]
        if len(ch_reas) > args.max_chosen_reasoning_chars:
            dropped_long_think += 1
            continue
        # Ensure the chosen trace never leaks the word "hint" or "reference algorithm"
        if "reference algorithm" in ch_reas.lower() or "internal hint" in ch_reas.lower():
            ch_reas = ""
        rj_reas, rj_cont = pass_a_out[tid]
        if rj_cont.startswith("__GEN_ERROR__"):
            rj_cont = ""
        _, et_a, fb_a = pass_a_ver[tid]
        err_counter[f"star_cured_{et_a}"] += 1

        star_pairs.append(
            {
                "id": f"star_{tid}",
                "source_task_id": tid,
                "source": t.get("source", "kodcode"),
                "cure_method": "star_hint_verified",
                "prompt": t["prompt"],  # Clean prompt — NO hint!
                "test_code": t["test_code"],
                "error_type": et_a,
                "execution_feedback": fb_a[:800],
                "rejected_reasoning": rj_reas,
                "rejected_content": rj_cont,
                "chosen_reasoning": ch_reas,
                "chosen_content": ch_cont,
                "chosen_model": args.model,
            }
        )
        asst_msg: Dict[str, Any] = {"role": "assistant", "content": ch_cont}
        if ch_reas:
            asst_msg["reasoning_content"] = ch_reas
        star_rft.append(
            {
                "id": f"star_rft_{tid}",
                "source_task_id": tid,
                "source": t.get("source", "kodcode"),
                "cure_method": "star_hint_verified",
                "verified_passed": True,
                "messages": [
                    {"role": "system", "content": DEFAULT_SYSTEM},
                    {"role": "user", "content": t["prompt"]},
                    asst_msg,
                ],
            }
        )

    # Combine with the 60 already-repaired Hard-380 self-repair pairs (deduplicated by source_task_id)
    seen_ids = set()
    all_pairs: List[Dict[str, Any]] = []
    for p in existing_pairs + star_pairs:
        sid = p.get("source_task_id", p.get("id"))
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        all_pairs.append(p)

    pairs_path = args.out_dir / "hard_380_cured_pairs.jsonl"
    rft_path = args.out_dir / "hard_380_cured_rft.jsonl"
    with pairs_path.open("w", encoding="utf-8") as fp:
        for p in all_pairs:
            fp.write(json.dumps(p, ensure_ascii=False) + "\n")
    with rft_path.open("w", encoding="utf-8") as fr:
        for r in star_rft:
            fr.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "remaining_input_tasks": len(rem_tasks),
        "refs_matched": len(refs),
        "pass_a_unassisted_passed": len(pass_a_passed),
        "star_attempted": len(need_star),
        "star_sandbox_verified_cured": len(star_pairs),
        "dropped_long_think": dropped_long_think,
        "existing_hard380_self_repairs": len(existing_pairs),
        "total_combined_hard380_pairs": len(all_pairs),
        "breakdown": dict(sorted(err_counter.items())),
    }
    (args.out_dir / "hard_380_cured_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log("=== STAGE 6.5 STEP 1 (STaR CURE) COMPLETE ===")
    log(json.dumps(stats, indent=2))

    # Upload immediately to HF Hub!
    try:
        publish_hard380_to_hf(args.out_dir, all_pairs, os.environ.get("HF_TOKEN", ""))
    except Exception as e:
        log(f"[HF warn] Upload failed (saved safely on Drive): {e}")


if __name__ == "__main__":
    main()
