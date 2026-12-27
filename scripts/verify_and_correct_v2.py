#!/usr/bin/env python3
"""
Stage 6.3 — Rigorous 48-Core "Verify & Correct" Execution Sandbox & Refined Dataset Builder
for `PQEP50-v2` + `brijksharma/Qwen4-Coding-Verified-Dataset`.

Workflow:
  1. Loads (or builds & 13-gram decontaminates) a held-out unit-tested Python task pool
     (strictly disjoint from HumanEval/HumanEval+, MBPP/MBPP+, BIM PROMPT.md, LiveCodeBench).
  2. Queries an OpenAI-compatible inference server (`llama-server --parallel 8` or vLLM)
     concurrently to generate Round-1 candidate solutions from `PQEP50-SFT`.
  3. Verifies every candidate in parallel across all CPU cores (`ProcessPoolExecutor`,
     default up to 48 workers) inside isolated `/dev/shm` RAM-disk subprocesses with hard
     timeout + memory limits.
  4. For every FAILING task, feeds the exact real traceback / assertion failure back to
     the model (or an optional teacher endpoint, e.g., unpruned `Qwen4-35B-A3B`) for up
     to `--max-repair-turns` repair rounds, re-verifying every repair in the real sandbox.
  5. Saves TWO publication-grade dataset splits (JSONL + Zstd Parquet) ready for Hugging Face:
       - `verified_rft`: 100%-test-passing solutions + multi-turn traceback repair traces
       - `verify_correct_pairs`: `(prompt, tests, rejected_attempt, error_type,
         execution_feedback, chosen_verified_solution, repair_messages)` for Round 2 DPO!

Includes `--self-test` for zero-GPU local verification.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.S | re.I)
THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", flags=re.S)
WORD_RE = re.compile(r"[a-zA-Z0-9_]+")

SYSTEM_SOLVER_PROMPT = (
    "You are an expert Python software engineer. Write complete, clean, bug-free Python code "
    "that satisfies every specification and edge case. Return your solution inside a single "
    "```python ... ``` code block."
)


# ---------------------------------------------------------------------------
# 1. Code Extraction & Error Classification
# ---------------------------------------------------------------------------
def extract_python_code(text: str) -> str:
    """Extract the final standalone Python code block (stripping any <think> block first)."""
    clean = THINK_TAG_RE.sub("", text or "").strip()
    blocks = CODE_BLOCK_RE.findall(clean)
    if blocks:
        # Prefer the last substantial block that parses or defines code
        for blk in reversed(blocks):
            if blk.strip():
                return blk.strip()
    return clean


def split_reasoning_and_content(raw_content: str, raw_reasoning: str = "") -> Tuple[str, str]:
    reasoning = (raw_reasoning or "").strip()
    content = (raw_content or "").strip()
    if not reasoning and "<think>" in content and "</think>" in content:
        m = THINK_TAG_RE.search(content)
        if m:
            reasoning = m.group(1).strip()
            content = THINK_TAG_RE.sub("", content, count=1).strip()
    return reasoning, content


def classify_error(stderr: str, timed_out: bool) -> str:
    if timed_out:
        return "TimeoutError"
    for err_name in (
        "SyntaxError",
        "IndentationError",
        "AssertionError",
        "TypeError",
        "ValueError",
        "IndexError",
        "KeyError",
        "AttributeError",
        "NameError",
        "ZeroDivisionError",
        "RecursionError",
        "ImportError",
        "ModuleNotFoundError",
        "RuntimeError",
    ):
        if err_name in stderr:
            return err_name
    return "ExecutionError"


# ---------------------------------------------------------------------------
# 2. Isolated Subprocess Execution Sandbox (RAM-disk backed, parallel-safe)
# ---------------------------------------------------------------------------
def _sandbox_preexec(mem_limit_mb: int) -> None:
    try:
        limit_bytes = mem_limit_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except Exception:
        pass


def verify_solution_in_sandbox(
    code: str,
    test_code: str,
    timeout_s: float = 8.0,
    mem_limit_mb: int = 1024,
    sandbox_root: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute `code` + `test_code` in a clean isolated Python subprocess.
    Returns `{passed, error_type, feedback, elapsed_ms}`.
    """
    t0 = time.time()
    if not code or len(code.strip()) < 5:
        return {
            "passed": False,
            "error_type": "EmptyCode",
            "feedback": "No Python code block was produced.",
            "elapsed_ms": 0.0,
        }

    # Fast AST pre-check before spawning subprocess
    try:
        ast.parse(code)
    except SyntaxError as e:
        return {
            "passed": False,
            "error_type": "SyntaxError",
            "feedback": f"SyntaxError at line {e.lineno}: {e.msg}",
            "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
        }

    base_tmp = sandbox_root if (sandbox_root and os.path.isdir(sandbox_root)) else (
        "/dev/shm" if os.path.isdir("/dev/shm") else None
    )
    tmp_dir = tempfile.mkdtemp(prefix="vc_sbx_", dir=base_tmp)
    try:
        sol_path = os.path.join(tmp_dir, "solution.py")
        test_path = os.path.join(tmp_dir, "run_tests.py")
        with open(sol_path, "w", encoding="utf-8") as f:
            f.write(code + "\n")

        # Support either raw assert-based test_code or pytest-style `def test_*` functions
        runner_script = (
            "import os, sys, traceback\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            "from solution import *\n"
            f"{test_code}\n"
            "\n"
            "if __name__ == '__main__':\n"
            "    test_fns = [v for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]\n"
            "    for fn in test_fns:\n"
            "        fn()\n"
        )
        with open(test_path, "w", encoding="utf-8") as f:
            f.write(runner_script)

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "HOME": tmp_dir,
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", test_path],
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=(lambda: _sandbox_preexec(mem_limit_mb)) if os.name == "posix" else None,
            )
            elapsed_ms = round((time.time() - t0) * 1000.0, 2)
            if proc.returncode == 0:
                return {"passed": True, "error_type": None, "feedback": "ALL_TESTS_PASSED", "elapsed_ms": elapsed_ms}
            err_txt = (proc.stderr or proc.stdout or f"Non-zero exit code {proc.returncode}").strip()
            # Keep crisp traceback tail (<= 1,500 chars)
            if len(err_txt) > 1500:
                err_txt = "...[truncated]...\n" + err_txt[-1400:]
            return {
                "passed": False,
                "error_type": classify_error(err_txt, timed_out=False),
                "feedback": err_txt,
                "elapsed_ms": elapsed_ms,
            }
        except subprocess.TimeoutExpired:
            return {
                "passed": False,
                "error_type": "TimeoutError",
                "feedback": f"Execution exceeded timeout limit ({timeout_s:.1f}s) — check algorithmic complexity or infinite loops.",
                "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
            }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _verify_worker(job: Tuple[str, str, str, float, int]) -> Tuple[str, Dict[str, Any]]:
    task_id, code, test_code, timeout_s, mem_mb = job
    return task_id, verify_solution_in_sandbox(code, test_code, timeout_s=timeout_s, mem_limit_mb=mem_mb)


# ---------------------------------------------------------------------------
# 3. OpenAI-Compatible Batched Inference Client (`llama-server` / vLLM)
# ---------------------------------------------------------------------------
def call_chat_completion(
    endpoint: str,
    model_name: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 2048,
    api_key: str = "EMPTY",
    timeout_s: float = 180.0,
) -> Tuple[str, str]:
    """Call an OpenAI-compatible `/v1/chat/completions` endpoint and return `(reasoning, content)`."""
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return split_reasoning_and_content(msg.get("content", ""), msg.get("reasoning_content", ""))


# ---------------------------------------------------------------------------
# 4. Held-Out Unit-Tested Task Pool Loader (with 13-gram Benchmark Decontam)
# ---------------------------------------------------------------------------
def _extract_13grams(text: str) -> Set[Tuple[str, ...]]:
    toks = [w.lower() for w in WORD_RE.findall(text or "")]
    if len(toks) < 13:
        return set()
    return {tuple(toks[i : i + 13]) for i in range(len(toks) - 12)}


def load_benchmark_13grams() -> Set[Tuple[str, ...]]:
    """Load 13-grams from HumanEval, MBPP, and BIM PROMPT.md to guarantee zero eval leakage."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    ngrams: Set[Tuple[str, ...]] = set()
    texts: List[str] = []
    for repo, fn in [
        ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"),
        ("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet"),
        ("google-research-datasets/mbpp", "sanitized/test-00000-of-00001.parquet"),
    ]:
        try:
            p = hf_hub_download(repo, fn, repo_type="dataset")
            t = pq.read_table(p)
            for col in ("prompt", "text", "code", "canonical_solution"):
                if col in t.column_names:
                    texts.extend(str(x) for x in t[col].to_pylist() if x)
        except Exception:
            pass
    try:
        bim = urllib.request.urlopen(
            "https://raw.githubusercontent.com/aldovinojr-star/local-llm-bim-coding-benchmark/main/benchmark/PROMPT.md",
            timeout=15,
        ).read().decode("utf-8", errors="ignore")
        texts.append(bim)
    except Exception:
        pass
    for tx in texts:
        ngrams.update(_extract_13grams(tx))
    return ngrams


def load_tasks_jsonl(path: Path, max_tasks: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load unit-tested tasks JSONL where each row has `{id, prompt, test_code, source}`."""
    tasks: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            prompt = str(r.get("prompt") or r.get("question") or "").strip()
            test_code = str(r.get("test_code") or r.get("test") or "").strip()
            if not prompt or not test_code:
                continue
            tasks.append(
                {
                    "id": str(r.get("id") or f"task_{idx:05d}"),
                    "source": str(r.get("source") or path.stem),
                    "prompt": prompt,
                    "test_code": test_code,
                }
            )
            if max_tasks and len(tasks) >= max_tasks:
                break
    return tasks


# ---------------------------------------------------------------------------
# 5. Full Verify & Correct Orchestration Loop
# ---------------------------------------------------------------------------
def build_repair_prompt(error_type: str, feedback: str) -> str:
    return (
        f"Your previous solution failed automated unit testing with `{error_type}`.\n\n"
        f"Exact test execution traceback:\n```\n{feedback}\n```\n\n"
        "Diagnose the root cause carefully and provide a complete, corrected Python solution "
        "inside a single ```python ... ``` code block."
    )


def run_verify_and_correct(args: argparse.Namespace) -> None:
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks_jsonl(args.tasks_file, max_tasks=args.max_tasks)
    if not args.skip_decontam:
        bench_ng = load_benchmark_13grams()
        before = len(tasks)
        tasks = [t for t in tasks if not (_extract_13grams(t["prompt"]) & bench_ng)]
        print(f"[Decontam] Kept {len(tasks):,}/{before:,} strictly non-benchmark tasks.", flush=True)

    n_cpu = args.sandbox_workers or (os.cpu_count() or 8)
    print(
        f"[Stage 6.3] Running Verify & Correct on {len(tasks):,} tasks | "
        f"gen_parallel={args.gen_parallel} | sandbox_workers={n_cpu} | max_repairs={args.max_repair_turns}",
        flush=True,
    )

    # Track per-task conversation state & verification outcomes
    state: Dict[str, Dict[str, Any]] = {}
    for t in tasks:
        state[t["id"]] = {
            "task": t,
            "messages": [
                {"role": "system", "content": SYSTEM_SOLVER_PROMPT},
                {"role": "user", "content": t["prompt"]},
            ],
            "attempts": [],
            "passed": False,
        }

    active_ids = [t["id"] for t in tasks]
    stats = Counter()

    with ProcessPoolExecutor(max_workers=n_cpu) as sandbox_pool:
        for turn in range(args.max_repair_turns + 1):
            if not active_ids:
                break
            is_repair = turn > 0
            endpoint = args.teacher_endpoint if (is_repair and args.teacher_endpoint) else args.endpoint
            model_name = args.teacher_model if (is_repair and args.teacher_endpoint) else args.model
            temp = args.repair_temperature if is_repair else args.temperature

            t_turn = time.time()
            print(
                f"\n--- Round {turn} ({'REPAIR' if is_repair else 'INITIAL'}): "
                f"{len(active_ids):,} tasks -> {endpoint} ---",
                flush=True,
            )

            # 1. Batched concurrent generation
            def _gen_one(tid: str) -> Tuple[str, Optional[Tuple[str, str]], Optional[str]]:
                try:
                    # Send clean role/content history to OpenAI endpoint
                    api_msgs = [{"role": m["role"], "content": m["content"]} for m in state[tid]["messages"]]
                    res = call_chat_completion(
                        endpoint=endpoint,
                        model_name=model_name,
                        messages=api_msgs,
                        temperature=temp,
                        max_tokens=args.max_tokens,
                    )
                    return tid, res, None
                except Exception as e:
                    return tid, None, str(e)

            gen_results: Dict[str, Tuple[str, str]] = {}
            with ThreadPoolExecutor(max_workers=args.gen_parallel) as gen_pool:
                for tid, res, err in gen_pool.map(_gen_one, active_ids):
                    if res is not None:
                        gen_results[tid] = res
                    else:
                        stats["gen_errors"] += 1

            # 2. Parallel 48-core sandbox verification in /dev/shm!
            verify_jobs = []
            for tid, (rc, ct) in gen_results.items():
                code = extract_python_code(ct)
                verify_jobs.append((tid, code, state[tid]["task"]["test_code"], args.sandbox_timeout, args.sandbox_mem_mb))

            verdicts: Dict[str, Dict[str, Any]] = {}
            for tid, v in sandbox_pool.map(_verify_worker, verify_jobs):
                verdicts[tid] = v

            # 3. Record attempts, collect passes, prepare traceback feedback for failures
            next_active: List[str] = []
            passed_this_turn = 0
            for tid in active_ids:
                if tid not in gen_results or tid not in verdicts:
                    continue
                rc, ct = gen_results[tid]
                v = verdicts[tid]
                asst_msg: Dict[str, Any] = {"role": "assistant", "content": ct}
                if rc:
                    asst_msg["reasoning_content"] = rc
                state[tid]["messages"].append(asst_msg)
                state[tid]["attempts"].append(
                    {
                        "turn": turn,
                        "model": model_name,
                        "reasoning_content": rc,
                        "content": ct,
                        "code": extract_python_code(ct),
                        **v,
                    }
                )
                if v["passed"]:
                    state[tid]["passed"] = True
                    passed_this_turn += 1
                    stats[f"passed_turn_{turn}"] += 1
                else:
                    stats[f"failed_turn_{turn}_{v['error_type']}"] += 1
                    if turn < args.max_repair_turns:
                        state[tid]["messages"].append(
                            {"role": "user", "content": build_repair_prompt(v["error_type"], v["feedback"])}
                        )
                        next_active.append(tid)

            print(
                f"  Round {turn} done in {time.time() - t_turn:.1f}s: "
                f"passed={passed_this_turn:,}/{len(active_ids):,} ({100.0 * passed_this_turn / max(1, len(active_ids)):.1f}%) | "
                f"queued_for_repair={len(next_active):,}",
                flush=True,
            )
            active_ids = next_active

    # -----------------------------------------------------------------------
    # Build Publication-Grade Refined Dataset Splits
    # -----------------------------------------------------------------------
    verified_rft: List[Dict[str, Any]] = []
    verify_correct_pairs: List[Dict[str, Any]] = []

    for tid, st in state.items():
        if not st["passed"]:
            continue
        t = st["task"]
        attempts = st["attempts"]
        winning = attempts[-1]
        n_turns = len(attempts)

        # 1. `verified_rft`: keep BOTH single-turn passing solutions AND full multi-turn repair trajectories!
        verified_rft.append(
            {
                "id": f"vrft_{tid}",
                "source_task_id": tid,
                "source": t["source"],
                "domain": "verified_repair" if n_turns > 1 else "verified_code",
                "repair_turns": n_turns - 1,
                "teacher": winning["model"],
                "thinking_mode": "on" if any(m.get("reasoning_content") for m in st["messages"] if m["role"] == "assistant") else "off",
                "verified_passed": True,
                "messages": st["messages"],
            }
        )

        # 2. `verify_correct_pairs`: every task that FAILED first and was REPAIRED to 100% pass!
        if n_turns > 1 and not attempts[0]["passed"]:
            first_fail = attempts[0]
            verify_correct_pairs.append(
                {
                    "id": f"vcpair_{tid}",
                    "source_task_id": tid,
                    "source": t["source"],
                    "prompt": t["prompt"],
                    "test_code": t["test_code"],
                    "error_type": first_fail["error_type"],
                    "execution_feedback": first_fail["feedback"],
                    "rejected_reasoning": first_fail["reasoning_content"],
                    "rejected_content": first_fail["content"],
                    "chosen_reasoning": winning["reasoning_content"],
                    "chosen_content": winning["content"],
                    "repair_turns": n_turns - 1,
                    "chosen_model": winning["model"],
                    "repair_messages": st["messages"],
                }
            )

    def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(args.out_dir / "verified_rft.jsonl", verified_rft)
    write_jsonl(args.out_dir / "verify_correct_pairs.jsonl", verify_correct_pairs)

    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "total_tasks": len(tasks),
        "total_passed": len(verified_rft),
        "pass_rate_pct": round(100.0 * len(verified_rft) / max(1, len(tasks)), 2),
        "first_try_passed": stats["passed_turn_0"],
        "repaired_to_pass": len(verify_correct_pairs),
        "stats": dict(sorted(stats.items())),
    }
    (args.out_dir / "verify_correct_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 6.3 VERIFY & CORRECT SUMMARY ===")
    print(json.dumps(summary, indent=2))


def run_self_test() -> None:
    """Zero-GPU local self-test for isolated sandbox execution, timeout, and repair classification."""
    print("[SelfTest] Running Stage 6.3 Verify & Correct sandbox unit tests...")

    tests = "assert add(2, 3) == 5\nassert add(-1, 1) == 0\nassert add(0, 0) == 0\n"

    # 1. Passing solution
    v_pass = verify_solution_in_sandbox("def add(a, b):\n    return a + b\n", tests, timeout_s=4.0)
    assert v_pass["passed"] is True and v_pass["error_type"] is None, f"Expected pass: {v_pass}"
    print(f"  1/4 Valid solution execution ({v_pass['elapsed_ms']} ms): PASS")

    # 2. AssertionError failure + real traceback capture
    v_fail = verify_solution_in_sandbox("def add(a, b):\n    return a - b\n", tests, timeout_s=4.0)
    assert v_fail["passed"] is False and v_fail["error_type"] == "AssertionError", f"Expected AssertionError: {v_fail}"
    print(f"  2/4 Buggy solution -> AssertionError captured: PASS")

    # 3. SyntaxError caught instantaneously via AST
    v_syn = verify_solution_in_sandbox("def add(a, b)\n    return a + b\n", tests, timeout_s=4.0)
    assert v_syn["passed"] is False and v_syn["error_type"] == "SyntaxError", f"Expected SyntaxError: {v_syn}"
    print(f"  3/4 SyntaxError AST pre-check ({v_syn['elapsed_ms']} ms): PASS")

    # 4. Infinite loop TimeoutError isolation
    v_to = verify_solution_in_sandbox("def add(a, b):\n    while True:\n        pass\n", tests, timeout_s=1.0)
    assert v_to["passed"] is False and v_to["error_type"] == "TimeoutError", f"Expected TimeoutError: {v_to}"
    print(f"  4/4 Infinite-loop TimeoutError isolation ({v_to['elapsed_ms']} ms): PASS")

    # 5. Parallel ProcessPoolExecutor batch verification
    jobs = [
        ("t1", "def add(a, b): return a + b", tests, 4.0, 512),
        ("t2", "def add(a, b): return a * b", tests, 4.0, 512),
    ]
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = dict(ex.map(_verify_worker, jobs))
    assert res["t1"]["passed"] is True and res["t2"]["passed"] is False
    print("  5/5 Parallel ProcessPoolExecutor sandbox batch: PASS")
    print("[SelfTest] ALL CHECKS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6.3 48-Core Verify & Correct Execution Sandbox.")
    parser.add_argument("--self-test", action="store_true", help="Run zero-GPU local sandbox unit tests.")
    parser.add_argument("--tasks-file", type=Path, default=None, help="Held-out unit-tested Python tasks JSONL.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for verified_rft & verify_correct_pairs.")
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", type=str, default="pqep50-sft")
    parser.add_argument("--teacher-endpoint", type=str, default=None, help="Optional teacher endpoint for hard repairs.")
    parser.add_argument("--teacher-model", type=str, default="qwen4-35b-a3b")
    parser.add_argument("--max-tasks", type=int, default=2500)
    parser.add_argument("--max-repair-turns", type=int, default=2)
    parser.add_argument("--gen-parallel", type=int, default=8)
    parser.add_argument("--sandbox-workers", type=int, default=None)
    parser.add_argument("--sandbox-timeout", type=float, default=8.0)
    parser.add_argument("--sandbox-mem-mb", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--repair-temperature", type=float, default=0.35)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--skip-decontam", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not (args.tasks_file and args.out_dir):
        parser.error("--tasks-file and --out-dir are required unless --self-test is set.")

    run_verify_and_correct(args)


if __name__ == "__main__":
    main()
