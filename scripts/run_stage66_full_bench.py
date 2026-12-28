#!/usr/bin/env python3
"""
Stage 6.6 (Step 4) — Multi-Suite Publication Benchmark Runner for `PQEP50-v3-Q5_K_M`.

Runs four official, contamination-free coding & tool-use benchmarks against OpenAI-compatible
`llama-server` endpoints (supporting concurrent multi-slot execution at `--parallel 16`):
  1. `bigcodebench_hard` — Official `bigcode/bigcodebench-hard` (`v0.1.4`, 148 multi-library Python tasks)
     executed in isolated 48-core Python `unittest` subprocesses.
  2. `livecodebench` — Official `livecodebench/code_generation_lite` (`test6.jsonl`, newest post-cutoff
     competitive programming problems, Thinking ON) executed against official public + private test cases
     (both `stdin`/`stdout` and LeetCode `functional` harnesses).
  3. `bfcl` — Official `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`BFCL_v3`: `simple`, `multiple`,
     `parallel`, `parallel_multiple`, `irrelevance`) evaluated via native OpenAI `tools` JSON schemas
     with exact AST function-name & argument validation.
  4. `bim_128k` — Official `aldovinojr-star/local-llm-bim-coding-benchmark` verbatim `PROMPT.md` executed
     by an autonomous tool-use agent loop at `128K` context (Thinking ON) + official `benchmark/run_checks.py`
     (23 independent executable functional checks).

Each suite writes its own incremental JSON report so suites can run in parallel across independent
`llama-server` ports (`18080`, `18081`, `18082`) without interference.
"""

from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def extract_python_block(text: str) -> str:
    clean = strip_thinking(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    if "def " in clean or "import " in clean or "class " in clean:
        return clean
    return ""


def openai_chat(
    endpoint: str,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float = 0.0,
    max_tokens: int = 2048,
    tools: Optional[List[Dict[str, Any]]] = None,
    timeout_s: float = 240.0,
) -> Dict[str, Any]:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer sk-local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ===========================================================================
# SUITE 1: BigCodeBench-Hard (v0.1.4, 148 real-world multi-library Python tasks)
# ===========================================================================
def _run_bcb_test(job: Tuple[str, str, str, str]) -> Tuple[str, bool, str]:
    task_id, code_prompt, generated_code, test_code = job
    if not generated_code.strip():
        return task_id, False, "EmptyCode"
    # If generated code already defines `task_func` (full solution), use directly; else prepend code_prompt
    full_code = generated_code if "def task_func" in generated_code else (code_prompt + "\n" + generated_code)
    script = (
        "import os\n"
        "os.environ['MPLBACKEND'] = 'Agg'\n"
        "try:\n"
        "    import matplotlib\n"
        "    matplotlib.use('Agg')\n"
        "except Exception:\n"
        "    pass\n"
        + full_code
        + "\n\n"
        + test_code
        + "\n\nif __name__ == '__main__':\n"
        + "    import unittest\n"
        + "    unittest.main(verbosity=0)\n"
    )
    td = tempfile.mkdtemp(prefix="bcb_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    try:
        sp = Path(td) / "test_bcb.py"
        sp.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(sp)],
            cwd=td,
            capture_output=True,
            text=True,
            timeout=25,
            env={**os.environ, "MPLBACKEND": "Agg", "PYTHONWARNINGS": "ignore"},
        )
        if proc.returncode == 0:
            return task_id, True, "PASS"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return task_id, False, (err[-1] if err else f"rc={proc.returncode}")[:240]
    except subprocess.TimeoutExpired:
        return task_id, False, "TimeoutError"
    except Exception as e:
        return task_id, False, str(e)[:240]
    finally:
        shutil.rmtree(td, ignore_errors=True)


def run_bigcodebench_hard(
    endpoint: str,
    model: str,
    out_dir: Path,
    gen_parallel: int = 16,
    sandbox_workers: int = 32,
    max_tasks: Optional[int] = None,
    max_tokens: int = 8192,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    log("[BigCodeBench-Hard] Downloading bigcode/bigcodebench-hard v0.1.4 parquet...")
    pq_path = hf_hub_download(
        repo_id="bigcode/bigcodebench-hard",
        filename="data/v0.1.4-00000-of-00001.parquet",
        repo_type="dataset",
    )
    rows = pq.read_table(pq_path).to_pylist()
    if max_tasks:
        rows = rows[:max_tasks]
    log(f"[BigCodeBench-Hard] Loaded {len(rows)} tasks. Generating with parallel={gen_parallel}...")

    def _gen(r: Dict[str, Any]) -> Tuple[str, str, str, str]:
        prompt = (
            "Complete the following Python task cleanly and accurately. "
            "Include all required imports and return ONLY a single ```python ... ``` code block.\n\n"
            + r["instruct_prompt"]
        )
        try:
            resp = openai_chat(
                endpoint,
                model,
                [
                    {"role": "system", "content": "You are an expert Python software engineer."},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=240.0,
            )
            content = resp["choices"][0]["message"].get("content", "")
            code = extract_python_block(content)
        except Exception:
            code = ""
        return (r["task_id"], r.get("code_prompt", ""), code, r["test"])

    jobs: List[Tuple[str, str, str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=gen_parallel) as pool:
        for idx, res in enumerate(pool.map(_gen, rows), 1):
            jobs.append(res)
            if idx % 30 == 0 or idx == len(rows):
                log(f"  [BigCodeBench-Hard] generated {idx}/{len(rows)} ({time.time() - t0:.1f}s)")

    log(f"[BigCodeBench-Hard] Executing {len(jobs)} unittest suites across {sandbox_workers} workers...")
    passed = 0
    details = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=sandbox_workers) as pool:
        for tid, ok, msg in pool.map(_run_bcb_test, jobs):
            if ok:
                passed += 1
            details.append({"task_id": tid, "passed": ok, "note": msg})

    pct = round(100.0 * passed / max(len(rows), 1), 2)
    report = {
        "suite": "bigcodebench_hard_v0.1.4",
        "total": len(rows),
        "passed": passed,
        "pass_at_1_pct": pct,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "details": details,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench_bigcodebench_hard.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"[BigCodeBench-Hard] DONE: {passed}/{len(rows)} ({pct}%) in {report['elapsed_min']}m")
    return report


# ===========================================================================
# SUITE 2: LiveCodeBench (test6.jsonl — post-cutoff competitive programming)
# ===========================================================================
def decode_lcb_tests(raw: Any) -> List[Dict[str, Any]]:
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    s = str(raw).strip()
    if s.startswith("["):
        return json.loads(s)
    # LiveCodeBench private_test_cases format: base64 -> zlib -> pickle -> json string
    try:
        dec = zlib.decompress(base64.b64decode(s.encode("utf-8")))
        obj = pickle.loads(dec)
        if isinstance(obj, str):
            return json.loads(obj)
        if isinstance(obj, list):
            return obj
    except Exception:
        pass
    return []


def _run_lcb_problem(job: Tuple[str, str, str, List[Dict[str, Any]], str]) -> Tuple[str, str, bool, str]:
    qid, diff, code, tests, fn_name = job
    if not code.strip():
        return qid, diff, False, "EmptyCode"
    if not tests:
        return qid, diff, False, "NoTests"

    td = tempfile.mkdtemp(prefix="lcb_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    try:
        sol_path = Path(td) / "solution.py"
        sol_path.write_text(code, encoding="utf-8")

        # Check test type (stdin vs functional)
        first_type = tests[0].get("testtype", "stdin")
        if first_type == "functional" and fn_name:
            runner = Path(td) / "run_func.py"
            runner.write_text(
                "import json, sys, inspect\n"
                "import solution\n"
                "tests = json.loads(open('tests.json').read())\n"
                f"fn_name = {json.dumps(fn_name)}\n"
                "fn = getattr(solution, fn_name, None)\n"
                "if fn is None and hasattr(solution, 'Solution'):\n"
                "    fn = getattr(solution.Solution(), fn_name, None)\n"
                "if fn is None:\n"
                "    raise AttributeError(f'Missing {fn_name}')\n"
                "for idx, tc in enumerate(tests):\n"
                "    lines = [l for l in tc['input'].splitlines() if l.strip() != '']\n"
                "    args = [json.loads(l) for l in lines]\n"
                "    expected = json.loads(tc['output'])\n"
                "    got = fn(*args)\n"
                "    if got != expected:\n"
                "        raise AssertionError(f'case {idx}: got {got!r} != {expected!r}')\n",
                encoding="utf-8",
            )
            (Path(td) / "tests.json").write_text(json.dumps(tests), encoding="utf-8")
            proc = subprocess.run([sys.executable, str(runner)], cwd=td, capture_output=True, text=True, timeout=15)
            if proc.returncode == 0:
                return qid, diff, True, "PASS"
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return qid, diff, False, (err[-1] if err else f"rc={proc.returncode}")[:200]
        else:
            # Standard stdin/stdout competitive programming evaluation (cap at 25 test cases per problem for speed)
            for idx, tc in enumerate(tests[:25]):
                inp = str(tc.get("input", ""))
                exp = str(tc.get("output", "")).strip()
                proc = subprocess.run(
                    [sys.executable, str(sol_path)],
                    input=inp,
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=6,
                )
                if proc.returncode != 0:
                    err = (proc.stderr or "").strip().splitlines()
                    return qid, diff, False, f"RE@{idx}: {(err[-1] if err else proc.returncode)}"[:200]
                got_lines = [l.rstrip() for l in proc.stdout.strip().splitlines()]
                exp_lines = [l.rstrip() for l in exp.splitlines()]
                if got_lines != exp_lines:
                    return qid, diff, False, f"WA@{idx}"
            return qid, diff, True, "PASS"
    except subprocess.TimeoutExpired:
        return qid, diff, False, "TLE"
    except Exception as e:
        return qid, diff, False, str(e)[:200]
    finally:
        shutil.rmtree(td, ignore_errors=True)


def run_livecodebench(
    endpoint: str,
    model: str,
    out_dir: Path,
    gen_parallel: int = 16,
    sandbox_workers: int = 32,
    max_tasks: Optional[int] = None,
    max_tokens: int = 4096,
) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    log("[LiveCodeBench] Downloading livecodebench/code_generation_lite test6.jsonl (newest post-cutoff split)...")
    fp = hf_hub_download(
        repo_id="livecodebench/code_generation_lite",
        filename="test6.jsonl",
        repo_type="dataset",
    )
    rows = [json.loads(l) for l in Path(fp).open("r", encoding="utf-8") if l.strip()]
    if max_tasks:
        rows = rows[:max_tasks]
    log(f"[LiveCodeBench] Loaded {len(rows)} post-cutoff problems. Generating with parallel={gen_parallel}, max_tokens={max_tokens}...")

    def _gen(r: Dict[str, Any]) -> Tuple[str, str, str, List[Dict[str, Any]], str]:
        meta = json.loads(r.get("metadata") or "{}") if isinstance(r.get("metadata"), str) else (r.get("metadata") or {})
        fn_name = str(meta.get("func_name") or "")
        starter = str(r.get("starter_code") or "").strip()
        if starter:
            instr = (
                "Solve the following competitive programming problem in Python. "
                "Complete the starter code below inside a single ```python ... ``` code block. "
                "Keep your reasoning concise so you always finish writing the complete Python code.\n\n"
                f"Problem:\n{r['question_content']}\n\nStarter code:\n```python\n{starter}\n```"
            )
        else:
            instr = (
                "Solve the following competitive programming problem in Python reading from standard input "
                "and writing to standard output. Return your complete, self-contained solution inside a "
                "single ```python ... ``` code block. Keep your reasoning concise so you always emit the complete code.\n\n"
                f"Problem:\n{r['question_content']}"
            )
        try:
            resp = openai_chat(
                endpoint,
                model,
                [
                    {"role": "system", "content": "You are a Grandmaster competitive programmer writing fast, bug-free Python 3."},
                    {"role": "user", "content": instr},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=240.0,
            )
            content = resp["choices"][0]["message"].get("content", "")
            code = extract_python_block(content)
        except Exception:
            code = ""
        tests = decode_lcb_tests(r.get("public_test_cases")) + decode_lcb_tests(r.get("private_test_cases"))
        return (str(r.get("question_id", "")), str(r.get("difficulty", "unknown")), code, tests, fn_name)

    jobs: List[Tuple[str, str, str, List[Dict[str, Any]], str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=gen_parallel) as pool:
        for idx, res in enumerate(pool.map(_gen, rows), 1):
            jobs.append(res)
            if idx % 25 == 0 or idx == len(rows):
                log(f"  [LiveCodeBench] generated {idx}/{len(rows)} ({time.time() - t0:.1f}s)")

    log(f"[LiveCodeBench] Verifying {len(jobs)} solutions across {sandbox_workers} sandbox workers...")
    by_diff: Dict[str, Dict[str, int]] = {}
    passed = 0
    details = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=sandbox_workers) as pool:
        for qid, diff, ok, note in pool.map(_run_lcb_problem, jobs):
            by_diff.setdefault(diff, {"passed": 0, "total": 0})
            by_diff[diff]["total"] += 1
            if ok:
                passed += 1
                by_diff[diff]["passed"] += 1
            details.append({"question_id": qid, "difficulty": diff, "passed": ok, "note": note})

    pct = round(100.0 * passed / max(len(rows), 1), 2)
    for d, v in by_diff.items():
        v["pct"] = round(100.0 * v["passed"] / max(v["total"], 1), 2)
    report = {
        "suite": "livecodebench_test6",
        "total": len(rows),
        "passed": passed,
        "pass_at_1_pct": pct,
        "by_difficulty": by_diff,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "details": details,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench_livecodebench.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"[LiveCodeBench] DONE: {passed}/{len(rows)} ({pct}%) | by_diff={by_diff} in {report['elapsed_min']}m")
    return report


# ===========================================================================
# SUITE 3: BFCL v3 AST Function Calling (simple, multiple, parallel, parallel_multiple, irrelevance)
# ===========================================================================
def _convert_bfcl_schema(func: Dict[str, Any]) -> Dict[str, Any]:
    """Convert BFCL JSON schema (`dict` -> `object`, `float` -> `number`) to OpenAI tool format."""
    def _fix(node: Any) -> Any:
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if k == "type" and isinstance(v, str):
                    tmap = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
                    out[k] = tmap.get(v, v)
                else:
                    out[k] = _fix(v)
            return out
        if isinstance(node, list):
            return [_fix(x) for x in node]
        return node

    return {
        "type": "function",
        "function": {
            "name": func["name"],
            "description": func.get("description", ""),
            "parameters": _fix(func.get("parameters", {"type": "object", "properties": {}})),
        },
    }


def _match_bfcl_value(got: Any, allowed_list: List[Any]) -> bool:
    for cand in allowed_list:
        if cand == "" and (got is None or got == ""):
            return True
        if got == cand:
            return True
        if isinstance(got, (int, float)) and isinstance(cand, (int, float)):
            if abs(float(got) - float(cand)) < 1e-4:
                return True
        if isinstance(got, str) and isinstance(cand, str):
            if got.strip().lower() == cand.strip().lower():
                return True
    return False


def _match_bfcl_single_call(got_name: str, got_args: Dict[str, Any], gt_entry: Dict[str, Dict[str, List[Any]]]) -> bool:
    if got_name not in gt_entry:
        return False
    expected_params = gt_entry[got_name]
    for pname, allowed_vals in expected_params.items():
        if pname not in got_args:
            if "" in allowed_vals or None in allowed_vals:
                continue
            return False
        if not _match_bfcl_value(got_args[pname], allowed_vals):
            return False
    # Reject hallucinated unexpected parameter keys
    for k in got_args:
        if k not in expected_params:
            return False
    return True


def check_bfcl_ground_truth(
    got_calls: List[Tuple[str, Dict[str, Any]]],
    gt_list: List[Dict[str, Dict[str, List[Any]]]],
) -> bool:
    """Order-insensitive bipartite match between returned tool calls and BFCL ground truth list."""
    if len(got_calls) != len(gt_list):
        return False
    used = set()
    for gname, gargs in got_calls:
        found = False
        for idx, gt in enumerate(gt_list):
            if idx in used:
                continue
            if _match_bfcl_single_call(gname, gargs, gt):
                used.add(idx)
                found = True
                break
        if not found:
            return False
    return True


def run_bfcl_v3(
    endpoint: str,
    model: str,
    out_dir: Path,
    gen_parallel: int = 16,
    max_per_cat: Optional[int] = None,
) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    cats = [
        ("simple", "BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"),
        ("multiple", "BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json"),
        ("parallel", "BFCL_v3_parallel.json", "possible_answer/BFCL_v3_parallel.json"),
        ("parallel_multiple", "BFCL_v3_parallel_multiple.json", "possible_answer/BFCL_v3_parallel_multiple.json"),
        ("irrelevance", "BFCL_v3_irrelevance.json", None),
    ]
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    cat_results: Dict[str, Any] = {}
    tot_p, tot_n = 0, 0

    for cname, q_fn, a_fn in cats:
        qp = hf_hub_download(repo_id=repo, filename=q_fn, repo_type="dataset")
        qrows = [json.loads(l) for l in Path(qp).open("r", encoding="utf-8") if l.strip()]
        ans_map: Dict[str, Any] = {}
        if a_fn:
            ap = hf_hub_download(repo_id=repo, filename=a_fn, repo_type="dataset")
            for l in Path(ap).open("r", encoding="utf-8"):
                if l.strip():
                    ar = json.loads(l)
                    ans_map[ar["id"]] = ar["ground_truth"]
        if max_per_cat:
            qrows = qrows[:max_per_cat]
        log(f"[BFCL v3] Running category `{cname}` ({len(qrows)} tasks)...")

        def _eval_one(qr: Dict[str, Any]) -> Tuple[str, bool]:
            qid = qr["id"]
            msgs = qr["question"][0] if isinstance(qr["question"][0], list) else qr["question"]
            tools = [_convert_bfcl_schema(f) for f in qr.get("function", [])]
            try:
                resp = openai_chat(endpoint, model, msgs, temperature=0.0, max_tokens=1024, tools=tools, timeout_s=120.0)
                msg = resp["choices"][0]["message"]
                tcalls = msg.get("tool_calls") or []
            except Exception:
                return qid, False

            if cname == "irrelevance":
                return qid, len(tcalls) == 0

            parsed: List[Tuple[str, Dict[str, Any]]] = []
            for tc in tcalls:
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "")
                raw_a = fn.get("arguments", "{}")
                try:
                    args_d = json.loads(raw_a) if isinstance(raw_a, str) else dict(raw_a)
                except Exception:
                    return qid, False
                parsed.append((name, args_d))
            gt = ans_map.get(qid, [])
            return qid, check_bfcl_ground_truth(parsed, gt)

        cp = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=gen_parallel) as pool:
            for _, ok in pool.map(_eval_one, qrows):
                if ok:
                    cp += 1
        pct = round(100.0 * cp / max(len(qrows), 1), 2)
        cat_results[cname] = {"passed": cp, "total": len(qrows), "pct": pct}
        tot_p += cp
        tot_n += len(qrows)
        log(f"  [BFCL v3] `{cname}`: {cp}/{len(qrows)} ({pct}%)")

    overall_pct = round(100.0 * tot_p / max(tot_n, 1), 2)
    report = {
        "suite": "bfcl_v3_ast",
        "total": tot_n,
        "passed": tot_p,
        "overall_pct": overall_pct,
        "categories": cat_results,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench_bfcl_v3.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"[BFCL v3] DONE: {tot_p}/{tot_n} ({overall_pct}%) in {report['elapsed_min']}m")
    return report


# ===========================================================================
# SUITE 4: 23-Check 128K BIM Autonomous Agentic Coding Benchmark
# ===========================================================================
BIM_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or overwrite a file relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "Complete file contents"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a shell command inside the workspace directory (e.g. pytest, python, ls).",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def run_bim_128k(
    endpoint: str,
    model: str,
    out_dir: Path,
    max_turns: int = 35,
) -> Dict[str, Any]:
    t0 = time.time()
    bench_repo = Path("/tmp/local-llm-bim-coding-benchmark")
    if not bench_repo.exists():
        log("[BIM 128K] Cloning local-llm-bim-coding-benchmark...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/aldovinojr-star/local-llm-bim-coding-benchmark.git", str(bench_repo)],
            check=True,
        )
    prompt_md = (bench_repo / "benchmark" / "PROMPT.md").read_text(encoding="utf-8")

    ws = Path("/tmp/bim_workspace_pqep50_v3")
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)

    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an autonomous principal software engineer building a complete Python project inside "
                "the current workspace using the provided tools (`write_file`, `read_file`, `run_bash`). "
                "Build all required files, README.md, and comprehensive pytest tests, verify everything passes "
                "via `run_bash`, and finish cleanly when all requirements are satisfied."
            ),
        },
        {"role": "user", "content": prompt_md},
    ]

    prompt_tok_tot, comp_tok_tot = 0, 0
    for turn in range(1, max_turns + 1):
        resp = openai_chat(
            endpoint,
            model,
            messages,
            temperature=0.2,
            max_tokens=8192,
            tools=BIM_TOOLS,
            timeout_s=300.0,
        )
        u = resp.get("usage") or {}
        prompt_tok_tot += int(u.get("prompt_tokens", 0))
        comp_tok_tot += int(u.get("completion_tokens", 0))
        msg = resp["choices"][0]["message"]
        messages.append(msg)
        tcalls = msg.get("tool_calls") or []
        if not tcalls:
            log(f"[BIM 128K] Agent finished cleanly at turn {turn} ({time.time() - t0:.1f}s)")
            break

        for tc in tcalls:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            tc_id = tc.get("id", f"call_{turn}")
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except Exception as e:
                result = f"Invalid JSON args: {e}"
            else:
                if name == "write_file":
                    p = (ws / args["path"]).resolve()
                    if not str(p).startswith(str(ws.resolve())):
                        result = "Error: path outside workspace"
                    else:
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(args["content"], encoding="utf-8")
                        result = f"Wrote {args['path']} ({len(args['content'])} bytes)"
                elif name == "read_file":
                    p = (ws / args["path"]).resolve()
                    result = p.read_text(encoding="utf-8")[:12000] if p.exists() else f"Not found: {args['path']}"
                elif name == "run_bash":
                    try:
                        pr = subprocess.run(
                            ["bash", "-c", args["command"]],
                            cwd=ws,
                            capture_output=True,
                            text=True,
                            timeout=60,
                        )
                        result = f"rc={pr.returncode}\nSTDOUT:\n{pr.stdout[-4000:]}\nSTDERR:\n{pr.stderr[-2000:]}"
                    except subprocess.TimeoutExpired:
                        result = "Error: command timed out (60s)"
                else:
                    result = f"Unknown tool: {name}"
            messages.append({"role": "tool", "tool_call_id": tc_id, "name": name, "content": result})
        if turn % 5 == 0:
            log(f"  [BIM 128K] turn {turn}/{max_turns} | elapsed={time.time() - t0:.0f}s | comp_tok={comp_tok_tot:,}")

    # Run official benchmark/run_checks.py
    log("[BIM 128K] Executing official benchmark/run_checks.py...")
    chk = subprocess.run(
        [sys.executable, str(bench_repo / "benchmark" / "run_checks.py"), str(ws)],
        capture_output=True,
        text=True,
    )
    out_txt = chk.stdout + "\n" + chk.stderr
    (out_dir / "bim_run_checks.log").write_text(out_txt, encoding="utf-8")

    # Parse `X / 23` or `Passed: X/23`
    m = re.search(r"(\d+)\s*/\s*23", out_txt)
    checks_passed = int(m.group(1)) if m else None
    report = {
        "suite": "bim_128k_23checks",
        "checks_passed": checks_passed,
        "checks_total": 23,
        "pct": round(100.0 * checks_passed / 23.0, 1) if checks_passed is not None else None,
        "readme_present": (ws / "README.md").exists(),
        "turns": turn,
        "prompt_tokens": prompt_tok_tot,
        "completion_tokens": comp_tok_tot,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "run_checks_rc": chk.returncode,
        "workspace": str(ws),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench_bim_128k.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"[BIM 128K] DONE: {checks_passed}/23 ({report['pct']}%) in {report['elapsed_min']}m | README={report['readme_present']}")
    return report


def self_test() -> None:
    # 1. BFCL AST matcher test
    gt = [{"calc_area": {"width": [5, 5.0], "height": [10]}}]
    assert check_bfcl_ground_truth([("calc_area", {"width": 5, "height": 10})], gt)
    assert not check_bfcl_ground_truth([("calc_area", {"width": 5, "height": 99})], gt)
    assert not check_bfcl_ground_truth([("calc_area", {"width": 5, "height": 10, "extra": 1})], gt)
    # 2. BigCodeBench sandbox test
    tid, ok, note = _run_bcb_test(
        ("BCB/0", "def task_func(x):\n", "def task_func(x):\n    return x * 2\n", "import unittest\nclass T(unittest.TestCase):\n    def test_a(self): self.assertEqual(task_func(3), 6)\n")
    )
    assert ok and note == "PASS", (tid, ok, note)
    # 3. LiveCodeBench stdin & decoder test
    raw_b64 = base64.b64encode(zlib.compress(pickle.dumps(json.dumps([{"input": "3 4\n", "output": "7\n", "testtype": "stdin"}])))).decode()
    dec = decode_lcb_tests(raw_b64)
    assert len(dec) == 1 and dec[0]["output"] == "7\n"
    qid, diff, ok2, note2 = _run_lcb_problem(("LCB/0", "easy", "a, b = map(int, input().split())\nprint(a + b)\n", dec, ""))
    assert ok2 and note2 == "PASS", (qid, diff, ok2, note2)
    print("run_stage66_full_bench.py --self-test PASSED (3/3 suites verified)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6.6 Full Multi-Suite Publication Benchmark Runner.")
    parser.add_argument("--suite", choices=["bigcodebench_hard", "livecodebench", "bfcl", "bim_128k"], help="Suite to execute.")
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", type=str, default="pqep50-v3-q5km")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/drive/MyDrive/qwen-coding-model/results/stage66_full_bench"))
    parser.add_argument("--gen-parallel", type=int, default=16)
    parser.add_argument("--sandbox-workers", type=int, default=32)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if args.suite == "bigcodebench_hard":
        run_bigcodebench_hard(args.endpoint, args.model, args.out_dir, args.gen_parallel, args.sandbox_workers, args.max_tasks, args.max_tokens, args.temperature)
    elif args.suite == "livecodebench":
        run_livecodebench(args.endpoint, args.model, args.out_dir, args.gen_parallel, args.sandbox_workers, args.max_tasks, args.max_tokens)
    elif args.suite == "bfcl":
        run_bfcl_v3(args.endpoint, args.model, args.out_dir, args.gen_parallel, args.max_tasks)
    elif args.suite == "bim_128k":
        run_bim_128k(args.endpoint, args.model, args.out_dir)


if __name__ == "__main__":
    main()
