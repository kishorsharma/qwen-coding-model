#!/usr/bin/env python3
"""
Stage 6.1 — Coding-Only Dataset Filtering, AST/JSON Verification, 13-Gram Decontamination
& Native Qwen4 Normalization for `PQEP50-v2` Healing.

Sources:
  1. DSFFGFG456/fable-5-coding-and-debugging-traces (cc-by-4.0)
     - Deduplicated to complete end-to-end trajectories (`assistant_step == assistant_steps`)
       by `source_trajectory_sha256` so early turns are NEVER duplicated.
  2. r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation (`data/canonical/train-*-of-00006.parquet`)
     - Strictly filtered to coding + SWE + tool-use domains:
       `code`, `executable_code`, `agent_tool`, `executed_tool_recovery`, `verified_analysis_code_review`.
     - Hard-blacklists `MBPP` and `HumanEval` sources (caught during live schema audit!).
     - Converts ~25% of clean single-turn `code` rows to `thinking_mode="off"` so Qwen4 stays
       razor-sharp in both thinking-ON agentic mode and thinking-OFF greedy EvalPlus mode.

Quality & Integrity Gates:
  - Python `ast.parse()` check on standalone ```python code blocks in final assistant answers.
  - Strict `json.loads()` validation on all `tool_calls[].function.arguments`.
  - Refusal, truncation, empty-turn, non-English chit-chat, and `<think>` verbosity-cap filters.
  - Exact prompt hash + `dedup_cluster_id` deduplication.
  - Exact + 13-gram benchmark decontamination against HumanEval, MBPP (full 974 + sanitized),
    and local-llm-bim-coding-benchmark `PROMPT.md`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

FABLE_REPO = "DSFFGFG456/fable-5-coding-and-debugging-traces"
R0B0T_REPO = "r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation"

KEEP_R0B0T_DOMAINS = {
    "code",
    "executable_code",
    "agent_tool",
    "executed_tool_recovery",
    "verified_analysis_code_review",
}

BLACKLIST_SOURCES = {
    "mbpp",
    "humaneval",
    "humaneval+",
    "mbpp+",
    "evalplus",
    "human_eval",
}

NON_CODE_LANGS = {"", "en", "english", "non-code", "none", "unknown", "natural"}

DEV_TOOL_ALLOWLIST = {
    "bash", "read", "write", "edit", "grep", "glob", "find", "ls", "shell", "terminal",
    "read_file", "write_file", "edit_file", "patch_file", "list_files", "search_files",
    "run_python", "run_command", "sqlite_query", "csv_transform", "json_transform",
    "webfetch", "toolsearch", "todowrite", "task", "notebookedit",
}


def is_dev_tool_name(name: str) -> bool:
    low = (name or "").strip().lower()
    if low in DEV_TOOL_ALLOWLIST:
        return True
    if low.startswith("mcp__k3_sandbox__"):
        return True
    return any(tok in low for tok in ("file", "python", "bash", "shell", "git", "code", "sql", "patch", "grep", "test", "build", "lint"))


def get_used_tool_names(messages: List[Dict[str, Any]]) -> List[str]:
    names = []
    for m in messages:
        for tc in m.get("tool_calls", []):
            names.append(tc["function"]["name"])
    return names

REFUSAL_PATTERNS = [
    r"\bas an ai language model\b",
    r"\bi cannot fulfill this request\b",
    r"\bi apologize, but i cannot\b",
    r"\bi'm sorry, i can't assist with that\b",
]
REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), flags=re.I)

PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", flags=re.S | re.I)
THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", flags=re.S)
WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def normalize_tokens(text: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def extract_ngrams(text: str, n: int = 13) -> Set[Tuple[str, ...]]:
    toks = normalize_tokens(text)
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def build_benchmark_decontam_index(bim_prompt_path: Optional[Path] = None) -> Tuple[Set[Tuple[str, ...]], Set[str]]:
    """Build 13-gram and normalized prompt-prefix sets from HumanEval, MBPP, and BIM."""
    ngrams: Set[Tuple[str, ...]] = set()
    prompts_norm: Set[str] = set()
    bench_texts: List[str] = []

    # 1. HumanEval & MBPP via evalplus (if installed) or HF datasets fallback
    try:
        from evalplus.data import get_human_eval_plus, get_mbpp_plus

        for task in get_human_eval_plus().values():
            bench_texts.append(task.get("prompt", ""))
            bench_texts.append(task.get("canonical_solution", ""))
        for task in get_mbpp_plus().values():
            bench_texts.append(task.get("prompt", ""))
            bench_texts.append(task.get("canonical_solution", ""))
        print(f"[Decontam] Loaded EvalPlus HumanEval+ & MBPP+ ({len(bench_texts)} texts)", flush=True)
    except Exception as e:
        print(f"[Decontam] EvalPlus unavailable ({e}); fetching raw HumanEval/MBPP from HF...", flush=True)
        for repo, fn in [
            ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"),
            ("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet"),
            ("google-research-datasets/mbpp", "full/train-00000-of-00001.parquet"),
            ("google-research-datasets/mbpp", "sanitized/test-00000-of-00001.parquet"),
        ]:
            try:
                p = hf_hub_download(repo, fn, repo_type="dataset")
                tbl = pq.read_table(p)
                for col in ("prompt", "text", "code", "canonical_solution"):
                    if col in tbl.column_names:
                        bench_texts.extend(str(x) for x in tbl[col].to_pylist() if x)
            except Exception as ie:
                print(f"  [Decontam warn] {repo}/{fn}: {ie}", flush=True)

    # 2. BIM benchmark PROMPT.md
    if bim_prompt_path and bim_prompt_path.exists():
        bench_texts.append(bim_prompt_path.read_text(encoding="utf-8"))
        print(f"[Decontam] Added local BIM PROMPT.md ({bim_prompt_path})", flush=True)
    else:
        try:
            url = "https://raw.githubusercontent.com/aldovinojr-star/local-llm-bim-coding-benchmark/main/benchmark/PROMPT.md"
            bim_txt = urllib.request.urlopen(url, timeout=15).read().decode("utf-8", errors="ignore")
            if len(bim_txt) > 100:
                bench_texts.append(bim_txt)
                print(f"[Decontam] Fetched BIM PROMPT.md ({len(bim_txt)} chars)", flush=True)
        except Exception as e:
            print(f"  [Decontam warn] Could not fetch BIM PROMPT.md: {e}", flush=True)

    for txt in bench_texts:
        if not txt or len(txt) < 30:
            continue
        ngrams.update(extract_ngrams(txt, 13))
        norm = " ".join(normalize_tokens(txt)[:24])
        if len(norm) >= 40:
            prompts_norm.add(norm)

    print(f"[Decontam] Built index: {len(ngrams):,} 13-grams | {len(prompts_norm):,} normalized prefixes", flush=True)
    return ngrams, prompts_norm


def is_contaminated(text: str, bench_ngrams: Set[Tuple[str, ...]], bench_prefixes: Set[str]) -> bool:
    norm = " ".join(normalize_tokens(text)[:24])
    if norm in bench_prefixes:
        return True
    row_ngrams = extract_ngrams(text, 13)
    if not row_ngrams:
        return False
    return bool(row_ngrams & bench_ngrams)


def is_mostly_english_or_code(text: str) -> bool:
    if not text:
        return False
    cjk_count = len(CJK_RE.findall(text))
    return (cjk_count / max(1, len(text))) < 0.08


def check_python_blocks_valid(content: str) -> Tuple[bool, int]:
    """Return (all_valid, num_python_blocks). Only validates complete Python blocks (ignores diff/repl snippets)."""
    blocks = PYTHON_BLOCK_RE.findall(content or "")
    if not blocks:
        return True, 0
    checked = 0
    for code in blocks:
        stripped = code.strip()
        if not stripped or len(stripped) < 15:
            continue
        # Skip interactive REPL or bash-mixed snippets
        if stripped.startswith(">>>") or stripped.startswith("$ ") or "..." in stripped.splitlines()[:3]:
            continue
        checked += 1
        try:
            ast.parse(stripped)
        except SyntaxError:
            return False, checked
    return True, checked


def normalize_message(m: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    role = (m.get("role") or "").strip().lower()
    if role not in ("system", "user", "assistant", "tool", "developer"):
        return None
    if role == "developer":
        role = "system"

    content = m.get("content")
    if content is None:
        content = ""
    elif not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)

    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning, ensure_ascii=False)

    # Extract embedded <think>...</think> from assistant content if reasoning_content is empty
    if role == "assistant" and not reasoning and "<think>" in content and "</think>" in content:
        match = THINK_TAG_RE.search(content)
        if match:
            reasoning = match.group(1).strip()
            content = THINK_TAG_RE.sub("", content, count=1).strip()

    out: Dict[str, Any] = {"role": role, "content": content}
    if role == "assistant":
        if reasoning.strip():
            out["reasoning_content"] = reasoning.strip()
        raw_tcs = m.get("tool_calls") or []
        if isinstance(raw_tcs, str):
            try:
                raw_tcs = json.loads(raw_tcs)
            except Exception:
                return None
        if raw_tcs:
            clean_tcs = []
            for tc in raw_tcs:
                if not isinstance(tc, dict):
                    return None
                fn = tc.get("function") or {}
                fname = fn.get("name")
                fargs = fn.get("arguments", "{}")
                if not fname:
                    return None
                # Validate JSON tool arguments strictly; store as dict for Qwen4 Jinja compatibility!
                if isinstance(fargs, str):
                    try:
                        parsed_args = json.loads(fargs) if fargs.strip() else {}
                    except Exception:
                        return None
                elif isinstance(fargs, dict):
                    parsed_args = fargs
                else:
                    return None
                if not isinstance(parsed_args, dict):
                    return None
                clean_tcs.append(
                    {
                        "id": str(tc.get("id") or f"call_{len(clean_tcs) + 1}"),
                        "type": "function",
                        "function": {"name": str(fname), "arguments": parsed_args},
                    }
                )
            out["tool_calls"] = clean_tcs
    elif role == "tool":
        if m.get("tool_call_id"):
            out["tool_call_id"] = str(m["tool_call_id"])
        if m.get("name"):
            out["name"] = str(m["name"])

    return out


def normalize_tools(raw_tools: Any) -> List[Dict[str, Any]]:
    if not raw_tools:
        return []
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except Exception:
            return []
    if not isinstance(raw_tools, list):
        return []
    return [t for t in raw_tools if isinstance(t, dict)]


def estimate_chars_and_think(messages: List[Dict[str, Any]]) -> Tuple[int, int, int]:
    total_chars = 0
    max_think_chars = 0
    asst_turns = 0
    for m in messages:
        total_chars += len(m.get("content", "")) + len(m.get("reasoning_content", ""))
        if m.get("tool_calls"):
            total_chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
        if m["role"] == "assistant":
            asst_turns += 1
            max_think_chars = max(max_think_chars, len(m.get("reasoning_content", "")))
    return total_chars, max_think_chars, asst_turns


def first_user_prompt(messages: List[Dict[str, Any]]) -> str:
    for m in messages:
        if m["role"] == "user" and m.get("content"):
            return m["content"]
    return ""


def final_assistant_content(messages: List[Dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m["role"] == "assistant" and m.get("content"):
            return m["content"]
    return ""


def prompt_hash(text: str) -> str:
    norm = " ".join(normalize_tokens(text))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def curate_fable5(
    api: HfApi,
    token: Optional[str],
    bench_ngrams: Set[Tuple[str, ...]],
    bench_prefixes: Set[str],
    seen_prompt_hashes: Set[str],
    max_chars: int,
    stats: Counter,
) -> List[Dict[str, Any]]:
    files = sorted(
        s.rfilename
        for s in api.dataset_info(FABLE_REPO).siblings
        if s.rfilename.startswith("data/train-") and s.rfilename.endswith(".parquet")
    )
    print(f"\n[Fable-5] Scanning all {len(files)} shards for complete deduplicated trajectories...", flush=True)
    seen_sha: Set[str] = set()
    records: List[Dict[str, Any]] = []

    def fetch_shard(fn: str) -> pq.Table:
        p = hf_hub_download(FABLE_REPO, fn, repo_type="dataset", token=token)
        return pq.read_table(p)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for shard_idx, tbl in enumerate(ex.map(fetch_shard, files), 1):
            cols = tbl.column_names
            n = tbl.num_rows
            col_data = {c: tbl[c].to_pylist() for c in cols}
            for i in range(n):
                stats["fable_raw_step_rows"] += 1
                if col_data["assistant_step"][i] != col_data["assistant_steps"][i]:
                    stats["fable_dropped_prefix_step"] += 1
                    continue
                sha = col_data["source_trajectory_sha256"][i]
                if sha in seen_sha:
                    stats["fable_dropped_dup_sha"] += 1
                    continue
                seen_sha.add(sha)

                lang_val = str(col_data["lang"][i] or "").strip()
                if lang_val.lower() in NON_CODE_LANGS:
                    stats["fable_dropped_non_code_lang"] += 1
                    continue

                raw_msgs = col_data["messages"][i] or []
                norm_msgs: List[Dict[str, Any]] = []
                bad_msg = False
                for m in raw_msgs:
                    nm = normalize_message(m)
                    if nm is None:
                        bad_msg = True
                        break
                    norm_msgs.append(nm)
                if bad_msg or len(norm_msgs) < 3:
                    stats["fable_dropped_malformed_msg"] += 1
                    continue

                sys_txt = " ".join(m.get("content", "") for m in norm_msgs if m["role"] == "system").lower()
                if "fictional tools" in sys_txt:
                    stats["fable_dropped_fictional_tools"] += 1
                    continue
                used_tools = get_used_tool_names(norm_msgs)
                if used_tools and not any(is_dev_tool_name(tn) for tn in used_tools):
                    stats["fable_dropped_non_dev_tools"] += 1
                    continue

                u_prompt = first_user_prompt(norm_msgs)
                f_ans = final_assistant_content(norm_msgs)
                if not u_prompt or (not f_ans and not any(m.get("tool_calls") for m in norm_msgs if m["role"] == "assistant")):
                    stats["fable_dropped_empty"] += 1
                    continue
                if REFUSAL_RE.search(f_ans):
                    stats["fable_dropped_refusal"] += 1
                    continue
                if not is_mostly_english_or_code(u_prompt + "\n" + f_ans):
                    stats["fable_dropped_non_en"] += 1
                    continue

                tot_chars, max_think, asst_turns = estimate_chars_and_think(norm_msgs)
                if tot_chars > max_chars:
                    stats["fable_dropped_too_long"] += 1
                    continue
                if max_think > 24000:
                    stats["fable_dropped_ramble"] += 1
                    continue

                # Decontam on user prompt + final answer
                if is_contaminated(u_prompt + "\n" + f_ans, bench_ngrams, bench_prefixes):
                    stats["fable_dropped_contaminated"] += 1
                    continue

                # Syntax check final Python blocks if any
                py_ok, _ = check_python_blocks_valid(f_ans)
                if not py_ok:
                    stats["fable_dropped_bad_python_ast"] += 1
                    continue

                ph = prompt_hash(u_prompt)
                if ph in seen_prompt_hashes:
                    stats["fable_dropped_dup_prompt"] += 1
                    continue
                seen_prompt_hashes.add(ph)

                has_reasoning = any(m.get("reasoning_content") for m in norm_msgs if m["role"] == "assistant")
                records.append(
                    {
                        "id": f"fable5_{sha[:16]}",
                        "source_dataset": FABLE_REPO,
                        "source_subset": str(col_data["category"][i] or "agent"),
                        "domain": "agent_debugging",
                        "language": str(col_data["lang"][i] or "unknown"),
                        "teacher": "claude-fable-5",
                        "thinking_mode": "on" if has_reasoning else "off",
                        "verified_upstream": bool(col_data["verifier"][i]),
                        "n_assistant_turns": asst_turns,
                        "est_tokens": tot_chars // 4,
                        "tools": [],
                        "messages": norm_msgs,
                    }
                )
                stats["fable_kept"] += 1

            if shard_idx % 50 == 0 or shard_idx == len(files):
                print(
                    f"  [Fable-5 {shard_idx:3d}/{len(files)}] unique_complete={len(seen_sha)} | kept={stats['fable_kept']}",
                    flush=True,
                )

    return records


def curate_r0b0tlab(
    api: HfApi,
    token: Optional[str],
    bench_ngrams: Set[Tuple[str, ...]],
    bench_prefixes: Set[str],
    seen_prompt_hashes: Set[str],
    max_single_turn_chars: int,
    max_multi_turn_chars: int,
    non_thinking_ratio: float,
    rng: random.Random,
    stats: Counter,
) -> List[Dict[str, Any]]:
    r_files = [s.rfilename for s in api.dataset_info(R0B0T_REPO).siblings]
    can_trains = sorted(f for f in r_files if f.startswith("data/canonical/train-") and "-of-00006.parquet" in f)
    print(f"\n[r0b0tlab] Scanning {len(can_trains)} canonical shards for strictly coding/agentic rows...", flush=True)

    seen_dedup_clusters: Set[str] = set()
    records: List[Dict[str, Any]] = []

    for shard_idx, fn in enumerate(can_trains, 1):
        p = hf_hub_download(R0B0T_REPO, fn, repo_type="dataset", token=token)
        tbl = pq.read_table(p)
        cols = tbl.column_names
        n = tbl.num_rows
        col_data = {c: tbl[c].to_pylist() for c in cols}

        for i in range(n):
            stats["r0b0t_raw_rows"] += 1
            dom = str(col_data["domain"][i] or "")
            if dom not in KEEP_R0B0T_DOMAINS:
                stats["r0b0t_dropped_non_coding_domain"] += 1
                continue

            src_name = str(col_data["source"][i] or "")
            if src_name.strip().lower() in BLACKLIST_SOURCES:
                stats["r0b0t_dropped_benchmark_source"] += 1
                continue

            # Deduplicate by upstream dedup cluster
            d_cid = col_data["dedup_cluster_id"][i]
            if d_cid and d_cid in seen_dedup_clusters:
                stats["r0b0t_dropped_dup_cluster"] += 1
                continue

            # Format score gate for unverified single-turn code rows
            vp = col_data["verifier_passed"][i]
            fs = col_data["format_score_raw"][i]
            if vp is False:
                stats["r0b0t_dropped_verifier_failed"] += 1
                continue
            if vp is not True and fs is not None and float(fs) < 6.0:
                stats["r0b0t_dropped_low_format_score"] += 1
                continue

            try:
                raw_msgs = json.loads(col_data["messages_json"][i])
            except Exception:
                stats["r0b0t_dropped_bad_json"] += 1
                continue

            norm_msgs: List[Dict[str, Any]] = []
            bad_msg = False
            for m in raw_msgs:
                nm = normalize_message(m)
                if nm is None:
                    bad_msg = True
                    break
                norm_msgs.append(nm)
            if bad_msg or len(norm_msgs) < 2:
                stats["r0b0t_dropped_malformed_msg"] += 1
                continue

            # For agent_tool / executed_tool_recovery, require at least one genuine coding/dev/data tool
            if dom in ("agent_tool", "executed_tool_recovery"):
                used_tools = get_used_tool_names(norm_msgs)
                if used_tools and not any(is_dev_tool_name(tn) for tn in used_tools):
                    stats["r0b0t_dropped_non_dev_agent_tool"] += 1
                    continue

            u_prompt = first_user_prompt(norm_msgs)
            f_ans = final_assistant_content(norm_msgs)
            if not u_prompt or (not f_ans and not any(m.get("tool_calls") for m in norm_msgs if m["role"] == "assistant")):
                stats["r0b0t_dropped_empty"] += 1
                continue
            if REFUSAL_RE.search(f_ans):
                stats["r0b0t_dropped_refusal"] += 1
                continue
            if not is_mostly_english_or_code(u_prompt + "\n" + f_ans):
                stats["r0b0t_dropped_non_en"] += 1
                continue

            # Verify standalone Python blocks compile cleanly via AST
            py_ok, _ = check_python_blocks_valid(f_ans)
            if not py_ok:
                stats["r0b0t_dropped_bad_python_ast"] += 1
                continue

            tot_chars, max_think, asst_turns = estimate_chars_and_think(norm_msgs)
            char_limit = max_single_turn_chars if asst_turns <= 1 else max_multi_turn_chars
            if tot_chars > char_limit:
                stats["r0b0t_dropped_too_long"] += 1
                continue
            if asst_turns <= 1 and max_think > 16000:
                stats["r0b0t_dropped_ramble"] += 1
                continue
            if asst_turns > 1 and max_think > 24000:
                stats["r0b0t_dropped_ramble"] += 1
                continue

            # Strict 13-gram benchmark decontamination
            if is_contaminated(u_prompt + "\n" + f_ans, bench_ngrams, bench_prefixes):
                stats["r0b0t_dropped_contaminated"] += 1
                continue

            ph = prompt_hash(u_prompt)
            if ph in seen_prompt_hashes:
                stats["r0b0t_dropped_dup_prompt"] += 1
                continue
            seen_prompt_hashes.add(ph)
            if d_cid:
                seen_dedup_clusters.add(d_cid)

            tools = normalize_tools(col_data["tools_json"][i])
            teacher = str(col_data["teacher_model"][i] or "unknown")

            # Preserve crisp non-thinking direct coding capability on ~25% of single-turn Qwen code rows
            thinking_mode = "on"
            if dom == "code" and asst_turns == 1 and not tools and rng.random() < non_thinking_ratio:
                for m in norm_msgs:
                    if m["role"] == "assistant":
                        m.pop("reasoning_content", None)
                thinking_mode = "off"
                stats["r0b0t_converted_non_thinking"] += 1
            elif not any(m.get("reasoning_content") for m in norm_msgs if m["role"] == "assistant"):
                thinking_mode = "off"

            records.append(
                {
                    "id": f"r0b0t_{col_data['id'][i][:16]}",
                    "source_dataset": R0B0T_REPO,
                    "source_subset": src_name,
                    "domain": dom,
                    "language": "multi",
                    "teacher": teacher,
                    "thinking_mode": thinking_mode,
                    "verified_upstream": bool(vp is True),
                    "n_assistant_turns": asst_turns,
                    "est_tokens": estimate_chars_and_think(norm_msgs)[0] // 4,
                    "tools": tools,
                    "messages": norm_msgs,
                }
            )
            stats["r0b0t_kept"] += 1
            stats[f"r0b0t_kept_{dom}"] += 1

        print(f"  [r0b0tlab {shard_idx}/{len(can_trains)}] kept={stats['r0b0t_kept']}", flush=True)

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6.1 Coding-Only Dataset Filter, AST Check & Decontamination.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bim-prompt", type=Path, default=None)
    parser.add_argument("--max-fable-chars", type=int, default=64000, help="~16K tokens max for multi-turn Fable-5.")
    parser.add_argument("--max-single-chars", type=int, default=32000, help="~8K tokens max for single-turn code.")
    parser.add_argument("--max-multi-chars", type=int, default=64000, help="~16K tokens max for multi-turn agent.")
    parser.add_argument("--non-thinking-ratio", type=float, default=0.25, help="Fraction of single-turn code kept non-thinking.")
    parser.add_argument("--val-ratio", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench_ngrams, bench_prefixes = build_benchmark_decontam_index(args.bim_prompt)

    stats: Counter = Counter()
    seen_prompt_hashes: Set[str] = set()

    fable_recs = curate_fable5(
        api=api, token=token,
        bench_ngrams=bench_ngrams, bench_prefixes=bench_prefixes,
        seen_prompt_hashes=seen_prompt_hashes,
        max_chars=args.max_fable_chars, stats=stats,
    )
    r0b0t_recs = curate_r0b0tlab(
        api=api, token=token,
        bench_ngrams=bench_ngrams, bench_prefixes=bench_prefixes,
        seen_prompt_hashes=seen_prompt_hashes,
        max_single_turn_chars=args.max_single_chars,
        max_multi_turn_chars=args.max_multi_chars,
        non_thinking_ratio=args.non_thinking_ratio,
        rng=rng, stats=stats,
    )

    all_recs = fable_recs + r0b0t_recs
    rng.shuffle(all_recs)

    # Stratified train / val split by domain
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_recs:
        by_dom.setdefault(r["domain"], []).append(r)

    train_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    for dom, items in sorted(by_dom.items()):
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * args.val_ratio))) if len(items) >= 20 else 0
        val_recs.extend(items[:n_val])
        train_recs.extend(items[n_val:])

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_path = args.out_dir / "sft_curated_train.jsonl"
    val_path = args.out_dir / "sft_curated_val.jsonl"
    write_jsonl(train_path, train_recs)
    write_jsonl(val_path, val_recs)

    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "total_curated": len(all_recs),
        "train_count": len(train_recs),
        "val_count": len(val_recs),
        "total_assistant_turns": sum(r["n_assistant_turns"] for r in all_recs),
        "est_total_tokens": sum(r["est_tokens"] for r in all_recs),
        "by_domain": dict(Counter(r["domain"] for r in all_recs).most_common()),
        "by_teacher": dict(Counter(r["teacher"] for r in all_recs).most_common()),
        "by_thinking_mode": dict(Counter(r["thinking_mode"] for r in all_recs).most_common()),
        "by_source_dataset": dict(Counter(r["source_dataset"] for r in all_recs).most_common()),
        "verified_upstream_count": sum(1 for r in all_recs if r["verified_upstream"]),
        "filter_stats": dict(sorted(stats.items())),
    }
    (args.out_dir / "curation_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== CURATION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
