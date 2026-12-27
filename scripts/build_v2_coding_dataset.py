#!/usr/bin/env python3
"""
Stage 6.1 (v2) — Multi-Core Frontier Coding Dataset Curation, AST/JSON Verification,
13-Gram Decontamination & Native Qwen4 Normalization for `PQEP50-v2` Healing.

Frontier Sources (processed highest-priority first so prompt dedup prefers stronger teachers):
  1. Claude Opus 5.5 (`asparius/dolci-instruct-sft-opus5.5` + `asparius/dolci-think-sft-opus5.5`)
     - Strictly filtered to `domain == "Coding"` (instruct) and code-fenced programming prompts (think).
  2. Claude Fable 5.1 Max Reasoning (`MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x`, `5k/train.jsonl` ONLY)
     - Skips corrupted `10k/train.jsonl` (76K `unknown_tool` errors) and strips internal seed-authoring prompts.
     - Extracts `<thought>...</thought>` into Qwen4 native `reasoning_content`.
  3. GPT-5.6 Sol Codex (`greghavens/gpt-5.6-sol-coding-and-debugging-traces`, `traces.jsonl`)
     - Complete trajectories (`assistant_step == assistant_steps`), verified by `acceptance-tests+quality-review`.
     - Coalesces adjacent assistant turns and validates `exec`/`wait`/`file_change` tool schemas.
  4. DeepSeek-V4.1-Flash Execution-Verified SWE (`jadaspecialist/DeepSeek-V4.1-Flash-Agentic-Reasoning-Traces`)
     - Pure SWE domains (`bughunt`, `ops_cli`, `secure_coding`, `backend`, `game_logic`, `feature_build`,
       `agentic_debug`, `frontend`, `security_reasoning`) with native `reasoning_content`.
  5. Unpruned `Qwen/Qwen4-35B-A3B` On-Policy Coding Anchor (`shisuiki/Qwen4-35B-A3B-Traces`, `opencode`)
     - Native Qwen4 `chat_think` + `chat_nothink` (`finish_reason == "stop"`) to anchor Qwen4's exact distribution.
  6. Claude Fable 5 Debugging (`DSFFGFG456/fable-5-coding-and-debugging-traces`, cc-by-4.0)
     - Complete deduplicated trajectories with strict coding-language + dev-tool allowlist.
  7. `r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation` (`data/canonical/train-*-of-00006.parquet`)
     - Pure coding + verified dev-tool domains, hard-blacklisting `MBPP`/`HumanEval`.

All CPU-intensive filtering, AST checking, and 13-gram decontamination run across all available
CPU cores via `ProcessPoolExecutor`.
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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

# Repositories
OPUS_INSTRUCT_REPO = "asparius/dolci-instruct-sft-opus5.5"
OPUS_THINK_REPO = "asparius/dolci-think-sft-opus5.5"
FABLE51_REPO = "MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x"
GPT56_REPO = "greghavens/gpt-5.6-sol-coding-and-debugging-traces"
DS41_REPO = "jadaspecialist/DeepSeek-V4.1-Flash-Agentic-Reasoning-Traces"
QWEN4_TRACES_REPO = "shisuiki/Qwen4-35B-A3B-Traces"
FABLE5_REPO = "DSFFGFG456/fable-5-coding-and-debugging-traces"
R0B0T_REPO = "r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation"

KEEP_R0B0T_DOMAINS = {
    "code",
    "executable_code",
    "agent_tool",
    "executed_tool_recovery",
    "verified_analysis_code_review",
}

KEEP_DS41_DOMAINS = {
    "bughunt",
    "ops_cli",
    "secure_coding",
    "backend",
    "game_logic",
    "feature_build",
    "agentic_debug",
    "frontend",
    "security_reasoning",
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
    "run_python", "run_command", "run_file", "list_dir", "search", "finish",
    "exec", "wait", "file_change",
    "sqlite_query", "csv_transform", "json_transform",
    "webfetch", "websearch", "toolsearch", "todowrite", "task", "notebookedit",
}

SEED_AUTHORING_RE = re.compile(
    r"authoring-agent|authoring seeds|sole seed author|fable-code training-data|"
    r"repairing wave \d|wave-\d+\s+authoring|seed catalog|code-teacher traces",
    flags=re.I,
)

CODING_PROMPT_RE = re.compile(
    r"\b(python|javascript|typescript|java|c\+\+|cpp|rust|golang|go\b|ruby|php|swift|kotlin|c#|csharp|"
    r"sql|postgres|sqlite|mysql|bash|shell|powershell|html|css|react|vue|docker|kubernetes|git|regex|"
    r"function|method|class|algorithm|program|script|code|coding|bug|debug|refactor|implement|compile|"
    r"api|endpoint|json|xml|yaml|csv|dataframe|pandas|numpy|pytorch|tensorflow|async|thread|mutex|"
    r"binary tree|linked list|graph|dynamic programming|leetcode|time complexity|unit test|pytest|"
    r"stdin|stdout|standard input|return\s+a\b|write a\s+\w+\s+(?:function|program|script|class|query))\b",
    flags=re.I,
)

REFUSAL_RE = re.compile(
    r"\bas an ai language model\b|\bi cannot fulfill this request\b|"
    r"\bi apologize, but i cannot\b|\bi'm sorry, i can't assist with that\b",
    flags=re.I,
)

PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", flags=re.S | re.I)
THINK_TAG_RE = re.compile(r"<(?:think|thought)>(.*?)</(?:think|thought)>", flags=re.S)
WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
QWEN_USER_RE = re.compile(r"<\|im_start\|>user\s*\n(.*?)<\|im_end\|>", flags=re.S)
QWEN_SYS_RE = re.compile(r"<\|im_start\|>system\s*\n(.*?)<\|im_end\|>", flags=re.S)


def is_dev_tool_name(name: str) -> bool:
    low = (name or "").strip().lower()
    if low in DEV_TOOL_ALLOWLIST:
        return True
    if low.startswith("mcp__k3_sandbox__"):
        return True
    return any(
        tok in low
        for tok in ("file", "python", "bash", "shell", "git", "code", "sql", "patch", "grep", "test", "build", "lint", "exec")
    )


def get_used_tool_names(messages: List[Dict[str, Any]]) -> List[str]:
    names = []
    for m in messages:
        for tc in m.get("tool_calls", []):
            names.append(tc["function"]["name"])
    return names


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
    blocks = PYTHON_BLOCK_RE.findall(content or "")
    if not blocks:
        return True, 0
    checked = 0
    for code in blocks:
        stripped = code.strip()
        if not stripped or len(stripped) < 15:
            continue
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

    # Extract embedded <think>...</think> or <thought>...</thought> from assistant content
    if role == "assistant" and not reasoning and (
        ("<think>" in content and "</think>" in content)
        or ("<thought>" in content and "</thought>" in content)
    ):
        matches = THINK_TAG_RE.findall(content)
        if matches:
            reasoning = "\n\n".join(x.strip() for x in matches if x.strip())
            content = THINK_TAG_RE.sub("", content).strip()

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
                if not fname or str(fname).strip().lower() == "unknown_tool":
                    return None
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


def coalesce_consecutive_assistant(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge adjacent assistant messages (e.g. prose plan + tool_calls in Codex traces)."""
    merged: List[Dict[str, Any]] = []
    for m in messages:
        if merged and merged[-1]["role"] == "assistant" and m["role"] == "assistant":
            prev = merged[-1]
            if m.get("reasoning_content"):
                prev["reasoning_content"] = (
                    (prev.get("reasoning_content", "") + "\n\n" + m["reasoning_content"]).strip()
                )
            if m.get("content"):
                prev["content"] = (prev.get("content", "") + "\n\n" + m["content"]).strip()
            if m.get("tool_calls"):
                prev.setdefault("tool_calls", []).extend(m["tool_calls"])
        else:
            merged.append(m)
    return merged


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


# ---------------------------------------------------------------------------
# Multiprocessing worker state for parallel AST + 13-gram + hygiene validation
# ---------------------------------------------------------------------------
_W_NGRAMS: Set[Tuple[str, ...]] = set()
_W_PREFIXES: Set[str] = set()


def _init_filter_worker(ngrams: Set[Tuple[str, ...]], prefixes: Set[str]) -> None:
    global _W_NGRAMS, _W_PREFIXES
    _W_NGRAMS = ngrams
    _W_PREFIXES = prefixes


def _validate_candidate_chunk(
    chunk: List[Tuple[str, Dict[str, Any], int, int]]
) -> Tuple[List[Tuple[str, Dict[str, Any]]], Counter]:
    """Validate normalized candidate records across CPU cores (AST, 13-gram, length, English, refusal)."""
    kept: List[Tuple[str, Dict[str, Any]]] = []
    local_stats: Counter = Counter()

    for prefix, rec, max_chars, max_think_chars in chunk:
        msgs = rec["messages"]
        u_prompt = first_user_prompt(msgs)
        f_ans = final_assistant_content(msgs)
        if not u_prompt or (not f_ans and not any(m.get("tool_calls") for m in msgs if m["role"] == "assistant")):
            local_stats[f"{prefix}_dropped_empty"] += 1
            continue
        if REFUSAL_RE.search(f_ans):
            local_stats[f"{prefix}_dropped_refusal"] += 1
            continue
        if not is_mostly_english_or_code(u_prompt + "\n" + f_ans):
            local_stats[f"{prefix}_dropped_non_en"] += 1
            continue

        tot_chars, max_think, asst_turns = estimate_chars_and_think(msgs)
        if tot_chars > max_chars:
            local_stats[f"{prefix}_dropped_too_long"] += 1
            continue
        if max_think > max_think_chars:
            local_stats[f"{prefix}_dropped_ramble"] += 1
            continue

        py_ok, _ = check_python_blocks_valid(f_ans)
        if not py_ok:
            local_stats[f"{prefix}_dropped_bad_python_ast"] += 1
            continue

        if is_contaminated(u_prompt + "\n" + f_ans, _W_NGRAMS, _W_PREFIXES):
            local_stats[f"{prefix}_dropped_contaminated"] += 1
            continue

        rec["n_assistant_turns"] = asst_turns
        rec["est_tokens"] = tot_chars // 4
        ph = prompt_hash(u_prompt)
        kept.append((ph, rec))
    return kept, local_stats


def parallel_filter_and_dedup(
    ex: ProcessPoolExecutor,
    candidates: List[Tuple[str, Dict[str, Any], int, int]],
    seen_prompt_hashes: Set[str],
    stats: Counter,
    n_workers: int,
) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    chunk_size = max(1, (len(candidates) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [candidates[i : i + chunk_size] for i in range(0, len(candidates), chunk_size)]
    kept_final: List[Dict[str, Any]] = []
    for sub_kept, sub_stats in ex.map(_validate_candidate_chunk, chunks):
        stats.update(sub_stats)
        for ph, rec in sub_kept:
            prefix = rec.pop("_prefix")
            if ph in seen_prompt_hashes:
                stats[f"{prefix}_dropped_dup_prompt"] += 1
                continue
            seen_prompt_hashes.add(ph)
            kept_final.append(rec)
            stats[f"{prefix}_kept"] += 1
    return kept_final


# ---------------------------------------------------------------------------
# Source loaders (parallelized downloads + clean normalization)
# ---------------------------------------------------------------------------
def load_opus55(token: Optional[str], max_single_chars: int, stats: Counter) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[1/7 Opus 5.5] Loading dolci-instruct (Coding) + dolci-think (strict coding filter)...", flush=True)
    p_ins = hf_hub_download(OPUS_INSTRUCT_REPO, "raw/opus55_full.jsonl", repo_type="dataset", token=token)
    p_thk = hf_hub_download(OPUS_THINK_REPO, "train.jsonl", repo_type="dataset", token=token)
    cands: List[Tuple[str, Dict[str, Any], int, int]] = []

    with open(p_ins, encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            stats["opus55_raw_rows"] += 1
            r = json.loads(line)
            if str(r.get("domain") or "").strip().lower() != "coding":
                stats["opus55_dropped_non_coding_domain"] += 1
                continue
            if r.get("finish_reason") != "end_turn":
                stats["opus55_dropped_unfinished"] += 1
                continue
            prompt_msgs = r.get("prompt") or []
            ans = (r.get("text") or "").strip()
            if not prompt_msgs or not ans:
                continue
            norm_msgs = [nm for nm in (normalize_message(m) for m in prompt_msgs) if nm]
            norm_msgs.append({"role": "assistant", "content": ans})
            rec = {
                "_prefix": "opus55",
                "id": f"opus55_ins_{r.get('prompt_index', idx)}",
                "source_dataset": OPUS_INSTRUCT_REPO,
                "source_subset": "dolci_instruct_coding",
                "domain": "code",
                "language": "multi",
                "teacher": "claude-opus-5.5",
                "thinking_mode": "off",
                "verified_upstream": False,
                "tools": [],
                "messages": norm_msgs,
            }
            cands.append(("opus55", rec, max_single_chars, 16000))

    with open(p_thk, encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            stats["opus55_raw_rows"] += 1
            r = json.loads(line)
            if r.get("finish_reason") != "end_turn":
                stats["opus55_dropped_unfinished"] += 1
                continue
            prompt_msgs = r.get("prompt") or []
            ans = (r.get("text") or "").strip()
            if not prompt_msgs or not ans or "```" not in ans:
                stats["opus55_dropped_non_coding_domain"] += 1
                continue
            norm_msgs = [nm for nm in (normalize_message(m) for m in prompt_msgs) if nm]
            u_txt = first_user_prompt(norm_msgs)
            if not CODING_PROMPT_RE.search(u_txt):
                stats["opus55_dropped_non_coding_domain"] += 1
                continue
            # Preserve reasoning if present, else non-thinking
            nm_ans = normalize_message({"role": "assistant", "content": ans, "reasoning": r.get("reasoning")})
            if not nm_ans:
                continue
            norm_msgs.append(nm_ans)
            has_rc = bool(nm_ans.get("reasoning_content"))
            rec = {
                "_prefix": "opus55",
                "id": f"opus55_thk_{r.get('idx', idx)}",
                "source_dataset": OPUS_THINK_REPO,
                "source_subset": "dolci_think_coding",
                "domain": "code",
                "language": "multi",
                "teacher": "claude-opus-5.5",
                "thinking_mode": "on" if has_rc else "off",
                "verified_upstream": False,
                "tools": [],
                "messages": norm_msgs,
            }
            cands.append(("opus55", rec, max_single_chars, 16000))

    print(f"  [Opus 5.5] Pre-filtered coding candidates: {len(cands):,}", flush=True)
    return cands


def load_fable51(token: Optional[str], max_long_chars: int, stats: Counter) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[2/7 Fable 5.1 Max Reasoning] Loading clean 5k/train.jsonl (stripping seed-authoring prompts)...", flush=True)
    p = hf_hub_download(FABLE51_REPO, "5k/train.jsonl", repo_type="dataset", token=token)
    cands: List[Tuple[str, Dict[str, Any], int, int]] = []

    with open(p, encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            stats["fable51_raw_rows"] += 1
            r = json.loads(line)
            raw_msgs = r.get("messages") or []
            norm_msgs: List[Dict[str, Any]] = []
            bad = False
            for m in raw_msgs:
                nm = normalize_message(m)
                if nm is None:
                    bad = True
                    break
                norm_msgs.append(nm)
            if bad or len(norm_msgs) < 3:
                stats["fable51_dropped_malformed"] += 1
                continue
            norm_msgs = coalesce_consecutive_assistant(norm_msgs)
            u_txt = first_user_prompt(norm_msgs)
            if SEED_AUTHORING_RE.search(u_txt):
                stats["fable51_dropped_seed_authoring"] += 1
                continue
            used_tools = get_used_tool_names(norm_msgs)
            if used_tools and not all(is_dev_tool_name(tn) for tn in used_tools):
                stats["fable51_dropped_non_dev_tools"] += 1
                continue
            has_rc = any(m.get("reasoning_content") for m in norm_msgs if m["role"] == "assistant")
            rec = {
                "_prefix": "fable51",
                "id": f"fable51_{idx:05d}",
                "source_dataset": FABLE51_REPO,
                "source_subset": "5k_real_swe",
                "domain": "agent_debugging",
                "language": "multi",
                "teacher": "claude-fable-5.1-max",
                "thinking_mode": "on" if has_rc else "off",
                "verified_upstream": False,
                "tools": [],
                "messages": norm_msgs,
            }
            cands.append(("fable51", rec, max_long_chars, 32000))

    print(f"  [Fable 5.1] Pre-filtered real SWE candidates: {len(cands):,}", flush=True)
    return cands


def load_gpt56_sol(token: Optional[str], max_multi_chars: int, stats: Counter) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[3/7 GPT-5.6 Sol Codex] Loading verified complete trajectories...", flush=True)
    p = hf_hub_download(GPT56_REPO, "traces.jsonl", repo_type="dataset", token=token)
    cands: List[Tuple[str, Dict[str, Any], int, int]] = []
    seen_traj: Set[str] = set()

    with open(p, encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            stats["gpt56_raw_step_rows"] += 1
            r = json.loads(line)
            if r.get("assistant_step") != r.get("assistant_steps"):
                stats["gpt56_dropped_prefix_step"] += 1
                continue
            tid = str(r.get("source_trajectory_id") or idx)
            if tid in seen_traj:
                continue
            seen_traj.add(tid)
            if str(r.get("domain") or "").lower() not in ("coding", "harness", "security"):
                stats["gpt56_dropped_non_coding"] += 1
                continue

            raw_msgs = r.get("messages") or []
            norm_msgs: List[Dict[str, Any]] = []
            bad = False
            for m in raw_msgs:
                nm = normalize_message(m)
                if nm is None:
                    bad = True
                    break
                norm_msgs.append(nm)
            if bad or len(norm_msgs) < 3:
                stats["gpt56_dropped_malformed"] += 1
                continue
            norm_msgs = coalesce_consecutive_assistant(norm_msgs)
            u_txt = first_user_prompt(norm_msgs)
            if SEED_AUTHORING_RE.search(u_txt):
                stats["gpt56_dropped_seed_authoring"] += 1
                continue

            tools = normalize_tools(r.get("tools"))
            has_rc = any(m.get("reasoning_content") for m in norm_msgs if m["role"] == "assistant")
            rec = {
                "_prefix": "gpt56",
                "id": f"gpt56_{hashlib.sha256(tid.encode()).hexdigest()[:16]}",
                "source_dataset": GPT56_REPO,
                "source_subset": str(r.get("category") or r.get("domain") or "coding"),
                "domain": "agent_debugging",
                "language": str(r.get("lang") or "multi"),
                "teacher": "gpt-5.6-sol-codex",
                "thinking_mode": "on" if has_rc else "off",
                "verified_upstream": bool(r.get("verifier")),
                "tools": tools,
                "messages": norm_msgs,
            }
            cands.append(("gpt56", rec, max_multi_chars, 28000))

    print(f"  [GPT-5.6 Sol] Pre-filtered complete candidates: {len(cands):,}", flush=True)
    return cands


def load_deepseek41(token: Optional[str], max_multi_chars: int, stats: Counter) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[4/7 DeepSeek-V4.1-Flash] Loading execution-verified SWE agent trajectories...", flush=True)
    p = hf_hub_download(DS41_REPO, "train_v3.jsonl", repo_type="dataset", token=token)
    cands: List[Tuple[str, Dict[str, Any], int, int]] = []

    with open(p, encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            stats["ds41_raw_rows"] += 1
            r = json.loads(line)
            dom = str(r.get("domain") or "").strip().lower()
            if dom not in KEEP_DS41_DOMAINS:
                stats["ds41_dropped_non_swe_domain"] += 1
                continue
            raw_msgs = r.get("messages") or []
            norm_msgs: List[Dict[str, Any]] = []
            bad = False
            for m in raw_msgs:
                nm = normalize_message(m)
                if nm is None:
                    bad = True
                    break
                norm_msgs.append(nm)
            if bad or len(norm_msgs) < 3:
                stats["ds41_dropped_malformed"] += 1
                continue
            norm_msgs = coalesce_consecutive_assistant(norm_msgs)
            used_tools = get_used_tool_names(norm_msgs)
            if used_tools and not all(is_dev_tool_name(tn) for tn in used_tools):
                stats["ds41_dropped_non_dev_tools"] += 1
                continue
            has_rc = any(m.get("reasoning_content") for m in norm_msgs if m["role"] == "assistant")
            rid = str(r.get("id") or idx)
            rec = {
                "_prefix": "ds41",
                "id": f"ds41_{hashlib.sha256(rid.encode()).hexdigest()[:16]}",
                "source_dataset": DS41_REPO,
                "source_subset": dom,
                "domain": "agent_debugging",
                "language": "multi",
                "teacher": "deepseek-v4.1-flash",
                "thinking_mode": "on" if has_rc else "off",
                "verified_upstream": True,
                "tools": [],
                "messages": norm_msgs,
            }
            cands.append(("ds41", rec, max_multi_chars, 28000))

    print(f"  [DeepSeek-V4.1] Pre-filtered SWE candidates: {len(cands):,}", flush=True)
    return cands


def load_qwen4_onpolicy(
    token: Optional[str],
    n_shards: int,
    max_rows: int,
    max_single_chars: int,
    rng: random.Random,
    stats: Counter,
) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print(f"\n[5/7 Qwen4-35B-A3B On-Policy] Loading opencode anchor from {n_shards} shards in parallel...", flush=True)
    shard_names = [f"data/train-{i:05d}-of-00020.parquet" for i in range(n_shards)]

    def dl_shard(fn: str) -> str:
        return hf_hub_download(QWEN4_TRACES_REPO, fn, repo_type="dataset", token=token)

    with ThreadPoolExecutor(max_workers=min(8, n_shards)) as tex:
        paths = list(tex.map(dl_shard, shard_names))

    cands: List[Tuple[str, Dict[str, Any], int, int]] = []
    for p in paths:
        tbl = pq.read_table(p, columns=["prompt_id", "source", "mode", "enable_thinking", "finish_reason", "prompt", "response"])
        data = {c: tbl[c].to_pylist() for c in tbl.column_names}
        for i in range(tbl.num_rows):
            stats["qwen4_raw_rows"] += 1
            if data["source"][i] != "opencode":
                stats["qwen4_dropped_non_opencode"] += 1
                continue
            if data["finish_reason"][i] != "stop":
                stats["qwen4_dropped_truncated"] += 1
                continue
            mode = data["mode"][i]
            if mode not in ("chat_think", "chat_nothink"):
                stats["qwen4_dropped_non_chat"] += 1
                continue

            raw_prompt = data["prompt"][i] or ""
            raw_resp = data["response"][i] or ""
            u_match = QWEN_USER_RE.findall(raw_prompt)
            if not u_match:
                stats["qwen4_dropped_parse"] += 1
                continue
            user_txt = u_match[-1].strip()
            if not user_txt or len(user_txt) < 20:
                stats["qwen4_dropped_parse"] += 1
                continue

            # Parse native Qwen4 response: thinking mode has `reasoning</think>answer`
            is_think = bool(data["enable_thinking"][i]) and mode == "chat_think"
            reasoning_txt = ""
            ans_txt = raw_resp.strip()
            if is_think:
                if "</think>" in raw_resp:
                    r_part, a_part = raw_resp.split("</think>", 1)
                    reasoning_txt = r_part.replace("<think>", "").strip()
                    ans_txt = a_part.strip()
                else:
                    stats["qwen4_dropped_missing_end_think"] += 1
                    continue
            else:
                # Strip empty </think> if present in nothink mode
                if ans_txt.startswith("</think>"):
                    ans_txt = ans_txt[len("</think>") :].strip()
                elif "<think></think>" in ans_txt:
                    ans_txt = ans_txt.replace("<think></think>", "", 1).strip()

            if not ans_txt:
                stats["qwen4_dropped_empty"] += 1
                continue

            asst_msg: Dict[str, Any] = {"role": "assistant", "content": ans_txt}
            if is_think and reasoning_txt:
                asst_msg["reasoning_content"] = reasoning_txt
            msgs = [{"role": "user", "content": user_txt}, asst_msg]
            rec = {
                "_prefix": "qwen4",
                "id": f"qwen4_oc_{data['prompt_id'][i]}",
                "source_dataset": QWEN4_TRACES_REPO,
                "source_subset": f"opencode_{mode}",
                "domain": "code",
                "language": "multi",
                "teacher": "qwen4-35b-a3b-onpolicy",
                "thinking_mode": "on" if (is_think and reasoning_txt) else "off",
                "verified_upstream": False,
                "tools": [],
                "messages": msgs,
            }
            cands.append(("qwen4", rec, max_single_chars, 16000))

    if len(cands) > max_rows:
        rng.shuffle(cands)
        cands = cands[:max_rows]
    print(f"  [Qwen4 On-Policy] Pre-filtered opencode anchor candidates: {len(cands):,}", flush=True)
    return cands


def load_fable5(api: HfApi, token: Optional[str], max_multi_chars: int, stats: Counter) -> List[Tuple[str, Dict[str, Any], int, int]]:
    files = sorted(
        s.rfilename
        for s in api.dataset_info(FABLE5_REPO).siblings
        if s.rfilename.startswith("data/train-") and s.rfilename.endswith(".parquet")
    )
    print(f"\n[6/7 Fable-5] Scanning {len(files)} shards in parallel...", flush=True)
    seen_sha: Set[str] = set()
    cands: List[Tuple[str, Dict[str, Any], int, int]] = []

    def fetch_shard(fn: str) -> pq.Table:
        p = hf_hub_download(FABLE5_REPO, fn, repo_type="dataset", token=token)
        return pq.read_table(p)

    with ThreadPoolExecutor(max_workers=8) as tex:
        for tbl in tex.map(fetch_shard, files):
            col_data = {c: tbl[c].to_pylist() for c in tbl.column_names}
            for i in range(tbl.num_rows):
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
                bad = False
                for m in raw_msgs:
                    nm = normalize_message(m)
                    if nm is None:
                        bad = True
                        break
                    norm_msgs.append(nm)
                if bad or len(norm_msgs) < 3:
                    stats["fable_dropped_malformed_msg"] += 1
                    continue
                norm_msgs = coalesce_consecutive_assistant(norm_msgs)

                sys_txt = " ".join(m.get("content", "") for m in norm_msgs if m["role"] == "system").lower()
                if "fictional tools" in sys_txt:
                    stats["fable_dropped_fictional_tools"] += 1
                    continue
                used_tools = get_used_tool_names(norm_msgs)
                if used_tools and not any(is_dev_tool_name(tn) for tn in used_tools):
                    stats["fable_dropped_non_dev_tools"] += 1
                    continue

                has_rc = any(m.get("reasoning_content") for m in norm_msgs if m["role"] == "assistant")
                rec = {
                    "_prefix": "fable",
                    "id": f"fable5_{sha[:16]}",
                    "source_dataset": FABLE5_REPO,
                    "source_subset": str(col_data["category"][i] or "agent"),
                    "domain": "agent_debugging",
                    "language": lang_val or "unknown",
                    "teacher": "claude-fable-5",
                    "thinking_mode": "on" if has_rc else "off",
                    "verified_upstream": bool(col_data["verifier"][i]),
                    "tools": [],
                    "messages": norm_msgs,
                }
                cands.append(("fable", rec, max_multi_chars, 24000))

    print(f"  [Fable-5] Pre-filtered pure coding candidates: {len(cands):,}", flush=True)
    return cands


def load_r0b0tlab(
    api: HfApi,
    token: Optional[str],
    max_single_chars: int,
    max_multi_chars: int,
    non_thinking_ratio: float,
    rng: random.Random,
    stats: Counter,
) -> List[Tuple[str, Dict[str, Any], int, int]]:
    r_files = [s.rfilename for s in api.dataset_info(R0B0T_REPO).siblings]
    can_trains = sorted(f for f in r_files if f.startswith("data/canonical/train-") and "-of-00006.parquet" in f)
    print(f"\n[7/7 r0b0tlab] Scanning {len(can_trains)} canonical shards in parallel...", flush=True)

    def dl_shard(fn: str) -> pq.Table:
        p = hf_hub_download(R0B0T_REPO, fn, repo_type="dataset", token=token)
        return pq.read_table(p)

    seen_dedup_clusters: Set[str] = set()
    cands: List[Tuple[str, Dict[str, Any], int, int]] = []

    with ThreadPoolExecutor(max_workers=6) as tex:
        for tbl in tex.map(dl_shard, can_trains):
            col_data = {c: tbl[c].to_pylist() for c in tbl.column_names}
            for i in range(tbl.num_rows):
                stats["r0b0t_raw_rows"] += 1
                dom = str(col_data["domain"][i] or "")
                if dom not in KEEP_R0B0T_DOMAINS:
                    stats["r0b0t_dropped_non_coding_domain"] += 1
                    continue
                src_name = str(col_data["source"][i] or "")
                if src_name.strip().lower() in BLACKLIST_SOURCES:
                    stats["r0b0t_dropped_benchmark_source"] += 1
                    continue
                d_cid = col_data["dedup_cluster_id"][i]
                if d_cid and d_cid in seen_dedup_clusters:
                    stats["r0b0t_dropped_dup_cluster"] += 1
                    continue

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
                bad = False
                for m in raw_msgs:
                    nm = normalize_message(m)
                    if nm is None:
                        bad = True
                        break
                    norm_msgs.append(nm)
                if bad or len(norm_msgs) < 2:
                    stats["r0b0t_dropped_malformed_msg"] += 1
                    continue
                norm_msgs = coalesce_consecutive_assistant(norm_msgs)

                if dom in ("agent_tool", "executed_tool_recovery"):
                    used_tools = get_used_tool_names(norm_msgs)
                    if used_tools and not any(is_dev_tool_name(tn) for tn in used_tools):
                        stats["r0b0t_dropped_non_dev_agent_tool"] += 1
                        continue

                if d_cid:
                    seen_dedup_clusters.add(d_cid)

                tools = normalize_tools(col_data["tools_json"][i])
                teacher = str(col_data["teacher_model"][i] or "unknown")
                asst_turns = sum(1 for m in norm_msgs if m["role"] == "assistant")

                thinking_mode = "on"
                if dom == "code" and asst_turns == 1 and not tools and rng.random() < non_thinking_ratio:
                    for m in norm_msgs:
                        if m["role"] == "assistant":
                            m.pop("reasoning_content", None)
                    thinking_mode = "off"
                    stats["r0b0t_converted_non_thinking"] += 1
                elif not any(m.get("reasoning_content") for m in norm_msgs if m["role"] == "assistant"):
                    thinking_mode = "off"

                char_limit = max_single_chars if asst_turns <= 1 else max_multi_chars
                think_limit = 16000 if asst_turns <= 1 else 24000
                rec = {
                    "_prefix": "r0b0t",
                    "id": f"r0b0t_{col_data['id'][i][:16]}",
                    "source_dataset": R0B0T_REPO,
                    "source_subset": src_name,
                    "domain": dom,
                    "language": "multi",
                    "teacher": teacher,
                    "thinking_mode": thinking_mode,
                    "verified_upstream": bool(vp is True),
                    "tools": tools,
                    "messages": norm_msgs,
                }
                cands.append(("r0b0t", rec, char_limit, think_limit))

    print(f"  [r0b0tlab] Pre-filtered coding candidates: {len(cands):,}", flush=True)
    return cands


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6.1 (v2) Parallel Frontier Coding Dataset Curation.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bim-prompt", type=Path, default=None)
    parser.add_argument("--max-single-chars", type=int, default=32000, help="~8K tokens max for single-turn code.")
    parser.add_argument("--max-multi-chars", type=int, default=96000, help="~24K tokens max for multi-turn SWE agent traces.")
    parser.add_argument("--max-fable51-chars", type=int, default=128000, help="~32K tokens max for Fable-5.1 long-horizon SWE.")
    parser.add_argument("--qwen4-shards", type=int, default=6, help="Number of Qwen4-35B-A3B-Traces shards to scan for opencode anchor.")
    parser.add_argument("--qwen4-max-rows", type=int, default=4000, help="Max on-policy Qwen4-35B-A3B coding anchor rows.")
    parser.add_argument("--non-thinking-ratio", type=float, default=0.20, help="Fraction of single-turn r0b0tlab code converted to non-thinking.")
    parser.add_argument("--val-ratio", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    n_workers = os.cpu_count() or 4
    print(f"[Init] Using {n_workers} parallel CPU workers", flush=True)

    rng = random.Random(args.seed)
    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bench_ngrams, bench_prefixes = build_benchmark_decontam_index(args.bim_prompt)

    stats: Counter = Counter()
    seen_prompt_hashes: Set[str] = set()
    all_recs: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_filter_worker,
        initargs=(bench_ngrams, bench_prefixes),
    ) as pex:
        # Priority order: strongest frontier teachers first so dedup always keeps the best teacher
        source_batches = [
            load_opus55(token, args.max_single_chars, stats),
            load_fable51(token, args.max_fable51_chars, stats),
            load_gpt56_sol(token, args.max_multi_chars, stats),
            load_deepseek41(token, args.max_multi_chars, stats),
            load_qwen4_onpolicy(token, args.qwen4_shards, args.qwen4_max_rows, args.max_single_chars, rng, stats),
            load_fable5(api, token, args.max_multi_chars, stats),
            load_r0b0tlab(api, token, args.max_single_chars, args.max_multi_chars, args.non_thinking_ratio, rng, stats),
        ]
        for batch in source_batches:
            kept = parallel_filter_and_dedup(pex, batch, seen_prompt_hashes, stats, n_workers)
            all_recs.extend(kept)

    rng.shuffle(all_recs)

    # Stratified train / val split by (teacher, domain)
    by_bucket: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in all_recs:
        by_bucket.setdefault((r["teacher"], r["domain"]), []).append(r)

    train_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    for _, items in sorted(by_bucket.items()):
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
    with ThreadPoolExecutor(max_workers=2) as tex:
        f1 = tex.submit(write_jsonl, train_path, train_recs)
        f2 = tex.submit(write_jsonl, val_path, val_recs)
        f1.result()
        f2.result()

    summary = {
        "version": "v2_frontier_mix",
        "elapsed_seconds": round(time.time() - t0, 1),
        "cpu_workers": n_workers,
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
    print("\n=== V2 CURATION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
