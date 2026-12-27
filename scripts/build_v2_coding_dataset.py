#!/usr/bin/env python3
"""
Stage 6.1 (v3) — Multi-Core Frontier Coding Dataset Curation, AST/JSON Verification,
13-Gram Decontamination & Native Qwen4 Normalization for `PQEP50-v2` Healing.

Frontier Sources (priority-ordered so cross-source dedup keeps the strongest teacher):
  1. `ortexvortex/Qwen4Max-Hy4Flash-Distill` (Apache-2.0, Nov 2026)
     - 100% test-suite-verified OpenCode repo runs from `Qwen4-Max (xhigh)` & `Hy4-Flash (high)`.
  2. `nebius/SWE-rebench-leaderboard-trajectories` (CC-BY-4.0, Nov 2026)
     - Strictly `resolved == 1` passing GitHub issue trajectories from frontier models
       (`claude-opus-5`, `gpt-5.6-sol`, `claude-sonnet-5`, `claude-opus-4.8`, `deepseek-v4-pro`,
        `gpt-5.6-luna`, `grok-4.5`, `claude-fable-5`, `glm-5.2`), 1 best passing run per issue.
  3. Claude Opus 5.5 (`asparius/dolci-instruct-sft-opus5.5` + `asparius/dolci-think-sft-opus5.5`)
     - Strictly `domain == "Coding"` (instruct) and code-fenced programming prompts (think).
  4. `greghavens/gpt-5.6-sol-coding-and-debugging-traces` (CC-BY-4.0)
     - Verified complete Codex CLI trajectories (`acceptance-tests+quality-review`).
  5. `jadaspecialist/DeepSeek-V4.1-Flash-Agentic-Reasoning-Traces` (Apache-2.0, Dec 2026)
     - 100% execution-verified multi-turn SWE agent traces with native `reasoning_content`.
  6. `Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill` (Apache-2.0, Nov 2026)
     - Hard algorithmic & competitive programming (`codeforces` / `code_contests`) with `<think>`.
  7. `Roman1111111/GPT-5.6-luna-reasoning-102881x` (MIT)
     - Strictly filtered via `topic_summary` to `Python coding` + `Software security repair`
       (hard-excluding math/customer-service/science/humanities) with full `<think>`.
  8. `shisuiki/Qwen4-35B-A3B-Traces` (Apache-2.0, Dec 2026)
     - Unpruned `Qwen/Qwen4-35B-A3B` on-policy `opencode` rollouts (`finish_reason == "stop"`).
  9. `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x` (`5k/train.jsonl` real SWE only)
     + `DSFFGFG456/fable-5-coding-and-debugging-traces` (pure coding/debugging).
 10. `r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation`
     - All verified dev-tool/executable rows + capped high-format single-turn `code` anchor so
       Nov–Dec 2026 frontier & verified SWE teachers dominate (>75% of the corpus).

All CPU-heavy AST, 13-gram decontamination, and hygiene validation runs across all CPU cores
via `ProcessPoolExecutor`.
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
QWEN4MAX_HY4_REPO = "ortexvortex/Qwen4Max-Hy4Flash-Distill"
NEBIUS_SWE_REPO = "nebius/SWE-rebench-leaderboard-trajectories"
DS41_COMP_REPO = "Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill"
GPT56_LUNA_REPO = "Roman1111111/GPT-5.6-luna-reasoning-102881x"
OPUS_INSTRUCT_REPO = "asparius/dolci-instruct-sft-opus5.5"
OPUS_THINK_REPO = "asparius/dolci-think-sft-opus5.5"
FABLE51_REPO = "MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x"
GPT56_SOL_REPO = "greghavens/gpt-5.6-sol-coding-and-debugging-traces"
DS41_AGENT_REPO = "jadaspecialist/DeepSeek-V4.1-Flash-Agentic-Reasoning-Traces"
QWEN4_TRACES_REPO = "shisuiki/Qwen4-35B-A3B-Traces"
FABLE5_REPO = "DSFFGFG456/fable-5-coding-and-debugging-traces"
R0B0T_REPO = "r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation"

# Priority ranking for SWE-rebench resolved frontier models (lower index = preferred per issue)
NEBIUS_FRONTIER_PRIORITY = [
    "claude-opus-5",
    "gpt-5.6-sol",
    "claude-sonnet-5",
    "claude-opus-4.8",
    "deepseek-v4-pro",
    "gpt-5.6-luna",
    "claude-fable-5",
    "grok-4.5",
    "glm-5.2",
    "gpt-5.5",
]
NEBIUS_PRIORITY_MAP = {m: i for i, m in enumerate(NEBIUS_FRONTIER_PRIORITY)}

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

BLACKLIST_SOURCES = {"mbpp", "humaneval", "humaneval+", "mbpp+", "evalplus", "human_eval"}
NON_CODE_LANGS = {"", "en", "english", "non-code", "none", "unknown", "natural"}

DEV_TOOL_ALLOWLIST = {
    "bash", "bash_terminal", "read", "write", "edit", "grep", "glob", "find", "ls", "shell", "terminal",
    "read_file", "write_file", "edit_file", "patch_file", "list_files", "search_files",
    "run_python", "run_command", "run_file", "list_dir", "search", "finish", "submit",
    "exec", "execute", "wait", "file_change", "str_replace_editor", "apply_patch",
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

LUNA_KEEP_TOPIC_RE = re.compile(
    r"^(?:python coding|software security repair|coding|programming|algorithm|rust coding|go coding|"
    r"typescript coding|javascript coding|c\+\+ coding|sql coding|bash coding|debugging|code review)",
    flags=re.I,
)
LUNA_BAN_TOPIC_RE = re.compile(
    r"math problem|customer-service|chemistry|physics|biology|literature|history|mathematics|gsm8k|mathqa|numglue",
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


def is_dev_tool_name(name: str) -> bool:
    low = (name or "").strip().lower()
    if low in DEV_TOOL_ALLOWLIST:
        return True
    if low.startswith("mcp__k3_sandbox__"):
        return True
    return any(
        tok in low
        for tok in ("file", "python", "bash", "shell", "git", "code", "sql", "patch", "grep", "test", "build", "lint", "exec", "edit", "view", "terminal")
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
# Multiprocessing worker for parallel AST + 13-gram + hygiene validation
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
# Source loaders (all 10 frontier coding sources)
# ---------------------------------------------------------------------------
def load_qwen4max_hy4(
    token: Optional[str],
    max_hy4_rows: int,
    max_multi_chars: int,
    rng: random.Random,
    stats: Counter,
) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[1/10 Qwen4-Max + Hy4-Flash] Loading 100% test-suite-verified OpenCode trajectories...", flush=True)
    shards = [f"data/train-{i:05d}-of-00004.jsonl" for i in range(4)]

    def dl(fn: str) -> str:
        return hf_hub_download(QWEN4MAX_HY4_REPO, fn, repo_type="dataset", token=token)

    with ThreadPoolExecutor(max_workers=4) as tex:
        paths = list(tex.map(dl, shards))

    q4m_cands: List[Tuple[str, Dict[str, Any], int, int]] = []
    hy4_cands: List[Tuple[str, Dict[str, Any], int, int]] = []

    for p in paths:
        with open(p, encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                stats["q4m_hy4_raw_rows"] += 1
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
                    stats["q4m_hy4_dropped_malformed"] += 1
                    continue
                norm_msgs = coalesce_consecutive_assistant(norm_msgs)
                used_tools = get_used_tool_names(norm_msgs)
                if used_tools and not all(is_dev_tool_name(tn) for tn in used_tools):
                    stats["q4m_hy4_dropped_non_dev_tools"] += 1
                    continue

                raw_t = str(r.get("teacher") or "").strip().lower()
                is_q4m = "qwen4" in raw_t
                teacher_label = "qwen4-max-xhigh" if is_q4m else "hy4-flash-high"
                tools = normalize_tools(r.get("tools"))
                has_rc = any(m.get("reasoning_content") for m in norm_msgs if m["role"] == "assistant")
                rid = str(r.get("id") or f"{teacher_label}_{idx}")
                rec = {
                    "_prefix": "q4m_hy4",
                    "id": f"q4mh4_{hashlib.sha256(rid.encode()).hexdigest()[:16]}",
                    "source_dataset": QWEN4MAX_HY4_REPO,
                    "source_subset": str(r.get("kind") or "opencode"),
                    "domain": "agent_debugging",
                    "language": "python",
                    "teacher": teacher_label,
                    "thinking_mode": "on" if has_rc else "off",
                    "verified_upstream": True,
                    "tools": tools,
                    "messages": norm_msgs,
                }
                if is_q4m:
                    q4m_cands.append(("q4m_hy4", rec, int(max_multi_chars * 1.15), 28000))
                else:
                    # Pre-screen rough length before sampling Hy4 Flash so sampled rows fit
                    approx_chars = sum(len(m.get("content", "")) + len(m.get("reasoning_content", "")) for m in norm_msgs)
                    if approx_chars <= max_multi_chars:
                        hy4_cands.append(("q4m_hy4", rec, max_multi_chars, 28000))
                    else:
                        stats["q4m_hy4_dropped_too_long"] += 1

    if len(hy4_cands) > max_hy4_rows:
        rng.shuffle(hy4_cands)
        stats["q4m_hy4_subsampled_hy4"] += len(hy4_cands) - max_hy4_rows
        hy4_cands = hy4_cands[:max_hy4_rows]

    cands = q4m_cands + hy4_cands
    print(f"  [Qwen4-Max + Hy4-Flash] Pre-filtered verified candidates: Qwen4-Max={len(q4m_cands):,} | Hy4-Flash={len(hy4_cands):,}", flush=True)
    return cands


def _nebius_events_to_messages(traj: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    events = traj.get("events") or []
    if not events:
        return None
    msgs: List[Dict[str, Any]] = []
    # Seed initial system/user prompt from prompt event or top-level prompts
    prompt_added = False
    for ev in events:
        et = ev.get("type")
        if et == "prompt" and not prompt_added:
            for pm in ev.get("messages") or []:
                nm = normalize_message(pm)
                if nm:
                    msgs.append(nm)
            prompt_added = True
        elif et in ("assistant_message", "final_message"):
            ct = str(ev.get("content") or "").strip()
            rc = str(ev.get("reasoning") or ev.get("reasoning_content") or "").strip()
            if ct or rc:
                m: Dict[str, Any] = {"role": "assistant", "content": ct}
                if rc:
                    m["reasoning_content"] = rc
                msgs.append(m)
        elif et == "tool_call":
            tname = str(ev.get("tool") or "").strip()
            targs = ev.get("input")
            if isinstance(targs, str):
                try:
                    targs = json.loads(targs)
                except Exception:
                    targs = {"input": targs}
            elif not isinstance(targs, dict):
                targs = {"input": targs} if targs is not None else {}
            if not tname or not is_dev_tool_name(tname):
                return None
            tc = {
                "id": str(ev.get("tool_call_id") or f"call_{ev.get('seq', len(msgs))}"),
                "type": "function",
                "function": {"name": tname, "arguments": targs},
            }
            msgs.append({"role": "assistant", "content": "", "tool_calls": [tc]})
        elif et == "tool_result":
            t_out = ev.get("content")
            if t_out is None:
                t_out = ""
            elif not isinstance(t_out, str):
                t_out = json.dumps(t_out, ensure_ascii=False)
            # Cap overly huge single tool outputs to keep signal crisp
            if len(t_out) > 12000:
                t_out = t_out[:10000] + "\n...[truncated]..."
            tm: Dict[str, Any] = {"role": "tool", "content": t_out}
            if ev.get("tool_call_id"):
                tm["tool_call_id"] = str(ev["tool_call_id"])
            msgs.append(tm)

    if not prompt_added and traj.get("prompts"):
        head = [nm for nm in (normalize_message(pm) for pm in traj["prompts"]) if nm]
        msgs = head + msgs

    msgs = coalesce_consecutive_assistant(msgs)
    if len(msgs) < 4 or not first_user_prompt(msgs):
        return None
    return msgs


def load_nebius_swe_rebench(
    api: HfApi,
    token: Optional[str],
    max_rows: int,
    max_multi_chars: int,
    stats: Counter,
) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[2/10 Nebius SWE-rebench Leaderboard] Loading resolved=1 frontier GitHub issue trajectories...", flush=True)
    all_pqs = sorted(
        s.rfilename
        for s in api.dataset_info(NEBIUS_SWE_REPO).siblings
        if s.rfilename.endswith(".parquet")
    )

    def dl(fn: str) -> pq.Table:
        p = hf_hub_download(NEBIUS_SWE_REPO, fn, repo_type="dataset", token=token)
        return pq.read_table(
            p,
            columns=["trajectory_id", "instance_id", "programming_language", "canonical_model", "scaffold", "resolved", "trajectory"],
        )

    # Pick 1 best resolved frontier trajectory per unique GitHub instance_id
    best_per_instance: Dict[str, Tuple[int, int, Dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=8) as tex:
        for tbl in tex.map(dl, all_pqs):
            col = {c: tbl[c].to_pylist() for c in tbl.column_names}
            for i in range(tbl.num_rows):
                stats["nebius_raw_rows"] += 1
                if col["resolved"][i] != 1:
                    stats["nebius_dropped_unresolved"] += 1
                    continue
                cm = str(col["canonical_model"][i] or "").strip().lower()
                if cm not in NEBIUS_PRIORITY_MAP:
                    stats["nebius_dropped_non_frontier_model"] += 1
                    continue
                prio = NEBIUS_PRIORITY_MAP[cm]
                iid = str(col["instance_id"][i] or col["trajectory_id"][i])
                raw_traj = col["trajectory"][i]
                if not raw_traj or len(raw_traj) > max_multi_chars * 2:
                    stats["nebius_dropped_too_long"] += 1
                    continue
                prev = best_per_instance.get(iid)
                if prev is not None and (prio > prev[0] or (prio == prev[0] and len(raw_traj) >= prev[1])):
                    stats["nebius_dropped_dup_instance"] += 1
                    continue
                best_per_instance[iid] = (
                    prio,
                    len(raw_traj),
                    {
                        "tid": str(col["trajectory_id"][i]),
                        "iid": iid,
                        "lang": str(col["programming_language"][i] or "multi"),
                        "model": cm,
                        "scaffold": str(col["scaffold"][i] or "swe"),
                        "raw_traj": raw_traj,
                    },
                )

    # Sort by frontier model priority so Opus 5 / GPT-5.6 Sol / Sonnet 5 come first
    ordered = sorted(best_per_instance.values(), key=lambda x: (x[0], x[1]))
    cands: List[Tuple[str, Dict[str, Any], int, int]] = []
    for _, _, item in ordered:
        if len(cands) >= max_rows:
            break
        try:
            traj = json.loads(item["raw_traj"])
        except Exception:
            stats["nebius_dropped_bad_json"] += 1
            continue
        msgs = _nebius_events_to_messages(traj)
        if not msgs:
            stats["nebius_dropped_malformed"] += 1
            continue
        approx_chars = sum(len(m.get("content", "")) + len(m.get("reasoning_content", "")) for m in msgs)
        if approx_chars > max_multi_chars:
            stats["nebius_dropped_too_long"] += 1
            continue
        has_rc = any(m.get("reasoning_content") for m in msgs if m["role"] == "assistant")
        rec = {
            "_prefix": "nebius",
            "id": f"nebius_{hashlib.sha256(item['tid'].encode()).hexdigest()[:16]}",
            "source_dataset": NEBIUS_SWE_REPO,
            "source_subset": f"swe_rebench_{item['scaffold']}",
            "domain": "agent_debugging",
            "language": item["lang"],
            "teacher": f"rebench-{item['model']}",
            "thinking_mode": "on" if has_rc else "off",
            "verified_upstream": True,
            "tools": [],
            "messages": msgs,
        }
        cands.append(("nebius", rec, max_multi_chars, 28000))

    print(f"  [Nebius SWE-rebench] Pre-filtered resolved frontier candidates: {len(cands):,}", flush=True)
    return cands


def load_opus55(token: Optional[str], max_single_chars: int, stats: Counter) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[3/10 Opus 5.5] Loading dolci-instruct (Coding) + dolci-think (strict coding filter)...", flush=True)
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
            if not CODING_PROMPT_RE.search(first_user_prompt(norm_msgs)):
                stats["opus55_dropped_non_coding_domain"] += 1
                continue
            nm_ans = normalize_message({"role": "assistant", "content": ans, "reasoning": r.get("reasoning")})
            if not nm_ans:
                continue
            norm_msgs.append(nm_ans)
            rec = {
                "_prefix": "opus55",
                "id": f"opus55_thk_{r.get('idx', idx)}",
                "source_dataset": OPUS_THINK_REPO,
                "source_subset": "dolci_think_coding",
                "domain": "code",
                "language": "multi",
                "teacher": "claude-opus-5.5",
                "thinking_mode": "on" if nm_ans.get("reasoning_content") else "off",
                "verified_upstream": False,
                "tools": [],
                "messages": norm_msgs,
            }
            cands.append(("opus55", rec, max_single_chars, 16000))

    print(f"  [Opus 5.5] Pre-filtered coding candidates: {len(cands):,}", flush=True)
    return cands


def load_gpt56_sol(token: Optional[str], max_multi_chars: int, stats: Counter) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[4/10 GPT-5.6 Sol Codex] Loading verified complete trajectories...", flush=True)
    p = hf_hub_download(GPT56_SOL_REPO, "traces.jsonl", repo_type="dataset", token=token)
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

            norm_msgs: List[Dict[str, Any]] = []
            bad = False
            for m in r.get("messages") or []:
                nm = normalize_message(m)
                if nm is None:
                    bad = True
                    break
                norm_msgs.append(nm)
            if bad or len(norm_msgs) < 3:
                stats["gpt56_dropped_malformed"] += 1
                continue
            norm_msgs = coalesce_consecutive_assistant(norm_msgs)
            if SEED_AUTHORING_RE.search(first_user_prompt(norm_msgs)):
                stats["gpt56_dropped_seed_authoring"] += 1
                continue

            tools = normalize_tools(r.get("tools"))
            has_rc = any(m.get("reasoning_content") for m in norm_msgs if m["role"] == "assistant")
            rec = {
                "_prefix": "gpt56",
                "id": f"gpt56_{hashlib.sha256(tid.encode()).hexdigest()[:16]}",
                "source_dataset": GPT56_SOL_REPO,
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


def load_deepseek41_agent(token: Optional[str], max_multi_chars: int, stats: Counter) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[5/10 DeepSeek-V4.1-Flash Agentic] Loading execution-verified SWE trajectories...", flush=True)
    p = hf_hub_download(DS41_AGENT_REPO, "train_v3.jsonl", repo_type="dataset", token=token)
    cands: List[Tuple[str, Dict[str, Any], int, int]] = []

    with open(p, encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            stats["ds41_agent_raw_rows"] += 1
            r = json.loads(line)
            dom = str(r.get("domain") or "").strip().lower()
            if dom not in KEEP_DS41_DOMAINS:
                stats["ds41_agent_dropped_non_swe"] += 1
                continue
            norm_msgs: List[Dict[str, Any]] = []
            bad = False
            for m in r.get("messages") or []:
                nm = normalize_message(m)
                if nm is None:
                    bad = True
                    break
                norm_msgs.append(nm)
            if bad or len(norm_msgs) < 3:
                stats["ds41_agent_dropped_malformed"] += 1
                continue
            norm_msgs = coalesce_consecutive_assistant(norm_msgs)
            used_tools = get_used_tool_names(norm_msgs)
            if used_tools and not all(is_dev_tool_name(tn) for tn in used_tools):
                stats["ds41_agent_dropped_non_dev_tools"] += 1
                continue
            has_rc = any(m.get("reasoning_content") for m in norm_msgs if m["role"] == "assistant")
            rid = str(r.get("id") or idx)
            rec = {
                "_prefix": "ds41_agent",
                "id": f"ds41a_{hashlib.sha256(rid.encode()).hexdigest()[:16]}",
                "source_dataset": DS41_AGENT_REPO,
                "source_subset": dom,
                "domain": "agent_debugging",
                "language": "multi",
                "teacher": "deepseek-v4.1-flash",
                "thinking_mode": "on" if has_rc else "off",
                "verified_upstream": True,
                "tools": [],
                "messages": norm_msgs,
            }
            cands.append(("ds41_agent", rec, max_multi_chars, 28000))

    print(f"  [DeepSeek-V4.1 Agentic] Pre-filtered SWE candidates: {len(cands):,}", flush=True)
    return cands


def load_deepseek41_competitive(
    token: Optional[str],
    max_rows: int,
    max_comp_chars: int,
    rng: random.Random,
    stats: Counter,
) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[6/10 DeepSeek-V4.1-Flash Competitive Coding] Loading hard algorithmic coding traces...", flush=True)
    p = hf_hub_download(DS41_COMP_REPO, "data/train.jsonl", repo_type="dataset", token=token)
    cands: List[Tuple[str, Dict[str, Any], int, int]] = []

    with open(p, encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            stats["ds41_comp_raw_rows"] += 1
            if len(line) > max_comp_chars * 1.4:
                stats["ds41_comp_dropped_too_long"] += 1
                continue
            r = json.loads(line)
            u_txt = str(r.get("input") or "").strip()
            a_txt = str(r.get("output") or "").strip()
            if not u_txt or not a_txt or "```" not in a_txt:
                stats["ds41_comp_dropped_empty"] += 1
                continue
            nm_ans = normalize_message({"role": "assistant", "content": a_txt})
            if not nm_ans or not nm_ans.get("content"):
                stats["ds41_comp_dropped_malformed"] += 1
                continue
            meta = r.get("meta") or {}
            rid = str(r.get("id") or idx)
            rec = {
                "_prefix": "ds41_comp",
                "id": f"ds41c_{hashlib.sha256(rid.encode()).hexdigest()[:16]}",
                "source_dataset": DS41_COMP_REPO,
                "source_subset": str(meta.get("upstream_dataset") or "competitive_coding"),
                "domain": "competitive_code",
                "language": "python",
                "teacher": "deepseek-v4.1-flash",
                "thinking_mode": "on" if nm_ans.get("reasoning_content") else "off",
                "verified_upstream": False,
                "tools": [],
                "messages": [{"role": "user", "content": u_txt}, nm_ans],
            }
            cands.append(("ds41_comp", rec, max_comp_chars, 32000))

    if len(cands) > max_rows:
        rng.shuffle(cands)
        stats["ds41_comp_subsampled"] += len(cands) - max_rows
        cands = cands[:max_rows]
    print(f"  [DeepSeek-V4.1 Competitive] Pre-filtered candidates: {len(cands):,}", flush=True)
    return cands


def load_gpt56_luna(
    token: Optional[str],
    max_rows: int,
    max_single_chars: int,
    max_multi_chars: int,
    rng: random.Random,
    stats: Counter,
) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[7/10 GPT-5.6 Luna] Filtering 102,881 rows strictly to Python coding & security repair...", flush=True)
    p = hf_hub_download(GPT56_LUNA_REPO, "gpt_5_6_luna.jsonl", repo_type="dataset", token=token)
    cands: List[Tuple[str, Dict[str, Any], int, int]] = []

    with open(p, encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            stats["luna_raw_rows"] += 1
            # Fast string pre-screen before json.loads
            if "math problem" in line or "customer-service" in line:
                stats["luna_dropped_non_coding_topic"] += 1
                continue
            r = json.loads(line)
            ts = str(r.get("topic_summary") or "").strip()
            if LUNA_BAN_TOPIC_RE.search(ts) or not LUNA_KEEP_TOPIC_RE.search(ts):
                stats["luna_dropped_non_coding_topic"] += 1
                continue
            norm_msgs: List[Dict[str, Any]] = []
            bad = False
            for m in r.get("messages") or []:
                nm = normalize_message(m)
                if nm is None:
                    bad = True
                    break
                norm_msgs.append(nm)
            if bad or len(norm_msgs) < 2:
                stats["luna_dropped_malformed"] += 1
                continue
            norm_msgs = coalesce_consecutive_assistant(norm_msgs)
            asst_turns = sum(1 for m in norm_msgs if m["role"] == "assistant")
            is_sec = ts.lower().startswith("software security repair")
            char_lim = max_multi_chars if (asst_turns > 1 or is_sec) else max_single_chars
            has_rc = any(m.get("reasoning_content") for m in norm_msgs if m["role"] == "assistant")
            rec = {
                "_prefix": "luna",
                "id": f"luna_{idx:06d}",
                "source_dataset": GPT56_LUNA_REPO,
                "source_subset": "security_repair" if is_sec else "python_coding",
                "domain": "agent_debugging" if (asst_turns > 1 or is_sec) else "code",
                "language": "python" if ts.lower().startswith("python") else "multi",
                "teacher": "gpt-5.6-luna",
                "thinking_mode": "on" if has_rc else "off",
                "verified_upstream": False,
                "tools": [],
                "messages": norm_msgs,
            }
            cands.append(("luna", rec, char_lim, 24000))

    if len(cands) > max_rows * 2:
        # Keep diversity across security_repair and python_coding
        sec = [c for c in cands if c[1]["source_subset"] == "security_repair"]
        py = [c for c in cands if c[1]["source_subset"] != "security_repair"]
        rng.shuffle(sec)
        rng.shuffle(py)
        cands = sec[: max_rows // 2] + py[: int(max_rows * 1.5)]
    print(f"  [GPT-5.6 Luna] Pre-filtered coding/security candidates: {len(cands):,}", flush=True)
    return cands


def load_qwen4_onpolicy(
    token: Optional[str],
    n_shards: int,
    max_rows: int,
    max_single_chars: int,
    rng: random.Random,
    stats: Counter,
) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print(f"\n[8/10 Qwen4-35B-A3B On-Policy] Loading opencode anchor from {n_shards} shards...", flush=True)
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

            u_match = QWEN_USER_RE.findall(data["prompt"][i] or "")
            if not u_match:
                stats["qwen4_dropped_parse"] += 1
                continue
            user_txt = u_match[-1].strip()
            if len(user_txt) < 20:
                stats["qwen4_dropped_parse"] += 1
                continue

            raw_resp = data["response"][i] or ""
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
                "messages": [{"role": "user", "content": user_txt}, asst_msg],
            }
            cands.append(("qwen4", rec, max_single_chars, 16000))

    if len(cands) > max_rows:
        rng.shuffle(cands)
        cands = cands[:max_rows]
    print(f"  [Qwen4 On-Policy] Pre-filtered opencode candidates: {len(cands):,}", flush=True)
    return cands


def load_fable5_and_51(
    api: HfApi, token: Optional[str], max_multi_chars: int, max_f51_chars: int, stats: Counter
) -> List[Tuple[str, Dict[str, Any], int, int]]:
    print("\n[9/10 Fable-5.1 + Fable-5] Loading pure real-SWE debugging trajectories...", flush=True)
    cands: List[Tuple[str, Dict[str, Any], int, int]] = []

    # Fable-5.1 5k (strip 4,980 seed-authoring prompts)
    p51 = hf_hub_download(FABLE51_REPO, "5k/train.jsonl", repo_type="dataset", token=token)
    with open(p51, encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            stats["fable51_raw_rows"] += 1
            r = json.loads(line)
            norm_msgs: List[Dict[str, Any]] = []
            bad = False
            for m in r.get("messages") or []:
                nm = normalize_message(m)
                if nm is None:
                    bad = True
                    break
                norm_msgs.append(nm)
            if bad or len(norm_msgs) < 3:
                continue
            norm_msgs = coalesce_consecutive_assistant(norm_msgs)
            if SEED_AUTHORING_RE.search(first_user_prompt(norm_msgs)):
                stats["fable51_dropped_seed_authoring"] += 1
                continue
            used_tools = get_used_tool_names(norm_msgs)
            if used_tools and not all(is_dev_tool_name(tn) for tn in used_tools):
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
            cands.append(("fable51", rec, max_f51_chars, 32000))

    # Fable-5 shards
    files = sorted(
        s.rfilename
        for s in api.dataset_info(FABLE5_REPO).siblings
        if s.rfilename.startswith("data/train-") and s.rfilename.endswith(".parquet")
    )
    seen_sha: Set[str] = set()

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
                    continue
                seen_sha.add(sha)
                lang_val = str(col_data["lang"][i] or "").strip()
                if lang_val.lower() in NON_CODE_LANGS:
                    stats["fable_dropped_non_code_lang"] += 1
                    continue
                norm_msgs = []
                bad = False
                for m in col_data["messages"][i] or []:
                    nm = normalize_message(m)
                    if nm is None:
                        bad = True
                        break
                    norm_msgs.append(nm)
                if bad or len(norm_msgs) < 3:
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

    print(f"  [Fable-5.1 + Fable-5] Pre-filtered candidates: {len(cands):,}", flush=True)
    return cands


def load_r0b0tlab(
    api: HfApi,
    token: Optional[str],
    max_single_chars: int,
    max_multi_chars: int,
    max_code_rows: int,
    non_thinking_ratio: float,
    rng: random.Random,
    stats: Counter,
) -> List[Tuple[str, Dict[str, Any], int, int]]:
    r_files = [s.rfilename for s in api.dataset_info(R0B0T_REPO).siblings]
    can_trains = sorted(f for f in r_files if f.startswith("data/canonical/train-") and "-of-00006.parquet" in f)
    print(f"\n[10/10 r0b0tlab] Loading verified dev-tool rows + top {max_code_rows:,} single-turn code rows...", flush=True)

    def dl_shard(fn: str) -> pq.Table:
        p = hf_hub_download(R0B0T_REPO, fn, repo_type="dataset", token=token)
        return pq.read_table(p)

    seen_dedup_clusters: Set[str] = set()
    verified_cands: List[Tuple[str, Dict[str, Any], int, int]] = []
    code_cands: List[Tuple[float, Tuple[str, Dict[str, Any], int, int]]] = []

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
                item = ("r0b0t", rec, char_limit, think_limit)
                if dom == "code" and not rec["verified_upstream"]:
                    score = float(fs) if fs is not None else 7.0
                    code_cands.append((score + rng.random() * 0.5, item))
                else:
                    verified_cands.append(item)

    # Keep highest-scoring subset of unverified single-turn r0b0tlab `code` so newer frontier models dominate
    code_cands.sort(key=lambda x: x[0], reverse=True)
    if len(code_cands) > max_code_rows:
        stats["r0b0t_downsampled_old_code"] += len(code_cands) - max_code_rows
        code_cands = code_cands[:max_code_rows]

    cands = verified_cands + [x[1] for x in code_cands]
    print(
        f"  [r0b0tlab] Pre-filtered candidates: verified/tool={len(verified_cands):,} | top_code={len(code_cands):,}",
        flush=True,
    )
    return cands


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6.1 (v3) Parallel Frontier Coding Dataset Curation.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bim-prompt", type=Path, default=None)
    parser.add_argument("--max-single-chars", type=int, default=32000, help="~8K tokens max for single-turn code.")
    parser.add_argument("--max-comp-chars", type=int, default=48000, help="~12K tokens max for competitive coding.")
    parser.add_argument("--max-multi-chars", type=int, default=96000, help="~24K tokens max for multi-turn SWE agent traces.")
    parser.add_argument("--max-fable51-chars", type=int, default=128000, help="~32K tokens max for Fable-5.1 SWE.")
    parser.add_argument("--max-hy4-rows", type=int, default=3500)
    parser.add_argument("--max-nebius-rows", type=int, default=2500)
    parser.add_argument("--max-ds41-comp-rows", type=int, default=3000)
    parser.add_argument("--max-luna-rows", type=int, default=2500)
    parser.add_argument("--qwen4-shards", type=int, default=6)
    parser.add_argument("--qwen4-max-rows", type=int, default=3500)
    parser.add_argument("--r0b0t-max-code", type=int, default=5000)
    parser.add_argument("--non-thinking-ratio", type=float, default=0.25)
    parser.add_argument("--val-ratio", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    n_workers = os.cpu_count() or 4
    print(f"[Init] v3 Frontier Mix | Using {n_workers} parallel CPU workers", flush=True)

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
        # Strict priority order: newest test-verified frontier teachers first!
        loaders = [
            lambda: load_qwen4max_hy4(token, args.max_hy4_rows, args.max_multi_chars, rng, stats),
            lambda: load_nebius_swe_rebench(api, token, args.max_nebius_rows, args.max_multi_chars, stats),
            lambda: load_opus55(token, args.max_single_chars, stats),
            lambda: load_gpt56_sol(token, args.max_multi_chars, stats),
            lambda: load_deepseek41_agent(token, args.max_multi_chars, stats),
            lambda: load_deepseek41_competitive(token, args.max_ds41_comp_rows, args.max_comp_chars, rng, stats),
            lambda: load_gpt56_luna(token, args.max_luna_rows, args.max_single_chars, args.max_multi_chars, rng, stats),
            lambda: load_qwen4_onpolicy(token, args.qwen4_shards, args.qwen4_max_rows, args.max_single_chars, rng, stats),
            lambda: load_fable5_and_51(api, token, args.max_multi_chars, args.max_fable51_chars, stats),
            lambda: load_r0b0tlab(api, token, args.max_single_chars, args.max_multi_chars, args.r0b0t_max_code, args.non_thinking_ratio, rng, stats),
        ]
        for fn in loaders:
            batch = fn()
            kept = parallel_filter_and_dedup(pex, batch, seen_prompt_hashes, stats, n_workers)
            # Enforce exact post-dedup cap for GPT-5.6 Luna if oversampled
            if kept and kept[0].get("teacher") == "gpt-5.6-luna" and len(kept) > args.max_luna_rows:
                rng.shuffle(kept)
                stats["luna_post_dedup_capped"] += len(kept) - args.max_luna_rows
                kept = kept[: args.max_luna_rows]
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
        "version": "v3_frontier_verified_mix",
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
    print("\n=== V3 CURATION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
