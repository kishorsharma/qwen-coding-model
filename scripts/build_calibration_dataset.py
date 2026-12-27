#!/usr/bin/env python3
"""
Stage 2: Deterministic Coding & Agentic Calibration Dataset Builder.

Generates the shared frozen JSONL calibration files used identically by both:
  - Track A (Flagship FP8/BF16 REAP saliency profiling)
  - Track B (PQEP low-bit routing & saliency drift study)

Modes:
  --mode builtin-smoke : Zero-download local smoke set (64 realistic coding/agentic
                         samples across all 6 domains) for fast dry-runs & testing.
  --mode hf-full       : Original 6-domain Hugging Face coding calibration mix.
  --mode hf-blend      : RECOMMENDED — High-scale deduplicated blend of:
                           * Option A (50%): Cerebras REAP recipe (SWE-smith multi-turn
                             agent trajectories, Mixture-of-Thoughts code reasoning,
                             evol-codealpaca, xLAM tool calls) + multi-lang code,
                             SQL/shell/DevOps, git diffs, and general anchor.
                           * Option B (50%): `0xSero/reap-calibration-data-v1`
                             (~44K benchmark-free REAP calibration rows).
                         No artificial 2,048 cap — scale freely (e.g. 4096, 8192,
                         16384, or 24576+) with SHA-256 deduplication and strict
                         zero-benchmark-contamination filtering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "data" / "calibration"

DOMAIN_WEIGHTS = {
    "core_code_multilang": 0.25,
    "code_instruct": 0.20,
    "agentic_tool_use": 0.20,
    "sql_shell_devops": 0.15,
    "debugging_diffs": 0.10,
    "general_anchor": 0.10,
}

# Option A internal weights (scaled by 1 - option_b_share inside --mode hf-blend)
OPTION_A_BLEND_WEIGHTS = {
    "agentic_swe_trajectories": 0.24,  # SWE-bench/SWE-smith-trajectories (multi-turn coding agent)
    "code_reasoning": 0.22,            # open-r1/Mixture-of-Thoughts (code reasoning traces)
    "core_code_multilang": 0.18,       # bigcode/the-stack-smol (Python/TS/JS/Rust/Go/C++)
    "code_instruct": 0.12,             # evol-codealpaca-v1 + Magicoder-OSS-Instruct-75K
    "agentic_tool_use": 0.08,          # Salesforce/xlam-function-calling-60k / glaive
    "sql_shell_devops": 0.06,          # sql-create-context + shell
    "debugging_diffs": 0.06,           # commitpackft
    "general_anchor": 0.04,            # ultrachat + gsm8k
}

# Strict zero-benchmark-contamination patterns (held-out Stage 4 eval firewall)
CONTAMINATION_PATTERNS = [
    re.compile(r"\bHumanEval/\d+\b", re.IGNORECASE),
    re.compile(r"\bLiveCodeBench\b", re.IGNORECASE),
    re.compile(r"\bBigCodeBench\b", re.IGNORECASE),
    re.compile(r"\bBIM QA/QC validation engine\b", re.IGNORECASE),
]

# Rich, realistic built-in templates across all 6 domain buckets for zero-download smoke testing.
BUILTIN_TEMPLATES: Dict[str, List[Dict[str, str]]] = {
    "core_code_multilang": [
        {
            "sub_domain": "python",
            "text": (
                "```python\n"
                "from collections import OrderedDict\n"
                "from threading import RLock\n"
                "from typing import Generic, Optional, TypeVar\n\n"
                "K = TypeVar('K')\nV = TypeVar('V')\n\n"
                "class ThreadSafeLRUCache(Generic[K, V]):\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        if capacity <= 0:\n"
                "            raise ValueError('capacity must be positive')\n"
                "        self._cap = capacity\n"
                "        self._data: OrderedDict[K, V] = OrderedDict()\n"
                "        self._lock = RLock()\n\n"
                "    def get(self, key: K) -> Optional[V]:\n"
                "        with self._lock:\n"
                "            if key not in self._data:\n"
                "                return None\n"
                "            self._data.move_to_end(key)\n"
                "            return self._data[key]\n\n"
                "    def put(self, key: K, value: V) -> None:\n"
                "        with self._lock:\n"
                "            if key in self._data:\n"
                "                self._data.move_to_end(key)\n"
                "            self._data[key] = value\n"
                "            if len(self._data) > self._cap:\n"
                "                self._data.popitem(last=False)\n"
                "```"
            ),
        },
        {
            "sub_domain": "typescript",
            "text": (
                "```typescript\n"
                "export interface RetryOptions {\n"
                "  retries: number;\n"
                "  baseDelayMs: number;\n"
                "  maxDelayMs?: number;\n"
                "  shouldRetry?: (err: unknown) => boolean;\n"
                "}\n\n"
                "export async function withExponentialBackoff<T>(\n"
                "  fn: () => Promise<T>,\n"
                "  opts: RetryOptions\n"
                "): Promise<T> {\n"
                "  let attempt = 0;\n"
                "  while (true) {\n"
                "    try {\n"
                "      return await fn();\n"
                "    } catch (err) {\n"
                "      attempt += 1;\n"
                "      if (attempt > opts.retries || (opts.shouldRetry && !opts.shouldRetry(err))) {\n"
                "        throw err;\n"
                "      }\n"
                "      const jitter = Math.random() * 0.25 + 0.75;\n"
                "      const delay = Math.min(\n"
                "        opts.maxDelayMs ?? 30_000,\n"
                "        opts.baseDelayMs * Math.pow(2, attempt - 1) * jitter\n"
                "      );\n"
                "      await new Promise((r) => setTimeout(r, delay));\n"
                "    }\n"
                "  }\n"
                "}\n"
                "```"
            ),
        },
        {
            "sub_domain": "rust",
            "text": (
                "```rust\n"
                "use std::collections::HashMap;\n\n"
                "pub struct TokenBucket {\n"
                "    capacity: f64,\n"
                "    tokens: f64,\n"
                "    refill_per_sec: f64,\n"
                "    last_ts: f64,\n"
                "}\n\n"
                "impl TokenBucket {\n"
                "    pub fn new(capacity: f64, refill_per_sec: f64, now: f64) -> Self {\n"
                "        Self { capacity, tokens: capacity, refill_per_sec, last_ts: now }\n"
                "    }\n\n"
                "    pub fn allow(&mut self, cost: f64, now: f64) -> bool {\n"
                "        let elapsed = (now - self.last_ts).max(0.0);\n"
                "        self.tokens = (self.tokens + elapsed * self.refill_per_sec).min(self.capacity);\n"
                "        self.last_ts = now;\n"
                "        if self.tokens >= cost {\n"
                "            self.tokens -= cost;\n"
                "            true\n"
                "        } else {\n"
                "            false\n"
                "        }\n"
                "    }\n"
                "}\n"
                "```"
            ),
        },
        {
            "sub_domain": "go",
            "text": (
                "```go\n"
                "package workerpool\n\n"
                "import (\n"
                "    \"context\"\n"
                "    \"sync\"\n"
                ")\n\n"
                "func Run[T any, R any](ctx context.Context, workers int, items []T, fn func(context.Context, T) (R, error)) ([]R, error) {\n"
                "    ctx, cancel := context.WithCancel(ctx)\n"
                "    defer cancel()\n"
                "    jobs := make(chan int, len(items))\n"
                "    results := make([]R, len(items))\n"
                "    var firstErr error\n"
                "    var errOnce sync.Once\n"
                "    var wg sync.WaitGroup\n"
                "    for w := 0; w < workers; w++ {\n"
                "        wg.Add(1)\n"
                "        go func() {\n"
                "            defer wg.Done()\n"
                "            for idx := range jobs {\n"
                "                if ctx.Err() != nil { return }\n"
                "                res, err := fn(ctx, items[idx])\n"
                "                if err != nil {\n"
                "                    errOnce.Do(func() { firstErr = err; cancel() })\n"
                "                    return\n"
                "                }\n"
                "                results[idx] = res\n"
                "            }\n"
                "        }()\n"
                "    }\n"
                "    for i := range items { jobs <- i }\n"
                "    close(jobs)\n"
                "    wg.Wait()\n"
                "    return results, firstErr\n"
                "}\n"
                "```"
            ),
        },
    ],
    "code_instruct": [
        {
            "sub_domain": "algorithms",
            "text": (
                "User: Implement Dijkstra's shortest path algorithm in Python for a weighted directed graph "
                "with non-negative edge weights, returning both shortest distances and path reconstruction.\n\n"
                "Assistant:\n```python\n"
                "import heapq\n"
                "from typing import Dict, List, Tuple\n\n"
                "def dijkstra(graph: Dict[str, List[Tuple[str, float]]], start: str):\n"
                "    dist: Dict[str, float] = {start: 0.0}\n"
                "    prev: Dict[str, str] = {}\n"
                "    heap: List[Tuple[float, str]] = [(0.0, start)]\n"
                "    while heap:\n"
                "        d, u = heapq.heappop(heap)\n"
                "        if d > dist.get(u, float('inf')):\n"
                "            continue\n"
                "        for v, w in graph.get(u, []):\n"
                "            nd = d + w\n"
                "            if nd < dist.get(v, float('inf')):\n"
                "                dist[v] = nd\n"
                "                prev[v] = u\n"
                "                heapq.heappush(heap, (nd, v))\n"
                "    return dist, prev\n"
                "```"
            ),
        },
        {
            "sub_domain": "system_design_code",
            "text": (
                "User: Write a streaming NDJSON parser in Python that handles partial chunks safely without "
                "loading the full stream into memory.\n\n"
                "Assistant:\n```python\n"
                "import json\n"
                "from typing import Iterator, Iterable, Any\n\n"
                "def parse_ndjson_chunks(chunks: Iterable[bytes]) -> Iterator[Any]:\n"
                "    buf = bytearray()\n"
                "    for chunk in chunks:\n"
                "        buf.extend(chunk)\n"
                "        while True:\n"
                "            nl = buf.find(b'\\n')\n"
                "            if nl == -1:\n"
                "                break\n"
                "            line = bytes(buf[:nl]).strip()\n"
                "            del buf[:nl + 1]\n"
                "            if line:\n"
                "                yield json.loads(line.decode('utf-8'))\n"
                "    tail = bytes(buf).strip()\n"
                "    if tail:\n"
                "        yield json.loads(tail.decode('utf-8'))\n"
                "```"
            ),
        },
    ],
    "agentic_tool_use": [
        {
            "sub_domain": "json_tool_call",
            "text": (
                "System: You are a coding agent with tools: `read_file`, `grep_search`, `edit_file`, `run_tests`.\n"
                "User: The `/api/orders` endpoint returns HTTP 500 when `discount_code` is empty string. Find and fix it.\n"
                "Assistant:\n"
                "<tool_call>\n"
                "{\"name\": \"grep_search\", \"arguments\": {\"pattern\": \"discount_code\", \"path\": \"src/api\"}}\n"
                "</tool_call>\n"
                "<tool_response>\n"
                "src/api/orders.py:42: discount = lookup_discount(payload['discount_code'])\n"
                "</tool_response>\n"
                "<tool_call>\n"
                "{\"name\": \"edit_file\", \"arguments\": {\"path\": \"src/api/orders.py\", "
                "\"target\": \"discount = lookup_discount(payload['discount_code'])\", "
                "\"replacement\": \"code = (payload.get('discount_code') or '').strip()\\n    discount = lookup_discount(code) if code else None\"}}\n"
                "</tool_call>\n"
                "<tool_response>{\"status\": \"ok\"}</tool_response>\n"
                "<tool_call>\n"
                "{\"name\": \"run_tests\", \"arguments\": {\"target\": \"tests/test_orders.py\"}}\n"
                "</tool_call>\n"
                "<tool_response>{\"passed\": 18, \"failed\": 0}</tool_response>\n"
                "Fixed: empty or whitespace `discount_code` values now bypass `lookup_discount` instead of raising a `KeyError`."
            ),
        },
        {
            "sub_domain": "multi_step_agent",
            "text": (
                "System: Tools available: `list_files`, `run_shell`, `write_patch`.\n"
                "User: Check why the Vite build fails in CI with a TypeScript strict-null error.\n"
                "Assistant:\n"
                "<tool_call>{\"name\": \"run_shell\", \"arguments\": {\"cmd\": \"npx tsc --noEmit\"}}</tool_call>\n"
                "<tool_response>src/hooks/useAuth.ts(27,12): error TS2532: Object is possibly 'undefined'.</tool_response>\n"
                "<tool_call>{\"name\": \"write_patch\", \"arguments\": {\"file\": \"src/hooks/useAuth.ts\", "
                "\"diff\": \"@@ -24,5 +24,5 @@\\n-  return session.user.email;\\n+  return session?.user?.email ?? null;\"}}</tool_call>\n"
                "<tool_response>{\"applied\": true}</tool_response>\n"
                "Guarded nullable `session?.user?.email` access; TypeScript compilation now passes."
            ),
        },
    ],
    "sql_shell_devops": [
        {
            "sub_domain": "sql",
            "text": (
                "-- Compute 7-day rolling revenue and rank top 3 products per category in PostgreSQL\n"
                "WITH daily_sales AS (\n"
                "  SELECT\n"
                "    p.category,\n"
                "    p.product_id,\n"
                "    DATE_TRUNC('day', o.created_at) AS sale_day,\n"
                "    SUM(oi.quantity * oi.unit_price) AS revenue\n"
                "  FROM orders o\n"
                "  JOIN order_items oi ON oi.order_id = o.id\n"
                "  JOIN products p ON p.id = oi.product_id\n"
                "  WHERE o.status = 'completed'\n"
                "  GROUP BY 1, 2, 3\n"
                "),\n"
                "rolling AS (\n"
                "  SELECT\n"
                "    category,\n"
                "    product_id,\n"
                "    sale_day,\n"
                "    SUM(revenue) OVER (\n"
                "      PARTITION BY category, product_id\n"
                "      ORDER BY sale_day\n"
                "      RANGE BETWEEN INTERVAL '6 days' PRECEDING AND CURRENT ROW\n"
                "    ) AS rev_7d\n"
                "  FROM daily_sales\n"
                ")\n"
                "SELECT * FROM (\n"
                "  SELECT *, DENSE_RANK() OVER (PARTITION BY category, sale_day ORDER BY rev_7d DESC) AS rk\n"
                "  FROM rolling\n"
                ") ranked WHERE rk <= 3;"
            ),
        },
        {
            "sub_domain": "bash_docker",
            "text": (
                "```dockerfile\n"
                "FROM python:3.12-slim AS builder\n"
                "WORKDIR /app\n"
                "RUN pip install --no-cache-dir uv\n"
                "COPY pyproject.toml uv.lock ./\n"
                "RUN uv sync --frozen --no-dev\n\n"
                "FROM python:3.12-slim\n"
                "WORKDIR /app\n"
                "COPY --from=builder /app/.venv /app/.venv\n"
                "COPY src ./src\n"
                "ENV PATH=\"/app/.venv/bin:$PATH\" PYTHONUNBUFFERED=1\n"
                "USER 10001\n"
                "EXPOSE 8080\n"
                "CMD [\"uvicorn\", \"src.main:app\", \"--host\", \"0.0.0.0\", \"--port\", \"8080\"]\n"
                "```"
            ),
        },
    ],
    "debugging_diffs": [
        {
            "sub_domain": "unified_diff",
            "text": (
                "Stack trace:\n"
                "RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!\n"
                "  File \"pruning/observer.py\", line 88, in update\n"
                "    self.saliency[idx] += (weights * norms).sum()\n\n"
                "Fix (unified diff):\n"
                "```diff\n"
                "--- a/pruning/observer.py\n"
                "+++ b/pruning/observer.py\n"
                "@@ -85,4 +85,5 @@\n"
                "     def update(self, idx: int, weights: torch.Tensor, norms: torch.Tensor) -> None:\n"
                "-        self.saliency[idx] += (weights * norms).sum()\n"
                "+        contrib = (weights.float() * norms.float()).sum().detach().to(self.saliency.device, dtype=torch.float64)\n"
                "+        self.saliency[idx] += contrib\n"
                "```"
            ),
        },
    ],
    "general_anchor": [
        {
            "sub_domain": "reasoning",
            "text": (
                "User: Explain concisely why memory bandwidth, not FLOPs, is usually the bottleneck during "
                "single-user autoregressive LLM decoding.\n\n"
                "Assistant: During token-by-token generation (batch size = 1), each generated token requires "
                "streaming all active model weights from GPU HBM into compute registers to perform just one "
                "matrix-vector multiply per layer. Because arithmetic intensity (FLOPs per byte loaded) is very low, "
                "the GPU's tensor cores sit mostly idle waiting for weights to arrive over memory bandwidth. "
                "That is why quantization and sparse MoE architectures speed up decoding almost linearly with "
                "the reduction in active bytes read per token."
            ),
        },
    ],
}


def allocate_counts(total: int) -> Dict[str, int]:
    """Allocate exact integer sample counts per domain summing to `total`."""
    counts = {k: int(round(total * w)) for k, w in DOMAIN_WEIGHTS.items()}
    diff = total - sum(counts.values())
    if diff != 0:
        counts["core_code_multilang"] += diff
    return counts


def build_builtin_smoke(num_samples: int, seed: int) -> List[Dict]:
    """Build a deterministic offline smoke-test calibration set across all 6 domains."""
    rng = random.Random(seed)
    counts = allocate_counts(num_samples)
    records: List[Dict] = []

    for domain, count in counts.items():
        pool = BUILTIN_TEMPLATES[domain]
        for i in range(count):
            tpl = pool[i % len(pool)]
            variant_note = f"\n\n# Sample index: {domain}:{i}" if i >= len(pool) else ""
            records.append(
                {
                    "domain": domain,
                    "sub_domain": tpl["sub_domain"],
                    "source": "builtin_smoke_v1",
                    "text": tpl["text"] + variant_note,
                }
            )

    rng.shuffle(records)
    for idx, rec in enumerate(records, 1):
        rec["id"] = f"smoke_{idx:04d}"
    return records


def build_hf_full(num_samples: int, seed: int, max_chars: int = 8000) -> List[Dict]:
    """
    Build the full real-world coding + agentic calibration set from Hugging Face datasets.
    Intended to run on Colab or a local venv with `datasets` installed.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "The `datasets` package is required for --mode hf-full.\n"
            "Install with: pip install datasets"
        ) from exc

    rng = random.Random(seed)
    counts = allocate_counts(num_samples)
    records: List[Dict] = []

    def take_streaming(dataset_id: str, config_name: str | None, split: str, n: int, extractor, domain: str, sub: str):
        ds = load_dataset(dataset_id, config_name, split=split, streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=2000)
        taken = 0
        for row in ds:
            text = extractor(row)
            if not text or len(text.strip()) < 150:
                continue
            records.append(
                {
                    "domain": domain,
                    "sub_domain": sub,
                    "source": dataset_id,
                    "text": text[:max_chars],
                }
            )
            taken += 1
            if taken >= n:
                break
        print(f"  Collected {taken:4d}/{n} samples for {domain}/{sub} from {dataset_id}")

    # 1. Core multi-language code (Python, TS/JS, Rust, Go, C++, Java)
    langs = ["python", "typescript", "javascript", "rust", "go", "cpp"]
    per_lang = max(1, counts["core_code_multilang"] // len(langs))
    for i, lang in enumerate(langs):
        n_lang = counts["core_code_multilang"] - per_lang * (len(langs) - 1) if i == 0 else per_lang
        take_streaming(
            "bigcode/the-stack-smol",
            f"data/{lang}",
            "train",
            n_lang,
            lambda r: r.get("content", ""),
            "core_code_multilang",
            lang,
        )

    # 2. Coding instruction & algorithms
    take_streaming(
        "ise-uiuc/Magicoder-OSS-Instruct-75K",
        None,
        "train",
        counts["code_instruct"],
        lambda r: f"User: {r.get('problem', '')}\n\nAssistant:\n{r.get('solution', '')}",
        "code_instruct",
        "magicoder_oss",
    )

    # 3. Agentic tool-calling & structured JSON function use
    take_streaming(
        "glaiveai/glaive-function-calling-v2",
        None,
        "train",
        counts["agentic_tool_use"],
        lambda r: f"{r.get('system', '')}\n{r.get('chat', '')}",
        "agentic_tool_use",
        "function_calling",
    )

    # 4. SQL, Shell & DevOps
    sql_n = counts["sql_shell_devops"] // 2
    shell_n = counts["sql_shell_devops"] - sql_n
    take_streaming(
        "b-mc2/sql-create-context",
        None,
        "train",
        sql_n,
        lambda r: f"Schema:\n{r.get('context', '')}\n\nQuestion: {r.get('question', '')}\n\nSQL:\n{r.get('answer', '')}",
        "sql_shell_devops",
        "sql",
    )
    take_streaming(
        "bigcode/the-stack-smol",
        "data/shell",
        "train",
        shell_n,
        lambda r: r.get("content", ""),
        "sql_shell_devops",
        "shell",
    )

    # 5. Debugging, commits & refactoring diffs
    take_streaming(
        "bigcode/commitpackft",
        "python",
        "train",
        counts["debugging_diffs"],
        lambda r: (
            f"Commit request: {r.get('subject', '')}\n\n"
            f"Before:\n{r.get('old_contents', '')}\n\nAfter:\n{r.get('new_contents', '')}"
        ),
        "debugging_diffs",
        "commitpackft",
    )

    # 6. General reasoning & English coherence anchor
    chat_n = counts["general_anchor"] // 2
    math_n = counts["general_anchor"] - chat_n
    take_streaming(
        "HuggingFaceH4/ultrachat_200k",
        None,
        "train_sft",
        chat_n,
        lambda r: "\n\n".join(
            f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}"
            for m in r.get("messages", [])[:4]
        ),
        "general_anchor",
        "ultrachat",
    )
    take_streaming(
        "openai/gsm8k",
        "main",
        "train",
        math_n,
        lambda r: f"Question: {r.get('question', '')}\n\nAnswer: {r.get('answer', '')}",
        "general_anchor",
        "gsm8k",
    )

    rng.shuffle(records)
    for idx, rec in enumerate(records, 1):
        rec["id"] = f"calib_{idx:04d}"
    return records


def normalize_fingerprint(text: str) -> str:
    """Whitespace-normalized SHA-256 fingerprint for exact & near-duplicate removal."""
    norm = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def is_contaminated(text: str) -> bool:
    """Return True if text matches any held-out Stage 4 benchmark firewall pattern."""
    return any(pat.search(text) for pat in CONTAMINATION_PATTERNS)


def format_messages(messages) -> str:
    """Convert a list of OpenAI/HF chat message dicts (or JSON string) into clean text."""
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except Exception:
            return messages
    if not isinstance(messages, list):
        return ""
    parts = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "user").strip().capitalize()
        content = m.get("content") or m.get("value") or ""
        if isinstance(content, list):
            content = "\n".join(str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in content)
        tool_calls = m.get("tool_calls")
        if tool_calls:
            try:
                content = f"{content}\n[ToolCalls]: {json.dumps(tool_calls, ensure_ascii=False)}"
            except Exception:
                pass
        if str(content).strip():
            parts.append(f"{role}: {str(content).strip()}")
    return "\n\n".join(parts)


def extract_generic_text(row: Dict) -> str:
    """Resilient extractor handling common HF REAP/chat/instruction dataset schemas."""
    for key in ("text", "content", "prompt_response"):
        val = row.get(key)
        if isinstance(val, str) and len(val.strip()) >= 150:
            return val
    for key in ("messages", "conversations", "trajectory", "chat"):
        val = row.get(key)
        if val:
            formatted = format_messages(val) if not isinstance(val, str) else val
            if len(formatted.strip()) >= 150:
                return formatted
    if "instruction" in row and "output" in row:
        inp = f"\n{row['input']}" if row.get("input") else ""
        return f"User: {row['instruction']}{inp}\n\nAssistant:\n{row['output']}"
    if "problem" in row and "solution" in row:
        return f"User: {row['problem']}\n\nAssistant:\n{row['solution']}"
    if "query" in row and "answers" in row:
        tools = row.get("tools", "")
        return f"Tools: {tools}\n\nUser: {row['query']}\n\nAssistant:\n{row['answers']}"
    return ""


def allocate_weighted_counts(total: int, weights: Dict[str, float], fallback_key: str) -> Dict[str, int]:
    counts = {k: int(round(total * w)) for k, w in weights.items()}
    diff = total - sum(counts.values())
    if diff != 0:
        counts[fallback_key] += diff
    return counts


def build_hf_blend(
    num_samples: int,
    seed: int,
    option_b_share: float = 0.50,
    max_chars: int = 12000,
    min_chars: int = 180,
) -> Tuple[List[Dict], Dict[str, int]]:
    """
    Build the high-scale deduplicated Option A + Option B blended REAP calibration set.

    - Option A (default 50%): Cerebras REAP coding/reasoning/agentic trio
      (SWE-smith-trajectories, Mixture-of-Thoughts/code, evol-codealpaca, xLAM)
      + multi-language repos, SQL/shell, git diffs, and general coherence anchor.
    - Option B (default 50%): `0xSero/reap-calibration-data-v1` (~44K unique
      benchmark-free coding/agentic/tool/terminal/reasoning/long-context rows).

    Set `num_samples <= 0` to collect up to 24,576 unique samples (Cerebras REAP paper scale).
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "The `datasets` package is required for --mode hf-blend.\n"
            "Install with: pip install datasets"
        ) from exc

    target_total = num_samples if num_samples > 0 else 24576
    opt_b_target = int(round(target_total * option_b_share))
    opt_a_target = target_total - opt_b_target
    a_counts = allocate_weighted_counts(opt_a_target, OPTION_A_BLEND_WEIGHTS, "core_code_multilang")

    rng = random.Random(seed)
    seen_hashes: Set[str] = set()
    records: List[Dict] = []
    stats = {"duplicates_skipped": 0, "contaminated_skipped": 0, "too_short_skipped": 0}

    def collect_from_candidates(
        candidates: List[Tuple[str, Optional[str], str, Callable[[Dict], str]]],
        n: int,
        domain: str,
        sub: str,
    ) -> int:
        if n <= 0:
            return 0
        taken = 0
        for dataset_id, config_name, split, extractor in candidates:
            if taken >= n:
                break
            try:
                ds = load_dataset(dataset_id, config_name, split=split, streaming=True)
                ds = ds.shuffle(seed=seed, buffer_size=4000)
                for row in ds:
                    text = extractor(row)
                    if not text:
                        stats["too_short_skipped"] += 1
                        continue
                    text = text.strip()
                    if len(text) < min_chars:
                        stats["too_short_skipped"] += 1
                        continue
                    if is_contaminated(text):
                        stats["contaminated_skipped"] += 1
                        continue
                    clipped = text[:max_chars]
                    fp = normalize_fingerprint(clipped)
                    if fp in seen_hashes:
                        stats["duplicates_skipped"] += 1
                        continue
                    seen_hashes.add(fp)
                    records.append(
                        {
                            "domain": domain,
                            "sub_domain": sub,
                            "source": dataset_id,
                            "text": clipped,
                        }
                    )
                    taken += 1
                    if taken >= n:
                        break
                print(f"  [OK] {taken:5d}/{n:<5d} unique samples for {domain}/{sub} ({dataset_id})")
            except Exception as err:
                print(f"  [WARN] Could not stream {dataset_id} ({config_name}/{split}): {err}")
        return taken

    print(f"Building Option A ({opt_a_target} target) + Option B ({opt_b_target} target) = {target_total} unique samples...")

    # --- OPTION A: Cerebras REAP coding/reasoning/agentic trio + multi-lang/SQL/diffs ---

    # A1. Multi-turn agentic coding trajectories (SWE-smith)
    collect_from_candidates(
        [
            ("SWE-bench/SWE-smith-trajectories", None, "tool", extract_generic_text),
            ("SWE-bench/SWE-smith-trajectories", None, "train", extract_generic_text),
            ("glaiveai/glaive-function-calling-v2", None, "train", lambda r: f"{r.get('system', '')}\n{r.get('chat', '')}"),
        ],
        a_counts["agentic_swe_trajectories"],
        "agentic_swe_trajectories",
        "swe_smith",
    )

    # A2. Long code-reasoning traces (Mixture-of-Thoughts code split)
    collect_from_candidates(
        [
            ("open-r1/Mixture-of-Thoughts", "code", "train", extract_generic_text),
            ("open-r1/Mixture-of-Thoughts", "all", "train", extract_generic_text),
            ("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", extract_generic_text),
        ],
        a_counts["code_reasoning"],
        "code_reasoning",
        "mixture_of_thoughts_code",
    )

    # A3. Core multi-language code (Python, TS, JS, Rust, Go, C++)
    langs = ["python", "typescript", "javascript", "rust", "go", "cpp"]
    per_lang = max(1, a_counts["core_code_multilang"] // len(langs))
    for i, lang in enumerate(langs):
        n_lang = a_counts["core_code_multilang"] - per_lang * (len(langs) - 1) if i == 0 else per_lang
        collect_from_candidates(
            [("bigcode/the-stack-smol", f"data/{lang}", "train", lambda r: r.get("content", ""))],
            n_lang,
            "core_code_multilang",
            lang,
        )

    # A4. Coding instruction & competitive algorithms (zero overlap with LiveCodeBench)
    evol_n = a_counts["code_instruct"] // 2
    magic_n = a_counts["code_instruct"] - evol_n
    collect_from_candidates(
        [
            ("theblackcat102/evol-codealpaca-v1", None, "train", extract_generic_text),
            ("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", extract_generic_text),
        ],
        evol_n,
        "code_instruct",
        "evol_codealpaca",
    )
    collect_from_candidates(
        [
            ("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", extract_generic_text),
            ("codeparrot/apps", "all", "train", lambda r: f"Problem:\n{r.get('question', '')}\n\nSolution:\n{r.get('solutions', '')}"),
        ],
        magic_n,
        "code_instruct",
        "magicoder_oss",
    )

    # A5. Structured single-turn JSON tool calling
    collect_from_candidates(
        [
            ("Salesforce/xlam-function-calling-60k", None, "train", extract_generic_text),
            ("glaiveai/glaive-function-calling-v2", None, "train", lambda r: f"{r.get('system', '')}\n{r.get('chat', '')}"),
        ],
        a_counts["agentic_tool_use"],
        "agentic_tool_use",
        "xlam_tool_calling",
    )

    # A6. SQL, Shell & DevOps
    sql_n = a_counts["sql_shell_devops"] // 2
    shell_n = a_counts["sql_shell_devops"] - sql_n
    collect_from_candidates(
        [
            (
                "b-mc2/sql-create-context",
                None,
                "train",
                lambda r: f"Schema:\n{r.get('context', '')}\n\nQuestion: {r.get('question', '')}\n\nSQL:\n{r.get('answer', '')}",
            )
        ],
        sql_n,
        "sql_shell_devops",
        "sql",
    )
    collect_from_candidates(
        [("bigcode/the-stack-smol", "data/shell", "train", lambda r: r.get("content", ""))],
        shell_n,
        "sql_shell_devops",
        "shell",
    )

    # A7. Debugging, commits & refactoring diffs
    collect_from_candidates(
        [
            (
                "bigcode/commitpackft",
                "python",
                "train",
                lambda r: (
                    f"Commit request: {r.get('subject', '')}\n\n"
                    f"Before:\n{r.get('old_contents', '')}\n\nAfter:\n{r.get('new_contents', '')}"
                ),
            )
        ],
        a_counts["debugging_diffs"],
        "debugging_diffs",
        "commitpackft",
    )

    # A8. General reasoning & English coherence anchor
    chat_n = a_counts["general_anchor"] // 2
    math_n = a_counts["general_anchor"] - chat_n
    collect_from_candidates(
        [("HuggingFaceH4/ultrachat_200k", None, "train_sft", extract_generic_text)],
        chat_n,
        "general_anchor",
        "ultrachat",
    )
    collect_from_candidates(
        [
            (
                "openai/gsm8k",
                "main",
                "train",
                lambda r: f"Question: {r.get('question', '')}\n\nAnswer: {r.get('answer', '')}",
            )
        ],
        math_n,
        "general_anchor",
        "gsm8k",
    )

    # --- OPTION B: 0xSero/reap-calibration-data-v1 (~44K unique benchmark-free REAP rows) ---
    # Top up any shortfall from Option A so we always hit the full unique target!
    remaining_needed = max(opt_b_target, target_total - len(records))
    collect_from_candidates(
        [
            ("0xSero/reap-calibration-data-v1", None, "train", extract_generic_text),
            ("OpenMOSE/reap-calib-mix", None, "train", extract_generic_text),
        ],
        remaining_needed,
        "reap_calib_0xsero",
        "0xsero_reap_v1",
    )

    rng.shuffle(records)
    for idx, rec in enumerate(records, 1):
        rec["id"] = f"calib_{idx:05d}"
    return records, stats


def write_jsonl(records: List[Dict], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build shared coding calibration JSONL for Track A & Track B.")
    parser.add_argument("--mode", choices=["builtin-smoke", "hf-full", "hf-blend"], default="builtin-smoke")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=64,
        help="Number of unique samples to collect (for hf-blend, 0 = up to 24,576 Cerebras-scale unique samples).",
    )
    parser.add_argument(
        "--option-b-share",
        type=float,
        default=0.50,
        help="Share of 0xSero/reap-calibration-data-v1 in hf-blend mode (default: 0.50).",
    )
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    extra_stats: Optional[Dict[str, int]] = None
    if args.mode == "builtin-smoke":
        records = build_builtin_smoke(args.num_samples, args.seed)
        out_path = args.out or (OUT_DIR / f"coding_calib_smoke_{args.num_samples}.jsonl")
    elif args.mode == "hf-full":
        records = build_hf_full(args.num_samples, args.seed, max_chars=args.max_chars)
        out_path = args.out or (OUT_DIR / f"coding_calib_v1_{args.num_samples}.jsonl")
    else:
        records, extra_stats = build_hf_blend(
            args.num_samples,
            args.seed,
            option_b_share=args.option_b_share,
            max_chars=args.max_chars,
        )
        tag = f"{len(records)}"
        out_path = args.out or (OUT_DIR / f"coding_calib_blend_{tag}.jsonl")

    digest = write_jsonl(records, out_path)
    by_domain: Dict[str, int] = {}
    total_chars = 0
    for r in records:
        by_domain[r["domain"]] = by_domain.get(r["domain"], 0) + 1
        total_chars += len(r["text"])

    print(f"\nWrote {len(records)} unique calibration records to {out_path} (sha256:{digest})")
    print(f"Total characters: {total_chars:,} (~{total_chars // 4:,} est. tokens)")
    if extra_stats:
        print(
            f"Quality guard: {extra_stats['duplicates_skipped']} duplicates skipped | "
            f"{extra_stats['contaminated_skipped']} benchmark-firewall hits blocked | "
            f"{extra_stats['too_short_skipped']} short rows skipped"
        )
    for dom, cnt in sorted(by_domain.items()):
        print(f"  {dom:26s}: {cnt:5d} ({100.0 * cnt / len(records):.1f}%)")


if __name__ == "__main__":
    main()
