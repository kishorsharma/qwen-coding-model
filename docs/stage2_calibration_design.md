# Stage 2 — Shared Coding & Agentic Calibration Dataset Design

> **Why this file matters:** In one-shot MoE pruning (REAP), the calibration dataset is the scalpel. Whatever capabilities are missing from the calibration mix risk getting pruned away. Both **Track A (Flagship FP8/BF16 REAP)** and **Track B (PQEP Low-Bit Study)** run on the **exact same frozen JSONL file** so every comparison is 100% apples-to-apples.

## 1. Target Calibration Scale (Upgraded Blended Option A + Option B Mix)
- **Full Blended Calibration Set (`--mode hf-blend`):** Uncapped unique sample scaling — recommended **`8,192` samples** (~8M–12M tokens) or up to **`24,576` unique samples** (`--num-samples 0`, full Cerebras REAP paper scale), with **SHA-256 whitespace-normalized deduplication** and a **strict held-out benchmark firewall** (zero overlap with `HumanEval+`, `MBPP+`, `LiveCodeBench`, `BigCodeBench`, `BFCL`, or `local-llm-bim-coding-benchmark`).
- **Live Convergence Tracking:** `scripts/profile_reap.py` checkpoints atomically every `512` samples (`--checkpoint-every 512 --resume`) and logs live Top-50% / Top-75% overlap and Spearman ρ so we can verify empirical convergence directly in Stage 3.
- **Smoke-Test Subset (`coding_calib_smoke_64.jsonl`):** `64` stratified sequences for 2-minute sanity checks and throughput estimation.
- **Deterministic Seed:** `seed = 42` across all sampling and shuffling.

## 2. Blended Domain Mixture Recipe (`--mode hf-blend`)

| Track / Domain Bucket | Share | Purpose / Why We Include It | Primary Hugging Face Sources |
| :--- | ---: | :--- | :--- |
| **Option B:** `reap_calib_0xsero` | **50%** | Battle-tested ~44K benchmark-free REAP calibration mix (coding, agentic, tool calls, CUDA, terminal, reasoning, long-context) | `0xSero/reap-calibration-data-v1` (fallback `OpenMOSE/reap-calib-mix`) |
| **Option A1:** `agentic_swe_trajectories` | **12%** | Multi-turn repo exploration, bash execution, debugging & patch loops (Cerebras REAP recipe) | `SWE-bench/SWE-smith-trajectories` (`tool` split) |
| **Option A2:** `code_reasoning` | **11%** | Step-by-step `<think>` algorithmic & code reasoning traces (Cerebras REAP recipe) | `open-r1/Mixture-of-Thoughts` (`code` split) |
| **Option A3:** `core_code_multilang` | **9%** | Core syntax & stdlib across Python, TS/JS, Rust, Go, C++ | `bigcode/the-stack-smol` |
| **Option A4:** `code_instruct` | **6%** | Diverse coding instructions & pre-cutoff competitive algorithms | `theblackcat102/evol-codealpaca-v1` + `ise-uiuc/Magicoder-OSS-Instruct-75K` |
| **Option A5:** `agentic_tool_use` | **4%** | Strict JSON function-calling schemas (Cerebras REAP recipe) | `Salesforce/xlam-function-calling-60k` (fallback `glaive-function-calling-v2`) |
| **Option A6:** `sql_shell_devops` | **3%** | SQL queries, Bash pipelines, shell & infra scripting | `b-mc2/sql-create-context` + `the-stack-smol` (`shell`) |
| **Option A7:** `debugging_diffs` | **3%** | Real git commit bug fixes & refactoring diffs | `bigcode/commitpackft` |
| **Option A8:** `general_anchor` | **2%** | English prose & reasoning anchor so chat formatting never collapses | `HuggingFaceH4/ultrachat_200k` + `openai/gsm8k` |

## 3. Schema of Each JSONL Record

Every line in `coding_calib_v1.jsonl` follows this strict schema:

```json
{
  "id": "calib_0001",
  "domain": "agentic_tool_use",
  "sub_domain": "json_tool_call",
  "source": "Salesforce/xlam-function-calling-60k",
  "text": "..."
}
```

Keeping `domain` and `sub_domain` attached to every calibration example unlocks **per-domain expert heatmaps** in Stage 3 — letting us visually verify whether Python, SQL, JSON tool-calling, and general English activate distinct or overlapping experts across Layers 0 → 39.

## 4. Generating the Dataset

Run on Colab (or locally once `datasets` is installed) to materialize the frozen JSONL files:

```bash
# Quick offline smoke dataset (zero downloads — uses curated built-in coding/agentic templates)
python3 scripts/build_calibration_dataset.py --mode builtin-smoke --num-samples 64

# RECOMMENDED: Blended Option A + Option B deduplicated mix (scale freely: 8192, 16384, or 0 for 24,576)
python3 scripts/build_calibration_dataset.py --mode hf-blend --num-samples 8192 --option-b-share 0.50 --seed 42
```
