# Qwen4-35B-A3B Coding Specialist — Open MoE Pruning Lab

An educational, fully documented open-source research project exploring **how much of `Qwen4-35B-A3B` we can prune for coding-only workloads** so local users can run **higher-precision coding models (`Q5`/`Q6`/`Q8`) on tighter VRAM budgets (16 GB – 24 GB)**.

## Why This Project Exists

Modern sparse Mixture-of-Experts (MoE) models like `Qwen4-35B-A3B` only activate ~3B parameters per token, yet store ~56.8B parameters across 256 routed experts, vision encoders, multi-token prediction (MTP) heads, and per-layer / n-gram embedding tables.

Most local users running coding agents don't use vision, multilingual trivia, or non-coding domains — yet those idle weights consume VRAM and force users down to aggressive `Q2`/`Q3` quantization, which hurts syntax accuracy, debugging, and JSON tool-calling.

**Core Question:**
> If we strip non-coding components and prune low-saliency experts using **REAP** (*Router-weighted Expert Activation Pruning*), can a smaller coding-specialized Qwen4 at **higher precision (`Q6_K`/`Q8_0`)** outperform the unpruned model at **lower precision (`Q2`/`Q3`/`Q4`)** inside the **same VRAM budget**?

## Dual-Track Research Design

Both tracks share the **exact same deterministic coding calibration dataset**, surgical slicing pipeline, and evaluation harness:

- **Track A — Flagship Coding-Only Qwen4 (Ground Truth):** Direct high-precision REAP saliency calibration on `Qwen/Qwen4-35B-A3B-FP8` (80 GB Colab A100/H100), sliced cleanly from original `BF16` safetensors, and exported to `Q4_K_M`, `Q5_K_M`, `Q6_K`, and `Q8_0` GGUFs.
- **Track B — PQEP Reality-Check Study (Progressive Quantization-Guided Expert Pruning):** Empirically tests whether users *without* an 80 GB GPU can prune MoEs on budget hardware (16–32 GB VRAM) using low-bit quants (`IQ1`/`IQ2` → `Q4` → `Q6`/`Q8`):
  1. **Reality Check #1 (Depth Drift):** Layer-by-layer Spearman rank correlation & Top-128 expert overlap comparing `IQ1`/`IQ2` and `INT4/NF4` against ground-truth `FP8` saliency across Layers 0 → 39.
  2. **Reality Check #2 (Dead Experts vs. Saliency & Progressive Pruning):** Does conservative 25% pruning at `IQ1`/`IQ2` followed by 50% pruning at `Q4` match direct one-shot `FP8` REAP50?

## Published Models & Dataset (Hugging Face Hub)

All models are sliced directly from original unquantized **BF16** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (vision & MTP stripped, **zero fine-tuning, zero imatrix**). Always pass `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on` in `llama.cpp` so the 20.48B PLE n-gram table stays off GPU VRAM.

| Artifact | Method / Experts | Measured GPU VRAM | Headline Result (`NVIDIA L4`) |
| :--- | :--- | :---: | :--- |
| **[`Qwen4-35B-A3B-Coding-PQEP50-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-GGUF)** | **Track B 2-Step Progressive** (`128` exp, -50%) | **13.09 GiB** (`Q5_K_M`) | **`90.2%` HE / `72.0%` MBPP+** — beats 1-shot FP8 `REAP50` on all 4 metrics & beats `UD-IQ2_XS` by **`+4.3%`** on `MBPP+` (`-29.5%` tokens)! |
| **[`Qwen4-35B-A3B-Coding-REAP25-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP25-GGUF)** | Track A 1-Shot FP8 (`192` exp, -25%) | **18.43 GiB** (`Q5_K_M`) | **`92.1%` HE / `73.5%` MBPP+ (#1 overall!)** / **`21/23` BIM (7.2m)** — beats `UD-Q3_K_XL` at 24 GB & faster (`51.7` tok/s)! |
| **[`Qwen4-35B-A3B-Coding-REAP40-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP40-GGUF)** | Track A 1-Shot FP8 (`154` exp, -40%) | **17.42 GiB** (`Q6_K`) | **`91.5%` HE / `73.0%` MBPP+** — smallest 24 GB contender with **`-31%`** fewer MBPP tokens (`249.9` avg)! |
| **[`Qwen4-35B-A3B-Coding-REAP50-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP50-GGUF)** | Track A 1-Shot FP8 (`128` exp, -50%) | **13.09 GiB** (`Q5_K_M`) / **21.99 GiB @ 1M ctx!** | **`70.6%` MBPP+ / `20/23` BIM** — fits **full 1M context on a single 24 GB GPU** (`+27%` faster than `UD-IQ2_XS`)! |
| **[`Qwen4-35B-A3B-Coding-REAP-Saliency`](https://huggingface.co/datasets/brijksharma/Qwen4-35B-A3B-Coding-REAP-Saliency)** | Raw `40×256` Saliency & PQEP Dataset | — | Full FP8 (`24,576` samples), `sim4bit`/`sim2bit`/`sim1.5bit`/`pqep50` JSONs, reports, CSVs & 4 figures |

Full 7-contender Iso-VRAM & 23-check BIM tables: [`results/iso_vram_showdown.md`](results/iso_vram_showdown.md) | Complete lab journal: [`docs/journal.md`](docs/journal.md).

## Learning & Execution Roadmap

| Stage | Focus | Compute Needed | Status |
| :--- | :--- | :--- | :---: |
| **Stage 1** | **Anatomy of `Qwen4-35B-A3B`** — exact tensor & GB breakdown | 0 credits (Local CPU) | ✅ Complete |
| **Stage 2** | **Calibration Mix & Dry-Run Toolkit** — dataset + REAP/PQEP code | 0 credits (Local CPU) | ✅ Complete |
| **Stage 3** | **Track A + Track B Profiling** — FP8 ground truth vs. `sim4bit`/`sim2bit`/`sim1.5bit` | Colab A100 | ✅ Complete |
| **Stage 4** | **Pruning Frontier (`25/40/50%`), Track B `PQEP50` & 7-Contender Evals** | Colab CPU + L4 | ✅ Complete |
| **Stage 5** | **Public Release** — 4 dedicated HF model repos + `40×256` saliency dataset + journal | 0 credits | ✅ Complete *(LoRA healing optional)* |

## Project Structure

```text
qwen-coding-model/
├── README.md                              # Project overview and roadmap
├── TODO.md                                # Sequential task checklist & live progress
├── docs/
│   ├── journal.md                         # Chronological lab notebook & decisions
│   ├── stage1_architecture_breakdown.md   # Exact weight & VRAM analysis
│   └── stage2_calibration_design.md       # Shared 6-domain calibration recipe
├── scripts/
│   ├── inspect_architecture.py            # Zero-GPU architecture & VRAM analyzer
│   ├── build_calibration_dataset.py       # Shared calibration JSONL builder
│   ├── profile_reap.py                    # Dual-Track REAP & low-bit profiler
│   ├── prune_qwen4.py                     # Shard-by-shard CPU BF16 surgical slicer
│   ├── analyze_pqep.py                    # Track B PQEP depth-drift analyzer
│   └── dry_run_verify.py                  # Zero-credit local verification suite
├── data/
│   ├── metadata/                          # Official Hugging Face JSON metadata (no weights)
│   └── calibration/                       # Frozen coding calibration JSONL files
└── notebooks/                             # Reproducible Kaggle / Colab notebooks
```

## Key References
- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) & [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
- **GGUF Reference:** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- **Pruning Method:** [CerebrasResearch/reap](https://github.com/CerebrasResearch/reap) (*REAP the Experts: Why Pruning Prevails for One-Shot MoE Compression*)
- **Real-World Agentic Benchmark:** [aldovinojr-star/local-llm-bim-coding-benchmark](https://github.com/aldovinojr-star/local-llm-bim-coding-benchmark) (paired with EvalPlus `HumanEval+`/`MBPP+`, `LiveCodeBench`, `BigCodeBench`, and `BFCL`)
