# Qwen4-35B-A3B Coding Specialist — Open MoE Pruning Lab

An educational, fully documented open-source research project exploring **how much of `Qwen4-35B-A3B` can be pruned for coding-only workloads** so local users can run **higher-precision coding models (`Q5`/`Q6`/`Q8`) on tighter VRAM budgets (16 GB – 24 GB)**.

## Why This Project Exists

Modern sparse Mixture-of-Experts (MoE) models like `Qwen4-35B-A3B` only activate ~3B parameters per token, yet store ~56.8B parameters across 256 routed experts, vision encoders, multi-token prediction (MTP) heads, and per-layer / n-gram embedding tables.

Most local users running coding agents don't use vision, multilingual trivia, or non-coding domains — yet those idle weights consume VRAM and force users down to aggressive `Q2`/`Q3` quantization, which hurts syntax accuracy, debugging, and JSON tool-calling.

**Core Question:**
> If I strip non-coding components and prune low-saliency experts using **REAP** (*Router-weighted Expert Activation Pruning*), can a smaller coding-specialized Qwen4 at **higher precision (`Q6_K`/`Q8_0`)** outperform the unpruned model at **lower precision (`Q2`/`Q3`/`Q4`)** inside the **same VRAM budget**?

## Dual-Track Research Design

Both tracks share the **exact same deterministic coding calibration dataset**, surgical slicing pipeline, and evaluation harness:

- **Track A — Flagship Coding-Only Qwen4 (Ground Truth):** Direct high-precision REAP saliency calibration on `Qwen/Qwen4-35B-A3B-FP8` (80 GB Colab A100/H100), sliced cleanly from original `BF16` safetensors, and exported to `Q4_K_M`, `Q5_K_M`, `Q6_K`, and `Q8_0` GGUFs.
- **Track B — PQEP Reality-Check Study (Progressive Quantization-Guided Expert Pruning):** Empirically tests whether users *without* an 80 GB GPU can prune MoEs on budget hardware (16–32 GB VRAM) using low-bit quants (`IQ1`/`IQ2` → `Q4` → `Q6`/`Q8`):
  1. **Reality Check #1 (Depth Drift):** Layer-by-layer Spearman rank correlation & Top-128 expert overlap comparing `IQ1`/`IQ2` and `INT4/NF4` against ground-truth `FP8` saliency across Layers 0 → 39.
  2. **Reality Check #2 (Dead Experts vs. Saliency & Progressive Pruning):** Does conservative 25% pruning at `IQ1`/`IQ2` followed by 50% pruning at `Q4` match direct one-shot `FP8` REAP50?

## Visual Benchmark Summary (Zero-Clutter Results)

> Interactive dashboard with live `16K | 128K | 256K | 512K | 1M` context switching & raw JSON verification: [`results/figures/benchmark_dashboard.html`](results/figures/benchmark_dashboard.html) (generated deterministically by [`scripts/generate_benchmark_charts.py`](scripts/generate_benchmark_charts.py)).

### 1. Coding Pareto Frontier at 256K & 512K Context (`PQEP50-v3` vs. Unpruned)
![Qwen4-35B-A3B Coding Pareto Frontier at 256K Context](results/figures/01_pareto_frontier_256k.png)

![Qwen4-35B-A3B Coding Pareto Frontier at 512K Context](results/figures/01b_pareto_frontier_512k.png)

### 2. Full 6-Panel Long-Context, Token Efficiency & 5-Suite Dashboard
![PQEP50-v3 6-Panel Benchmarks and 1M Context Scaling](results/figures/02_unsloth_style_6panel_benchmarks.png)

### 3. Independent 8 GB GPU Community Benchmark (`Pigzields/halcyon` + DFlash2 on RTX 3070 Ti)
![Independent 8 GB GPU Shootout PQEP50-v3-Q4_K_M vs Swift](results/figures/05_community_8gb_shootout.png)

### 4. Track B PQEP Depth-Drift & Stage 1 Architecture Anatomy
![Track B PQEP Depth-Drift and Critical Expert Casualties](results/figures/03_track_b_pqep_depth_drift.png)

![Stage 1 Qwen4 Architecture Anatomy and Minimum GPU Tier Drop](results/figures/04_architecture_vram_anatomy.png)

## Published Models & Datasets (Hugging Face Hub)

Always pass `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on` in `llama.cpp` so Qwen4's 20.48B PLE n-gram table stays off GPU VRAM (`11.52 GB` in `PQEP50-v3` with exact `q4_0`-PLE).

| Artifact | Method / Experts | Measured GPU VRAM | Headline Result |
| :--- | :--- | :---: | :--- |
| **[`Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF)** *(Flagship!)* | **Pure-BF16 Healed + Verify/Correct DPO + STaR Hard-380 Cured + Coding Imatrix** (`128` exp, -50%) | **13.09 GiB** (`Q5_K_M`, `25.08 GB` disk w/ `q4_0`-PLE) | **`93.9%` HE (#1!) / `89.6%` HE+ (#1!) / `73.3%` MBPP+ / `82.0%` BFCL v3 / `20/23` BIM (5.8m)** — **beats Unpruned 256-expert `UD-Q5_K_XL` (`~28 GiB`) by `+2.4%` HE, `+2.4%` HE+, and `+3.2%` MBPP+** at half the experts & half the VRAM! |
| **[`Qwen4-35B-A3B-Coding-PQEP50-v2-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v2-GGUF)** | Pure-BF16 Healed + Round-2 DPO + Coding Imatrix (`128` exp, -50%) | **13.09 GiB** (`Q5_K_M`) | **`92.7%` HE / `87.8%` HE+ / `72.8%` MBPP+** (`-56–60%` fewer tokens vs. v1) |
| **[`Qwen4-Coding-Verified-Dataset`](https://huggingface.co/datasets/brijksharma/Qwen4-Coding-Verified-Dataset)** | **4-Split Execution-Verified Coding & Agentic Dataset** | — | `sft_curated` (`25,736` rows across 12 frontier repos) + `verified_rft` (`1,620`) + `verify_correct_pairs` (`546`) + `hard_380_cured` (`184` STaR + repair pairs) |
| **[`Qwen4-35B-A3B-Coding-PQEP50-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-GGUF)** | **Track B Zero-Shot 2-Step Progressive** (`128` exp, -50%) | **13.09 GiB** (`Q5_K_M`) | **`90.2%` HE / `72.0%` MBPP+** — beats 1-shot FP8 `REAP50` on all 4 metrics & beats `UD-IQ2_XS` by **`+4.3%`** on `MBPP+` |
| **[`Qwen4-35B-A3B-Coding-REAP25-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP25-GGUF)** | Track A Zero-Shot 1-Shot FP8 (`192` exp, -25%) | **18.43 GiB** (`Q5_K_M`) | **`92.1%` HE / `73.5%` MBPP+ / `21/23` BIM (7.2m)** — beats `UD-Q3_K_XL` at 24 GB |
| **[`Qwen4-35B-A3B-Coding-REAP40-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP40-GGUF)** | Track A Zero-Shot 1-Shot FP8 (`154` exp, -40%) | **17.42 GiB** (`Q6_K`) | **`91.5%` HE / `73.0%` MBPP+** — smallest 24 GB zero-shot contender |
| **[`Qwen4-35B-A3B-Coding-REAP50-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP50-GGUF)** | Track A Zero-Shot 1-Shot FP8 (`128` exp, -50%) | **13.09 GiB** (`Q5_K_M`) / **21.99 GiB @ 1M ctx!** | **`70.6%` MBPP+ / `20/23` BIM** — fits **full 1M context on a single 24 GB GPU** |
| **[`Qwen4-35B-A3B-Coding-REAP-Saliency`](https://huggingface.co/datasets/brijksharma/Qwen4-35B-A3B-Coding-REAP-Saliency)** | Raw `40×256` Saliency & PQEP Dataset | — | Full FP8 (`24,576` samples), `sim4bit`/`sim2bit`/`sim1.5bit`/`pqep50` JSONs, reports, CSVs & 4 figures |

Full Iso-VRAM, Iso-Precision (`Q5` vs `Q5`), and 5-suite benchmark tables: [`results/iso_vram_showdown.md`](results/iso_vram_showdown.md) | Complete lab journal: [`docs/journal.md`](docs/journal.md).

## Learning & Execution Roadmap

| Stage | Focus | Compute Needed | Status |
| :--- | :--- | :--- | :---: |
| **Stage 1** | **Anatomy of `Qwen4-35B-A3B`** — exact tensor & GB breakdown | 0 credits (Local CPU) | ✅ Complete |
| **Stage 2** | **Calibration Mix & Dry-Run Toolkit** — dataset + REAP/PQEP code | 0 credits (Local CPU) | ✅ Complete |
| **Stage 3** | **Track A + Track B Profiling** — FP8 ground truth vs. `sim4bit`/`sim2bit`/`sim1.5bit` | Colab A100 | ✅ Complete |
| **Stage 4** | **Pruning Frontier (`25/40/50%`), Track B `PQEP50` & 7-Contender Evals** | Colab CPU + L4 | ✅ Complete |
| **Stage 5** | **v1 Public Release** — 4 dedicated HF repos + `40×256` saliency dataset + journal | 0 credits | ✅ Complete |
| **Stage 6** | **`PQEP50-v2` & `PQEP50-v3` Pure-BF16 Healing, Verify & Correct DPO, STaR Hard-380 Cure & Full 5-Suite + Iso-Precision Benchmarks** | Colab G4 96GB | ✅ Complete |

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

## License & Citation

Released under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Under **Section 4(d)** of Apache-2.0, any redistribution, re-quantization, fine-tune, or derivative work must retain the attribution notices in [`NOTICE`](NOTICE).

If you use `PQEP50-v3`, the verified datasets, or these pruning/healing scripts in your benchmarks, models, or research, please cite:

```bibtex
@misc{sharma2026qwen4pqep50,
  title        = {Qwen4-35B-A3B Coding Specialist (PQEP50-v3): Progressive Quantization-Guided MoE Expert Pruning and Pure-BF16 Execution-Verified Healing},
  author       = {Sharma, Brij Kishor},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF}},
  note         = {GitHub: https://github.com/kishorsharma/qwen-coding-model}
}
```
