---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
datasets:
- brijksharma/Qwen4-Coding-Verified-Dataset
tags:
- qwen4
- moe
- pruning
- pqep
- reap
- coding
- gguf
- imatrix
- lora
- dpo
- star
- llama.cpp
---

# Qwen4-35B-A3B-Coding-PQEP50-v3 (50% Pruned · Pure-BF16 Healed · STaR Cured)

**16 GB / 24 GB Coding Specialist** derived from `Qwen/Qwen4-35B-A3B` by stripping vision + MTP, pruning **50% of routed MoE experts (`256 → 128`, cutting GPU backbone from `35.0B → 18.92B`)**, and healing the surviving experts in Pure BF16 with execution-verified **Verify & Correct DPO** and **STaR**.

> **TL;DR:** On identical greedy EvalPlus (`550` tasks), **`PQEP50-v3-Q5_K_M`** (`13.09 GiB` @ 16K · `16.58 GiB` @ 256K · `20.46 GiB` @ 512K · **`21.99 GiB` @ 1M ctx**) **beats unpruned 256-expert `UD-Q5_K_XL` (`~28 GiB` @ 16K)** on **HumanEval (`+2.4%`)**, **HumanEval+ (`+2.4%`)**, and **MBPP+ (`+3.2%`)** with **`-20.7%` fewer tokens** and **half the GPU VRAM**.

---

## Benchmarks at a Glance

![PQEP50-v3 6-Panel Long-Context Benchmarks](figures/02_unsloth_style_6panel_benchmarks.png)

### Coding Pareto Frontier — 256K & 512K Context

![Qwen4-35B-A3B Pareto Frontier at 256K Context](figures/01_pareto_frontier_256k.png)

![Qwen4-35B-A3B Pareto Frontier at 512K Context](figures/01b_pareto_frontier_512k.png)

### Independent 8 GB GPU Community Benchmark (`Pigzields/halcyon` + DFlash2)

![8 GB GPU Community Shootout PQEP50-v3-Q4_K_M vs Swift](figures/05_community_8gb_shootout.png)

---

## Quantized Files (`q4_0`-PLE + 632-Tensor Coding `imatrix`, 0 Fallbacks)

| File | Precision | Disk Size (incl. `11.52 GB` `q4_0` PLE) | GPU VRAM (`16K` / `128K` / `256K` / `512K` / `1M`) | Target Hardware |
| :--- | :---: | :---: | :---: | :--- |
| `Qwen4-35B-A3B-Coding-PQEP50-v3-Q4_K_M.gguf` | 4-bit | `22 GiB` | `~11.3G` @ 16K | 8–16 GB GPU (partial offload @ 8 GB w/ DFlash2) |
| **`Qwen4-35B-A3B-Coding-PQEP50-v3-Q5_K_M.gguf`** *(Recommended)* | **5-bit** | **`24 GiB` (`25.08 GB`)** | **`13.09G` / `14.71G` / `16.58G` / `20.46G` / `21.99G`** | **16 GB GPU (128K) · 24 GB GPU (full 1M ctx!)** |
| `Qwen4-35B-A3B-Coding-PQEP50-v3-Q6_K.gguf` | 6-bit | `26 GiB` | `~14.8G` @ 16K | 16–24 GB GPU |
| `Qwen4-35B-A3B-Coding-PQEP50-v3-Q8_0.gguf` | 8-bit | `30 GiB` | `~19.1G` @ 16K (`20.7G` @ 128K) | 24 GB GPU (3090 / 4090 / L4) |

> **Important (`-ot per_layer_token_embd=CPU`):** Qwen4 includes a `20.48B` Per-Layer Embedding (`PLE`) n-gram table capped at `q4_0` (`11.52 GB`). Offloading PLE to host RAM/SSD keeps **only the `18.92B` pruned backbone in GPU VRAM** (`13.09 GiB` for `Q5_K_M`).

---

## Quick `llama.cpp` Launch Commands

### 16 GB GPU — `Q5_K_M` (`128K` Context, Thinking ON + Native Tool Calling)
```bash
llama-server -hf brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF:Q5_K_M \
  -ngl 99 -c 131072 -ctk q8_0 -ctv q8_0 -fa on \
  --jinja --reasoning-format deepseek \
  --temp 0.6 --top-p 0.95 --top-k 20 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --port 8080
```

### 24 GB GPU — Full `1M` Native Context (`21.99 GiB` Measured VRAM!)
```bash
llama-server -hf brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF:Q5_K_M \
  -ngl 99 -c 1048576 -ctk q4_0 -ctv q4_0 -fa on \
  --jinja --reasoning-format deepseek \
  --temp 0.6 --top-p 0.95 --top-k 20 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --port 8080
```

### Fast Non-Thinking Mode (Autocomplete / EvalPlus)
```bash
llama-server -hf brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF:Q5_K_M \
  -ngl 99 -c 32768 -fa on \
  --jinja --reasoning-format deepseek --reasoning-budget 0 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --port 8080
```

---

## Detailed Tables, Architecture & Methodology

<details>
<summary><b>Click to expand: Full EvalPlus &amp; 5-Suite Benchmark Tables</b></summary>

### EvalPlus — Iso-VRAM & Iso-Precision (`Q5` vs. `Q5`)
Identical greedy `llama.cpp` non-thinking settings (`--reasoning-format deepseek --reasoning-budget 0`, `temperature=0.0`, `16,384` ctx/slot):

| Model Variant | VRAM Tier | Experts | GPU VRAM (16K) | **HumanEval** | **HumanEval+** | HE Tok | **MBPP** | **MBPP+** | MBPP Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: | ---: |
| **`PQEP50-v3` (`Q5_K_M`, STaR Hard-380 Cured)** | **16 GB** | **128 (-50%)** | **`13.09 GiB`** | **`93.9%` (#1!)** | **`89.6%` (#1!)** | **`26,320`** | `85.4%` | **`73.3%`** | **`47,294`** |
| `PQEP50-v2` (`Q5_K_M`, Round-2 DPO) | 16 GB | 128 (-50%) | `13.09 GiB` | `92.7%` | `87.8%` | `27,471` | `85.2%` | `72.8%` | `47,919` |
| `PQEP50-v1` (`Q5_K_M`, Zero-Shot 2-Step) | 16 GB | 128 (-50%) | `13.09 GiB` | `90.2%` | `85.4%` | `62,937` | `84.9%` | `72.0%` | `120,218` |
| `REAP50-v1` (`Q5_K_M`, Zero-Shot 1-Shot FP8) | 16 GB | 128 (-50%) | `13.09 GiB` | `87.8%` | `84.8%` | `65,103` | `83.9%` | `70.6%` | `130,851` |
| `Unpruned UD-IQ2_XS` (`256` experts, 2-bit) | 16 GB | 256 (0%) | `12.13 GiB` | `92.7%` | `88.4%` | `68,733` | `85.2%` | `67.7%` | `170,577` |
| `REAP25-v1` (`Q5_K_M`, `192` experts) | 24 GB | 192 (-25%) | `18.43 GiB` | `92.1%` | `87.2%` | `64,959` | `87.3%` | `73.5%` | `135,741` |
| `Unpruned UD-Q3_K_XL` (`256` experts, 3-bit) | 24 GB | 256 (0%) | `18.10 GiB` | `91.5%` | `89.0%` | `63,039` | `88.1%` | `73.3%` | `137,130` |
| **`Unpruned UD-Q5_K_XL`** *(Iso-Precision `Q5` Ceiling)* | **32+ GB** | **256 (0%)** | **`~28.0 GiB`** | `91.5%` | `87.2%` | `29,494` | `87.6%` | `70.1%` | `59,603` |

### Full 5-Suite Publication Benchmark (`PQEP50-v3-Q5_K_M`)

| Benchmark Suite | Scope / Setting | **`PQEP50-v3-Q5_K_M` Score** |
| :--- | :--- | :--- |
| **EvalPlus (`HumanEval` / `HumanEval+`)** | 164 tasks, greedy non-thinking | **`93.9%` / `89.6%`** *(new #1 overall!)* |
| **EvalPlus (`MBPP` / `MBPP+`)** | 378 tasks, greedy non-thinking | **`85.4%` / `73.3%`** *(`+3.2%` over `UD-Q5_K_XL`)* |
| **BFCL v3 (Tool Use / Function Calling)** | 1,240 AST tasks (`--jinja` native tools) | **`82.02%`** (`1,017/1,240` — `simple 92.3%`, `multiple 91.5%`, `parallel 86.0%`, `parallel_mult 76.0%`, `irrelevance 58.8%`) |
| **23-Check 128K BIM (`local-llm-bim-coding-benchmark`)** | Autonomous multi-file SWE @ 128K, Thinking ON | **`20 / 23` (`87.0%`)** in **`5.84 min`** *(fastest BIM run; `README.md` + `92/96` self-pytests)* |
| **LiveCodeBench (`test6`, post-cutoff)** | 175 tasks, Thinking ON (`4K` cap) | **`32.0%`** (`56/175` — **`Easy 72.1%`**, **`Medium 38.5%`**, `Hard 6.3%`) |
| **BigCodeBench-Hard (`v0.1.4`)** | 148 multi-library tasks, Thinking ON (`temp=0.6`, `2K` budget) | **`27.03%`** (`40/148`; Non-Thinking `26.35%`) |

</details>

<details>
<summary><b>Click to expand: Track B PQEP Pruning &amp; Stage 1 Architecture Charts</b></summary>

![Track B PQEP Depth-Drift and Critical Expert Casualties](figures/03_track_b_pqep_depth_drift.png)

![Stage 1 Qwen4 Architecture Anatomy and Minimum GPU Tier Drop](figures/04_architecture_vram_anatomy.png)

- **Stage 6.1–6.2:** Pure-BF16 healing (`510.20M` params: 250 Linear LoRA `r=32` + 80 3D MoE Expert LoRA `r=16` via Blackwell `torch._grouped_mm` + 40 unfrozen `mlp.gate` routers) over `41.58M` tokens (`val_loss 0.6183 → 0.5368`, zero overfitting).
- **Stage 6.3 (`PQEP50-v2`):** 48-core Python sandbox Verify & Correct across `2,000` unseen `KodCode-V1` tasks (`53.7% → 81.0%`) + Round-2 Pure-BF16 DPO/RPO (`546` pairs).
- **Stage 6.5 (`PQEP50-v3`):** Hard-380 diagnostic (`81.0% → 86.6%`) + On-Policy STaR rationalization (`+134` newly passing tasks, `184` ultra-hard pairs) + Round-3 Pure-BF16 micro-DPO/RPO (`11` steps, `LR=1.5e-6`, `rpo_alpha=0.25`).

</details>

---

## Open-Source Links, License & Citation

- **4-Split Verified Coding Dataset:** [`brijksharma/Qwen4-Coding-Verified-Dataset`](https://huggingface.co/datasets/brijksharma/Qwen4-Coding-Verified-Dataset)
- **Raw `40×256` Saliency & PQEP Profiles:** [`brijksharma/Qwen4-35B-A3B-Coding-REAP-Saliency`](https://huggingface.co/datasets/brijksharma/Qwen4-35B-A3B-Coding-REAP-Saliency)
- **Full Open-Source Codebase & Raw Logs:** [`kishorsharma/qwen-coding-model`](https://github.com/kishorsharma/qwen-coding-model)

Released under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Under **Section 4(d)** of Apache-2.0, any redistribution, re-quantization, fine-tune, or derivative work must retain the attribution notice in [`NOTICE`](NOTICE).

```bibtex
@misc{sharma2026qwen4pqep50,
  title        = {Qwen4-35B-A3B Coding Specialist (PQEP50-v3): Progressive Quantization-Guided MoE Expert Pruning and Pure-BF16 Execution-Verified Healing},
  author       = {Sharma, Brij Kishor},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF}},
  note         = {GitHub: https://github.com/kishorsharma/qwen-coding-model}
}
```
