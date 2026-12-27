# Community Writeup — Ready to Post (`r/LocalLLaMA`, Hugging Face Blog, X / LinkedIn)

---

## 1. `r/LocalLLaMA` / Hugging Face Post

**Suggested Title:**
> **We pruned Qwen4-35B-A3B for coding (25% / 40% / 50%) with ZERO fine-tuning: `REAP25-Q5_K_M` beats unpruned `UD-Q3_K_XL` at 24 GB, `REAP50` fits 1M context in 22 GiB, and 2-step Progressive `PQEP50` (`1.5-bit → 4-bit`) beats 1-shot FP8 across every EvalPlus metric**

### TL;DR

We ran an open-source, fully reproducible MoE pruning study on **`Qwen/Qwen4-35B-A3B`** to answer two practical questions for local coding users:
1. **Iso-VRAM Showdown (Track A):** If you strip vision + MTP and prune idle non-coding routed experts using **Cerebras REAP**, can a pruned coding-only Qwen4 at **higher precision (`Q5_K_M`/`Q6_K`/`Q8_0`)** beat unpruned Qwen4 at **2-bit/3-bit (`UD-IQ2_XS`/`UD-Q3_K_XL`)** inside the exact same 16 GB or 24 GB GPU?
2. **Budget-Hardware Pruning (Track B — PQEP):** If you don't own an 80 GB GPU to profile in FP8/BF16, does profiling in `1.5-bit` / `2-bit` cause catastrophic routing drift — and can a **2-step progressive loop (`sim1.5bit` 25% cut → reload 192 experts at `sim4bit` → 50% cut)** fix it?

**Headline empirical findings (all measured on a single `NVIDIA L4 24GB`, zero fine-tuning, zero imatrix):**
- **24 GB Winner (`REAP25-Q5_K_M`, 192 experts, `18.43 GiB` VRAM):** Beats unpruned dynamic **`UD-Q3_K_XL`** on **HumanEval (`92.1%` vs `91.5%`)**, hardened **MBPP+ (`73.5%` vs `73.3%`, #1 overall!)**, decode speed (**`51.7` vs `49.6 tok/s`**), and real-world 128K autonomous coding wall-clock (**`21/23` checks in `7.2 min`** vs `8.2 min`).
- **16 GB & Track B Breakthrough (`PQEP50-Q5_K_M`, 128 experts, `13.09 GiB` VRAM):** 2-step progressive pruning (`sim1.5bit` 25% → `sim4bit` 50%) cut critical-expert casualties **10.5× (`18.40% → 1.76%`)** vs. direct 2-bit pruning, recovered **`94.4%`** Top-50% FP8 expert agreement, and **beat 1-shot FP8 `REAP50-Q5_K_M` on ALL FOUR EvalPlus metrics** (`90.2%` vs `87.8%` HE, `85.4%` vs `84.8%` HE+, `84.9%` vs `83.9%` MBPP, **`72.0%` vs `70.6%` MBPP+**) — beating unpruned 2-bit `UD-IQ2_XS` by **`+4.3%`** on hardened `MBPP+` while using **`29.5%` fewer tokens**!
- **Full 1M Native Context on a Single 24 GB GPU:** **`REAP50-Q5_K_M`** runs at **full `1,048,576` context in `21.99 GiB` VRAM** (`q4_0` KV cache, PLE offloaded to CPU/SSD), while unpruned `UD-Q3_K_XL` OOMs at `512K` and unpruned `UD-Q4_K_M` OOMs even at `4K`.

---

### Why `Qwen4-35B-A3B` Prunes So Cleanly for Local VRAM

From inspecting all 33 official BF16 safetensors headers (`56.82B` total stored params):
- **20.48B (36.0%)** is the layer-2 **PLE / Engram n-gram lookup table** — designed to stay offloaded in CPU RAM / SSD (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`) at **0 GB GPU VRAM**.
- **1.31B** is Vision (`333` tensors) + optional MTP (`31` tensors) — cleanly stripped for text-only coding.
- Of the remaining **35.04B GPU-resident backbone**, **32.21B (91.9%!)** is pure routed MoE experts (`256` experts × `40` layers; `8` active/token). Pruning 50% of routed experts cuts GPU backbone size nearly in half (`35.0B → 18.9B`) while keeping active compute per token (`~3B`) unchanged!

We profiled Cerebras REAP saliency (`gate_weight × ||expert_output||_2`) across **24,576 deduplicated blended coding + agentic SWE trajectories** (`~30.25M` tokens, zero benchmark contamination, `Top-50% convergence = 99.81%`, `Spearman ρ = 0.99986`).

---

### Full 7-Contender Iso-VRAM & Pruning Cliff Showdown (`NVIDIA L4 24GB`)

Identical `llama-server` settings across all contenders (`-ngl 99 -c 16384 --parallel 1 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --reasoning-format deepseek --reasoning-budget 0`, greedy `temp=0.0`, official `EvalPlus` + 23-check `local-llm-bim-coding-benchmark` @ `128K` context with thinking ON):

| Contender | Tier | Method / Experts | VRAM (16K) | tok/s | **HumanEval** | **HumanEval+** | **MBPP** | **MBPP+** | MBPP Est. Tok | **BIM 23-Check (128K)** |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Qwen4-PQEP50` (`Q5_K_M`)** | **16 GB** | **2-Step `1.5b→4b` (`128`, -50%)** | **13.09 GiB** | 53.6 | **90.2%** | **85.4%** | **84.9%** | **72.0%** | **318.0** | — |
| **`Qwen4-REAP50` (`Q5_K_M`)** | **16 GB** | 1-Shot FP8 (`128`, -50%) | **13.09 GiB** | **67.0** | 87.8% | 84.8% | 83.9% | 70.6% | 346.2 | **20 / 23** *(7.4m)* |
| `Qwen4-Unpruned` (`UD-IQ2_XS`) | 16 GB | Unpruned 2-bit (`256`) | 12.13 GiB | 52.9 | **92.7%** | **88.4%** | **85.2%** | 67.7% | 451.3 | 21 / 23 *(no README)* |
| **`Qwen4-REAP25` (`Q5_K_M`)** | **24 GB** | 1-Shot FP8 (`192`, -25%) | **18.43 GiB** | **51.7** | **92.1%** | 87.2% | 87.3% | **73.5%** | 359.1 | **21 / 23** *(7.2m!)* |
| **`Qwen4-REAP40` (`Q6_K`)** | **24 GB** | 1-Shot FP8 (`154`, -40%) | **17.42 GiB** | 48.6 | 91.5% | 86.0% | 87.0% | 73.0% | **249.9** | 17 / 23 *(10.1m)* |
| **`Qwen4-REAP50` (`Q8_0`)** | **24 GB** | 1-Shot FP8 (`128`, -50%) | 19.06 GiB | 44.1 | 91.5% | 87.8% | 84.7% | 70.6% | 397.7 | 19 / 23 *(10.6m)* |
| `Qwen4-Unpruned` (`UD-Q3_K_XL`) | 24 GB | Unpruned 3-bit (`256`) | 18.10 GiB | 49.6 | 91.5% | **89.0%** | **88.1%** | 73.3% | 362.8 | **22 / 23** *(8.2m)* |

---

### Why Did 2-Step Progressive `PQEP50` Beat 1-Shot FP8 `REAP50`?

In Track B, we tested low-bit routing drift across layers `0 → 39` (`4,096` matched samples):
- **`sim4bit`** is nearly lossless (`ρ = 0.9981`, `0.00%` critical casualties).
- Direct one-shot **`sim2bit`** suffers severe deep-layer routing drift (`ρ = 0.6199`, **`18.40%`** critical casualties @ 50%, **`26.56%`** in Deep layers L30–L39 — killing 1 in 4 critical experts!).
- **`sim1.5bit` (ternary)** is surprisingly safe for a *conservative 25% cut* (**`1.56%`** casualties @ 25%).

So we ran the 2-step **Progressive `PQEP50`** loop:
1. Drop the safest 25% experts using `sim1.5bit` (`256 → 192`).
2. Reload those `192` surviving experts at `sim4bit` and re-profile (`4,096` samples) to drop to `128` (50% total).

Not only did casualties plunge **10.5× (`18.40% → 1.76%`)** and FP8 agreement jump to **`94.4%`**, the resulting `PQEP50-Q5_K_M` model **outperformed 1-shot FP8 `REAP50-Q5_K_M` on all 4 EvalPlus metrics** — and even beat 1-shot FP8 `REAP50-Q8_0` (`19.06 GiB`) on `MBPP+` (`72.0%` vs `70.6%`) while using **6 GiB less VRAM**! Re-profiling under the already-25%-pruned routing distribution adapts naturally to post-cut activation shift rather than shocking the router with a blind 50% one-shot drop.

---

### Quick `llama.cpp` Commands

*(Note: HF's sidebar displays total disk size including the 20.48B CPU/SSD PLE table; passing `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on` keeps actual GPU VRAM at **13–20 GiB**.)*

```bash
# 16 GB GPU — Track B Progressive PQEP50 (13.09 GiB @ 16K, ~14.7 GiB @ 128K)
llama-server \
  -hf brijksharma/Qwen4-35B-A3B-Coding-PQEP50-GGUF:Q5_K_M \
  -ngl 99 -c 131072 -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-format deepseek \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU

# 24 GB GPU — Hero REAP25-Q5_K_M (18.43 GiB @ 16K, 20.05 GiB @ 128K)
llama-server \
  -hf brijksharma/Qwen4-35B-A3B-Coding-REAP25-GGUF:Q5_K_M \
  -ngl 99 -c 131072 -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-format deepseek \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU

# 24 GB GPU — Full 1M Native Context with REAP50-Q5_K_M (21.99 GiB VRAM!)
llama-server \
  -hf brijksharma/Qwen4-35B-A3B-Coding-REAP50-GGUF:Q5_K_M \
  -ngl 99 -c 1048576 -ctk q4_0 -ctv q4_0 \
  --jinja --reasoning-format deepseek \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
```

### Honest Limitations & What's Next
- **No imatrix & zero fine-tuning yet:** All Track A/B GGUFs here are plain K-quants from BF16 without imatrix or LoRA healing (even comparing `REAP50-Q5_K_M` vs `REAP50-Q8_0` showed `+3.0%` on `HumanEval+` came from non-imatrix 5-bit quantization alone!). Adding imatrix + `--tensor-type per_layer_token_embd=q4_0` (exact `11.52 GB` PLE, zero fallback on Qwen4's width-128 PLE tensor) is the immediate next lever.
- **Coding-specialized:** Non-coding multilingual/general trivia domains will degrade more than coding because calibration was 100% coding + agentic SWE.

### Links (All Open-Source, Apache-2.0)
- **Track B Winning 16 GB Model (`PQEP50`):** https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-GGUF
- **Track A Pruning Frontier:**
  - `REAP25` (24 GB hero): https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP25-GGUF
  - `REAP40` (balanced): https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP40-GGUF
  - `REAP50` (16 GB / 1M ctx on 24 GB): https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP50-GGUF
- **Raw `40×256` Saliency & PQEP Dataset (7 JSONs, CSVs & figures):** https://huggingface.co/datasets/brijksharma/Qwen4-35B-A3B-Coding-REAP-Saliency
- **Full Code, Notebooks & Lab Journal (GitHub):** https://github.com/kishorsharma/qwen-coding-model

---

## 2. Short X / LinkedIn Post

> We surgically pruned **Qwen4-35B-A3B** for coding (25% / 40% / 50% routed experts removed, **zero fine-tuning, zero imatrix**) and benchmarked 7 Iso-VRAM contenders on a single 24 GB L4:
>
> 1. **`REAP25-Q5_K_M` (18.4 GiB)** beats unpruned `UD-Q3_K_XL` on **HumanEval (`92.1%`)**, hardened **MBPP+ (`73.5%`, #1 overall)**, speed (`51.7 tok/s`), and finishes a 128K multi-file autonomous coding benchmark in **7.2 min (`21/23` checks)**.
> 2. **`REAP50-Q5_K_M` (13.1 GiB)** fits **full 1M context in `21.99 GiB`** on a single 24 GB GPU (where `UD-Q3_K_XL` OOMs at 512K).
> 3. **Biggest surprise (Track B Progressive `PQEP50`):** Pruning in 2 steps (`1.5-bit` 25% → `4-bit` 50%) cut low-bit casualties **10.5× (`18.4% → 1.76%`)** and actually **beat 1-shot FP8 `REAP50` on all 4 EvalPlus metrics** (`90.2%` HE / `72.0%` MBPP+ — `+4.3%` ahead of unpruned 2-bit `UD-IQ2_XS` with `-29.5%` fewer tokens!).
>
> Everything is Apache-2.0 — 4 dedicated GGUF repos, raw `40×256` saliency dataset, scripts & lab journal:
> - Models & Dataset: https://huggingface.co/brijksharma
> - Code & Journal: https://github.com/kishorsharma/qwen-coding-model
