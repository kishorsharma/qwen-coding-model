# Community Writeup — Ready to Post (`r/LocalLLaMA`, Hugging Face Blog, X / LinkedIn)

---

## 1. `r/LocalLLaMA` / Hugging Face Post

**Suggested Title:**
> **I pruned 50% of Qwen4-35B-A3B's experts for coding + healed it in pure BF16 with sandbox-verified DPO & STaR: `PQEP50-v3-Q5_K_M` (`13.1 GiB`) beats unpruned 256-expert `UD-Q5_K_XL` (`~28 GiB`) at half the experts & half the VRAM**

### TL;DR

I ran an open-source, fully reproducible MoE pruning & healing study on **`Qwen/Qwen4-35B-A3B`** to answer two practical questions for local coding users:
1. **Iso-VRAM & Iso-Precision Showdown:** If you strip vision + MTP, prune 50% of idle non-coding routed experts (`256 → 128`), and heal the surviving experts in pure BF16 with execution-verified coding data, can a **16 GB GPU model (`Q5_K_M`, `13.09 GiB` VRAM)** beat not just unpruned 2-bit/3-bit (`UD-IQ2_XS`/`UD-Q3_K_XL`), but the **unpruned 256-expert `UD-Q5_K_XL` (`~28 GiB`) at the exact same `Q5` precision**?
2. **Budget-Hardware Pruning (Track B — PQEP):** If you don't own an 80 GB GPU to profile in FP8/BF16, does profiling in `1.5-bit` / `2-bit` cause catastrophic routing drift — and can a **2-step progressive loop (`sim1.5bit` 25% cut → reload 192 experts at `sim4bit` → 50% cut)** fix it?

**Headline empirical findings:**
- **Iso-Precision (`Q5` vs. `Q5`) Breakthrough — `PQEP50-v3-Q5_K_M` (`128` experts, `13.09 GiB` VRAM, `25.08 GB` disk):** Beats **unpruned 256-expert `UD-Q5_K_XL` (`~28.0 GiB` VRAM, `43.20 GB` disk)** by **`+2.4%` HumanEval (`93.9%` vs `91.5%`, #1 overall)**, **`+2.4%` HumanEval+ (`89.6%` vs `87.2%`, #1 overall)**, and **`+3.2%` hardened MBPP+ (`73.3%` vs `70.1%`)**, while generating **`-20.7%` fewer MBPP tokens** — at **half the experts and half the GPU VRAM**!
- **Full 5-Suite Profile (`PQEP50-v3-Q5_K_M`):** **`93.9%` HE / `89.6%` HE+ / `73.3%` MBPP+**, **`82.02%` BFCL v3** (`1,017/1,240` AST tool calling), **`20/23` (`87.0%`) on 128K autonomous BIM** in **`5.84 min`** (fastest run of the entire study!), **`32.0%` LiveCodeBench `test6`** (`72.1%` Easy / `38.5%` Medium), and **`27.03%` BigCodeBench-Hard** (Thinking ON `temp=0.6`).
- **Track B Pruning Breakthrough (`PQEP50` Zero-Shot):** 2-step progressive pruning (`sim1.5bit` 25% → `sim4bit` 50%) cut critical-expert casualties **10.5× (`18.40% → 1.76%`)** vs. direct 2-bit pruning, recovered **`94.4%`** Top-50% FP8 agreement, and **beat 1-shot FP8 `REAP50-Q5_K_M` on ALL FOUR EvalPlus metrics** before any fine-tuning (`90.2%` vs `87.8%` HE, `72.0%` vs `70.6%` MBPP+).
- **Zero-Shot 24 GB Hero (`REAP25-Q5_K_M`, 192 experts, `18.43 GiB`):** Even with zero fine-tuning and zero imatrix, 25% pruning beats unpruned `UD-Q3_K_XL` on `HumanEval` (`92.1%` vs `91.5%`), hardened `MBPP+` (`73.5%` vs `73.3%`), decode speed (`51.7` vs `49.6 tok/s`), and BIM wall-clock (`21/23` in `7.2 min`).
- **Full 1M Native Context on a Single 24 GB GPU:** A 50%-pruned `Q5_K_M` (`13.09 GiB` @ 16K) runs **full `1,048,576` context in `21.99 GiB` VRAM** (`q4_0` KV cache, PLE offloaded to CPU/SSD), while unpruned `UD-Q3_K_XL` OOMs at `512K` and unpruned `UD-Q4_K_M` / `UD-Q5_K_XL` OOM on 24 GB even at `4K`.

---

### Why `Qwen4-35B-A3B` Prunes So Cleanly for Local VRAM

From inspecting all 33 official BF16 safetensors headers (`56.82B` total stored params):
- **20.48B (36.0%)** is the layer-2 **PLE / Engram n-gram lookup table** — designed to stay offloaded in CPU RAM / SSD (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`) at **0 GB GPU VRAM**. With `--tensor-type per_layer_token_embd=q4_0` (exact width-128 block alignment, 0 fallbacks), PLE shrinks cleanly to `11.52 GB` on disk/RAM.
- **1.31B** is Vision (`333` tensors) + optional MTP (`31` tensors) — cleanly stripped for text-only coding.
- Of the remaining **35.04B GPU-resident backbone**, **32.21B (91.9%!)** is pure routed MoE experts (`256` experts × `40` layers; `8` active/token). Pruning 50% of routed experts cuts the GPU backbone nearly in half (`35.0B → 18.9B`) while keeping active compute per token (`~3B`) unchanged!

---

### Iso-Precision (`Q5` vs. `Q5`) & `v1 → v2 → v3` Healing Showdown

Identical deterministic greedy non-thinking `EvalPlus` settings (`temperature=0.0`, `--reasoning-format deepseek --reasoning-budget 0`, `16,384` ctx/slot, `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on`):

| Contender | VRAM Tier | Experts | Disk (GB) | Measured VRAM (16K) | **HumanEval** | **HumanEval+** | HE Tokens | **MBPP** | **MBPP+** | MBPP Tokens |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PQEP50-v3` (`Q5_K_M`, STaR Cured)** *(Flagship!)* | **16 GB** | **128 (-50%)** | **25.08** | **`13.09 GiB`** | **`93.9%` (#1!)** | **`89.6%` (#1!)** | **`26,320`** | `85.4%` | **`73.3%`** | **`47,294`** |
| **`PQEP50-v2` (`Q5_K_M`, Round-2 DPO)** | 16 GB | 128 (-50%) | 25.08 | `13.09 GiB` | `92.7%` | `87.8%` | `27,471` | `85.2%` | `72.8%` | `47,919` |
| `PQEP50-v1` (`Q5_K_M`, Zero-Shot 2-Step) | 16 GB | 128 (-50%) | 27.64 | `13.09 GiB` | `90.2%` | `85.4%` | `62,937` | `84.9%` | `72.0%` | `120,218` |
| `REAP50` (`Q5_K_M`, Zero-Shot 1-Shot FP8) | 16 GB | 128 (-50%) | 28.92 | `13.09 GiB` | `87.8%` | `84.8%` | `65,103` | `83.9%` | `70.6%` | `130,851` |
| `Unpruned` (`UD-IQ2_XS`, 16 GB Baseline) | 16 GB | 256 (0%) | 24.47 | `12.13 GiB` | `92.7%` | `88.4%` | `68,733` | `85.2%` | `67.7%` | `170,577` |
| `REAP25` (`Q5_K_M`, Zero-Shot 24 GB Hero) | 24 GB | 192 (-25%) | 34.65 | `18.43 GiB` | `92.1%` | `87.2%` | `64,959` | `87.3%` | **`73.5%`** | `135,741` |
| `Unpruned` (`UD-Q3_K_XL`, 24 GB Baseline) | 24 GB | 256 (0%) | 30.88 | `18.10 GiB` | `91.5%` | `89.0%` | `63,039` | **`88.1%`** | **`73.3%`** | `137,130` |
| `Unpruned` (`UD-Q5_K_XL`, **Iso-Precision `Q5` Ceiling**) | **32+ GB** | **256 (0%)** | `43.20` | **`~28.0 GiB`** *(OOMs 24G!)* | `91.5%` | `87.2%` | `29,494` | `87.6%` | `70.1%` | `59,603` |

**Look at the `Q5_K_M` vs. `UD-Q5_K_XL` row:** Deleting half the experts (`256 → 128`) and specializing the surviving 128 experts for coding didn't just preserve quality—it **beat the unpruned 256-expert `UD-Q5_K_XL` ceiling** by **`+2.4%` HE**, **`+2.4%` HE+**, and **`+3.2%` MBPP+** while cutting GPU VRAM in half (`13.09 GiB` vs `~28.0 GiB`) and cutting MBPP output tokens by **`-20.7%`**!

---

### Full 5-Suite Publication Benchmark (`PQEP50-v3-Q5_K_M`)

| Suite | Protocol | **`PQEP50-v3-Q5_K_M` Score** | Breakdown / Notes |
| :--- | :--- | :--- | :--- |
| **EvalPlus (`HumanEval` / `HumanEval+`)** | 164 tasks, greedy non-thinking | **`93.9%` / `89.6%`** | **#1 overall** (`+2.4%` / `+2.4%` vs. Unpruned `UD-Q5_K_XL`) |
| **EvalPlus (`MBPP` / `MBPP+`)** | 378 tasks, greedy non-thinking | **`85.4%` / `73.3%`** | **`+3.2%`** vs. `UD-Q5_K_XL`, **`+5.6%`** vs. `UD-IQ2_XS`, tied `UD-Q3_K_XL` |
| **BFCL v3 (AST Tool Use)** | 1,240 tasks (`--jinja` native tools) | **`82.02%` (`1,017/1,240`)** | `simple 92.3%`, `multiple 91.5%`, `parallel 86.0%`, `parallel_mult 76.0%`, `irrelevance 58.8%` |
| **23-Check 128K BIM** | Autonomous multi-file SWE, Thinking ON | **`20 / 23` (`87.0%`)** | **`5.84 min`** *(fastest BIM run ever!)*, `README.md`, `92/96` self-pytests |
| **LiveCodeBench (`test6`)** | 175 post-cutoff tasks, Thinking ON (`4K` cap) | **`32.0%` (`56/175`)** | **`Easy 72.1%`** (`31/43`), **`Medium 38.5%`** (`20/52`), `Hard 6.3%` (`5/80`) |
| **BigCodeBench-Hard (`v0.1.4`)** | 148 multi-library tasks, Thinking ON (`temp=0.6`, `2K` budget) | **`27.03%` (`40/148`)** | Non-Thinking greedy: `26.35%` (`39/148`); `temp=0.6` cut `<think>` timeouts `62 → 1` |

---

### How I Built `PQEP50-v3` (Every Step Open-Source)

1. **2-Step Progressive `PQEP50` Pruning (Track B):** Track B depth-drift tests across `40` layers proved `sim4bit` profiling is virtually lossless (`ρ = 0.9981`, `0.00%` casualties), direct 1-shot `sim2bit` kills `26.56%` of critical deep experts, while BitNet-style `sim1.5bit` is safe for a conservative 25% cut (`1.56%` casualties). Running `sim1.5bit` (25%) → `sim4bit` re-profile (50%) cut casualties **10.5× (`18.40% → 1.76%`)** and beat 1-shot FP8 `REAP50` across all 4 EvalPlus metrics by adapting to post-cut routing shift.
2. **Strict 12-Repo Frontier Coding Curation (`sft_curated` v3):** Audited `283,991` raw rows across 12 frontier coding/SWE repos and stripped **`90.9%`** noisy/non-coding/broken-AST/contaminated rows → **`25,736` clean rows** (`108.95M` tokens, `67.4%` thinking / `32.6%` non-thinking, `100%` pass on Qwen4 `chat_template.jinja`, `0` non-coding tools).
3. **Pure-BF16 Healing (`510.2M` Trainable Params, 0-VRAM CPU PLE):** Jointly trained `250` Linear LoRA (`r=32`) + `80` Blackwell `torch._grouped_mm` 3D MoE LoRA (`r=16`, `6.1×` faster) + `40` unfrozen `mlp.gate` routers in pure BF16 with the `20.48B` PLE frozen in host RAM (`56.87 GiB` peak VRAM). Held-out `val_loss` dropped monotonically **`0.6183 → 0.5368` (`-13.2%`)** across `41.58M` tokens.
4. **Execution-Verified "Verify & Correct" Loop + Round-2 DPO (`PQEP50-v2`):** Evaluated `2,000` strictly unseen, double-decontaminated `KodCode-V1` medium/hard tasks in a 48-core sandbox with 2 real-traceback repair turns (**`53.7% → 81.0%`**, `+27.3%` jump), harvesting `1,620` `verified_rft` rows + `546` `(chosen, rejected)` pairs. Round-2 Pure-BF16 DPO/RPO + 632-tensor coding `imatrix` lifted EvalPlus to `92.7%` HE / `87.8%` HE+ / `72.8%` MBPP+ while slashing output tokens **`-56–60%`**.
5. **Failure-Driven "Hard-380" STaR Cure + Round-3 Micro-DPO (`PQEP50-v3`):** Re-running the `380` unsolved tasks on `PQEP50-v2` pushed unseen `KodCode` to **`86.6%` (`1,732/2,000`)**. On-policy STaR rationalization on the remaining `268` tasks sandbox-verified **`+134` more cures** (`184` combined `hard_380_cured` pairs). Gentle Round-3 Pure-BF16 micro-DPO/RPO (`11` steps, `LR=1.5e-6`, `rpo_alpha=0.25`) passed the EvalPlus Go/No-Go gate **`4/4` GREEN**, hitting **`93.9%` HE / `89.6%` HE+ / `73.3%` MBPP+** and beating unpruned `UD-Q5_K_XL`!

---

### Quick `llama.cpp` Commands

*(Note: HF's sidebar shows total file size including the 20.48B CPU/SSD PLE table; passing `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on` keeps actual GPU VRAM at **13.09 GiB** @ 16K and **~14.7 GiB** @ 128K.)*

```bash
# 16 GB GPU — Flagship PQEP50-v3 (13.09 GiB @ 16K, ~14.7 GiB @ 128K, beats Unpruned UD-Q5_K_XL!)
llama-server \
  -hf brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF:Q5_K_M \
  -ngl 99 -c 131072 -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-format deepseek \
  --temp 0.6 --top-p 0.95 --top-k 20 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU

# 24 GB GPU — Full 1M Native Context (21.99 GiB VRAM!)
llama-server \
  -hf brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF:Q5_K_M \
  -ngl 99 -c 1048576 -ctk q4_0 -ctv q4_0 \
  --jinja --reasoning-format deepseek \
  --temp 0.6 --top-p 0.95 --top-k 20 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU

# 24 GB GPU — Zero-Shot 25% Pruned REAP25-Q5_K_M (18.43 GiB @ 16K, 20.05 GiB @ 128K)
llama-server \
  -hf brijksharma/Qwen4-35B-A3B-Coding-REAP25-GGUF:Q5_K_M \
  -ngl 99 -c 131072 -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-format deepseek \
  --temp 0.6 --top-p 0.95 --top-k 20 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
```

### Honest Limitations
- **Strictly coding-specialized:** Both REAP/PQEP pruning (`24,576` coding samples) and Stage 6 healing (`25,736` coding/SWE traces + `KodCode` DPO/STaR) target coding & agentic SWE; non-coding trivia, creative writing, and multilingual chat are intentionally traded for higher coding precision in half the VRAM.
- **Use `temp=0.6` with Thinking ON:** On `BigCodeBench-Hard`, running Qwen4 Thinking ON at greedy `temp=0.0` caused `62` `<think>` repetition timeouts (`18.24%`), whereas Qwen's recommended `temp=0.6` (`--reasoning-budget 2048`) dropped `EmptyCode` to `1` (`27.03%`).
- **BFCL `irrelevance` headroom:** Positive tool calling is very strong (`simple 92.3%`, `multiple 91.5%`, `parallel 86.0%`), while abstaining on irrelevant tools (`58.8%`) is the main remaining target for a future negative-tool-abstention pass.

### Links (All Open-Source, Apache-2.0)
- **Flagship Model (`PQEP50-v3` — beats `UD-Q5_K_XL` at half VRAM):** https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF
- **4-Split Execution-Verified Coding Dataset (`sft_curated`, `verified_rft`, `verify_correct_pairs`, `hard_380_cured`):** https://huggingface.co/datasets/brijksharma/Qwen4-Coding-Verified-Dataset
- **Previous Milestones & Zero-Shot Frontier:**
  - `PQEP50-v2` (Round-2 DPO): https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v2-GGUF
  - `PQEP50-v1` (Zero-shot 2-step Track B): https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-GGUF
  - `REAP25` (Zero-shot 24 GB hero): https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP25-GGUF
  - `REAP40` / `REAP50`: https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP40-GGUF | https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP50-GGUF
- **Raw `40×256` Saliency & PQEP Dataset:** https://huggingface.co/datasets/brijksharma/Qwen4-35B-A3B-Coding-REAP-Saliency
- **Full Code, Scripts, Raw Benchmark JSONs & Lab Journal (GitHub):** https://github.com/kishorsharma/qwen-coding-model

---

## 2. Short X / LinkedIn Post

> I pruned **50% of `Qwen4-35B-A3B`'s routed experts** (`256 → 128`) for coding and healed it in pure BF16 with sandbox-verified DPO + STaR.
>
> The result (**`PQEP50-v3-Q5_K_M`**, **`13.09 GiB` VRAM**, **`25.08 GB` disk**) actually **beats unpruned 256-expert `UD-Q5_K_XL` (`~28 GiB` VRAM)** at the exact same `Q5` precision — with **half the experts and half the VRAM**:
>
> - **EvalPlus:** **`93.9%` HumanEval (+2.4%)** · **`89.6%` HumanEval+ (+2.4%)** · **`73.3%` MBPP+ (+3.2%)** · **`-20.7%` fewer MBPP tokens**
> - **Full 5-Suite:** **`82.0%` BFCL v3** (`1,240` tool-use tasks) · **`20/23` 128K BIM** in **`5.84 min`** (fastest ever!) · **`32.0%` LiveCodeBench `test6`** (`72.1%` Easy) · **`27.0%` BigCodeBench-Hard**
> - **1M Context on 24 GB:** Fits **full `1,048,576` context in `21.99 GiB` VRAM** (where unpruned `UD-Q3_K_XL` OOMs at `512K` and `UD-Q5_K_XL` OOMs at `4K`!)
> - **Track B Discovery:** 2-step progressive pruning (`1.5-bit` 25% → `4-bit` 50%) cut low-bit casualties **10.5× (`18.4% → 1.76%`)** and beat 1-shot FP8 pruning before fine-tuning!
>
> Everything is Apache-2.0 — flagship GGUFs, 4-split execution-verified coding dataset, raw `40×256` saliency dataset, training/eval scripts & lab journal:
> - Flagship Model: https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF
> - Verified Dataset: https://huggingface.co/datasets/brijksharma/Qwen4-Coding-Verified-Dataset
> - Code & Journal: https://github.com/kishorsharma/qwen-coding-model
