# Stage 4 — Iso-VRAM Coding Benchmark Showdown (`Qwen/Qwen4-35B-A3B`)

> Executed on `NVIDIA L4` (`23.0 GiB` VRAM) with identical `llama.cpp` (`llama-server`) settings across all 6 contenders: `-ngl 99 -c 16384 --parallel 1 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --reasoning-format deepseek --reasoning-budget 0`, greedy `temperature=0.0`, official `EvalPlus` harness (`164` HumanEval/HumanEval+ tasks + `378` MBPP/MBPP+ tasks + `8` local Python execution smoke tasks = **550 unit-tested coding tasks per model**).

## 1. Before vs. After — Complete 7-Contender Iso-VRAM, Pruning Cliff & Track B PQEP50 Results

| Contender | VRAM Tier | Experts | Backbone Params | Disk Size (incl. PLE) | Measured GPU VRAM | Decode Speed | Smoke (8) | Smoke Exact Tokens | **HumanEval** | **HumanEval+** | HE Est. Tokens (avg) | **MBPP** | **MBPP+** | MBPP Est. Tokens (avg) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen4-PQEP50` (`Q5_K_M`, 2-step)** | **16 GB** | **128 (-50%)** | **18.9B** | **27.64 GB** | **13.09 GiB** | 53.6 tok/s | 8 / 8 | 1,890 | **90.2%** | **85.4%** | **62,937 (383.8)** | **84.9%** | **72.0%** | **120,218 (318.0)** |
| **`Qwen4-REAP50` (`Q5_K_M`, 1-shot)** | **16 GB** | **128 (-50%)** | **18.9B** | 28.92 GB | **13.09 GiB** | **67.0 tok/s** | 8 / 8 | **1,114** | 87.8% | 84.8% | 65,103 (397.0) | 83.9% | 70.6% | 130,851 (346.2) |
| `Qwen4-Unpruned` (`UD-IQ2_XS`) | 16 GB | 256 (0%) | 35.0B | 24.47 GB | 12.13 GiB | 52.9 tok/s | 8 / 8 | 1,576 | **92.7%** | **88.4%** | 68,733 (419.1) | **85.2%** | 67.7% | 170,577 (451.3) |
| **`Qwen4-REAP25` (`Q5_K_M`)** | **24 GB** | **192 (-25%)** | **27.0B** | 34.65 GB | **18.43 GiB** | **51.7 tok/s** | 8 / 8 | 1,671 | **92.1%** | 87.2% | 64,959 (396.1) | 87.3% | **73.5%** | **135,741 (359.1)** |
| **`Qwen4-REAP40` (`Q6_K`)** | **24 GB** | **154 (-40%)** | **22.2B** | 40.04 GB | **17.42 GiB** | 48.6 tok/s | 8 / 8 | **1,112** | 91.5% | 86.0% | **46,372 (282.8)** | 87.0% | 73.0% | **94,479 (249.9)** |
| **`Qwen4-REAP50` (`Q8_0`)** | **24 GB** | **128 (-50%)** | **18.9B** | 41.92 GB | **19.06 GiB** | 44.1 tok/s | 8 / 8 | 1,163 | 91.5% | 87.8% | 62,390 (380.4) | 84.7% | 70.6% | 150,312 (397.7) |
| `Qwen4-Unpruned` (`UD-Q3_K_XL`) | 24 GB | 256 (0%) | 35.0B | 30.88 GB | 18.10 GiB | 49.6 tok/s | 8 / 8 | 1,678 | 91.5% | **89.0%** | 63,039 (384.4) | **88.1%** | 73.3% | 137,130 (362.8) |

## 2. Minimum GPU Tier Drop (Same Quantization Precision — Before vs. After Pruning)

| Target Precision | Unpruned (`256` experts, 35.0B) | Min. GPU Before | **Pruned `REAP50` (`128` experts, 18.9B)** | **Min. GPU After** |
| :--- | :---: | :--- | :---: | :--- |
| **`Q4_K_M`** *(4-bit)* | `23.66 GB` GPU | **32 GB GPU** *(too tight on 24 GB + KV)* | **~11.3 GB** GPU | **16 GB GPU** *(or 12 GB tight)* |
| **`Q5_K_M`** *(5-bit)* | `27.02 GB` GPU | **32–48 GB GPU** | **13.09 GiB** *(measured w/ 16K ctx)* | **16 GB GPU** *(2 tiers smaller!)* |
| **`Q6_K`** *(6-bit)* | `29.19 GB` GPU | **32–48 GB GPU** | **~14.8 GB** GPU | **16–24 GB GPU** |
| **`Q8_0`** *(8-bit)* | `~35.0 GB` GPU | **40–48 GB workstation / A100** | **19.06 GiB** *(measured w/ 16K ctx)* | **24 GB consumer GPU (3090/4090/L4)** |

## 3. Key Empirical Findings

1. **16 GB VRAM Tier — `REAP50-Q5_K_M` Wins Hardened `MBPP+` (`+2.9%`), Speed (`+27%`), and Token Efficiency (`-23%` to `-29%`):**
   - Unpruned 2-bit `UD-IQ2_XS` passes `85.2%` on easy base MBPP assertions but collapses `-17.5%` down to **`67.7%`** on 35× hardened edge-case tests (`MBPP+`).
   - Pruned 5-bit `REAP50-Q5_K_M` holds **`70.6%` on `MBPP+` (`+2.9%` ahead)**, decodes **`+27%` faster (`67.0` vs `52.9 tok/s`)**, and uses **`23.3%` fewer tokens on MBPP (`346` vs `451` avg/task)** and **`29.3%` fewer tokens on Smoke (`1,114` vs `1,576`)**, cutting total MBPP wall-clock time from `54.9 min` down to `41.9 min`.
   - On short single-function `HumanEval+`, unpruned `UD-IQ2_XS` retains a `+3.6%` edge (`88.4%` vs `84.8%`).
2. **Isolating Quantization vs. 50% Zero-Shot Pruning (`REAP50-Q5_K_M` vs. `REAP50-Q8_0`):**
   - Upgrading the **exact same 128 pruned experts** from `Q5_K_M` → `Q8_0` jumped `HumanEval` **`+3.7%` (`87.8% → 91.5%`)** and `HumanEval+` **`+3.0%` (`84.8% → 87.8%`)** — proving most of the `HumanEval+` delta at `Q5_K_M` was non-imatrix 5-bit quantization, not pruning damage!
   - With **50% of routed experts deleted and ZERO fine-tuning**, `REAP50-Q8_0` ties unpruned `UD-Q3_K_XL` on `HumanEval` (`91.5%` vs `91.5%`) and trails by only `-1.2%` on `HumanEval+` (`87.8%` vs `89.0%`) and `-2.7%` on `MBPP+` (`70.6%` vs `73.3%`), while using **`30.7%` fewer tokens** on structured Smoke coding tasks (`1,163` vs `1,678`).
3. **Why Unsloth's Dynamic `UD-Q3_K_XL` Is So Competitive on Qwen4 (and Clear Path to Beat It):**
   - Qwen4's intact 20.48B PLE n-gram table + BF16 attention make dynamic imatrix 3-bit (`UD-Q3_K_XL`) remarkably strong on single-function tasks (`89.0%` HE+ / `73.3%` MBPP+).
   - To surpass `UD-Q3_K_XL` outright in the 24 GB tier while keeping the 16 GB win, our data points directly to: (a) **imatrix-calibrated `REAP50` / `REAP40` / `REAP25`** (mapping the lossless pruning cliff before 50%), and/or (b) **Stage 5.1 lightweight LoRA healing** to recover the remaining `1.2–2.7%` routing calibration after a 50% cut.

---

## 4. Real-World Autonomous Multi-File Coding Benchmark (`local-llm-bim-coding-benchmark`, `128K` Context, Thinking ON)

Evaluated using the exact verbatim `PROMPT.md` inside isolated workspaces (`.venv`, `pytest 9.2.0`), followed by strict read-only adapters executed via the official `benchmark/run_checks.py` (**23 independent executable functional checks**):

| Contender (`128K` Context, Thinking ON) | Tier | Experts | VRAM @ 128K | Wall Time | Prompt Tok | Comp. Tok | Self-Pytest | README? | **Official 23 Checks** |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: |
| **`Qwen4-REAP50` (`Q5_K_M`, 5-bit)** | **16 GB** | **128 (-50%)** | **14.71 GiB** | 7.4 min | **723K** *(-14%)* | 23.2K | **72 / 72** | Yes | **`20 / 23` (87.0%)** |
| `Qwen4-Unpruned` (`UD-IQ2_XS`, 2-bit) | 16 GB | 256 (0%) | 13.75 GiB | 7.4 min | 839K | 22.2K | 64 / 64 | **Missing** | **`21 / 23` (91.3%)** |
| **`Qwen4-REAP25` (`Q5_K_M`, 5-bit)** | **24 GB** | **192 (-25%)** | **20.05 GiB** | **7.2 min** *(fastest!)* | 513K | **22.0K** | **40 / 40** | Yes | **`21 / 23` (91.3%)** |
| **`Qwen4-REAP40` (`Q6_K`, 6-bit)** | **24 GB** | **154 (-40%)** | **19.04 GiB** *(smallest 24G!)* | 10.1 min | 1,032K | 29.9K | **44 / 44** | Yes | **`17 / 23` (73.9%)** |
| **`Qwen4-REAP50` (`Q8_0`, 8-bit)** | **24 GB** | **128 (-50%)** | **20.68 GiB** | 10.6 min | 1,039K | 27.9K | **96 / 96** | Yes | **`19 / 23` (82.6%)** |
| `Qwen4-Unpruned` (`UD-Q3_K_XL`, 3-bit) | 24 GB | 256 (0%) | 19.72 GiB | 8.2 min | **314K** | 24.7K | 56 / 56 | Yes | **`22 / 23` (95.7%)** |
| *Community Ref: `Qwen4 4-bit MLX` (128K)* | *48 GB Mac* | *256 (0%)* | *—* | *~12m* | *—* | *—* | *65 / 65* | *Yes* | *`15 / 23` (65.2%)* |
| *Community Ref: `Glimmer 1.5 30B` (128K)* | *48 GB Mac* | *Dense 30B* | *—* | *~18m* | *—* | *—* | *73 / 73* | *Yes* | *`21 / 23` (91.3%)* |

## 5. Long-Context VRAM Scaling on a Single 24 GB GPU (`NVIDIA L4`, `23.03 GiB` VRAM, PLE Offloaded)

| Model | **128K** (`q8_0` KV) | **256K** (`q8_0` KV) | **512K** (`q8_0` KV) | **1M (`1,048,576`)** (`q4_0` KV) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen4-REAP50` (`Q5_K_M`, 5-bit)** | **14.71 GiB** *(fits 16 GB!)* | **16.58 GiB** | **20.46 GiB** | **21.99 GiB (FITS 1M ON 24 GB!)** |
| `Qwen4-Unpruned` (`UD-IQ2_XS`, 2-bit) | 13.75 GiB | 15.62 GiB | 19.51 GiB | 21.03 GiB *(2-bit only)* |
| `Qwen4-Unpruned` (`UD-Q3_K_XL`, 3-bit) | 19.72 GiB | 21.59 GiB | **OOM** | **OOM** |
| **`Qwen4-REAP50` (`Q8_0`, 8-bit)** | **20.68 GiB** | OOM | OOM | OOM |
| `Qwen4-Unpruned` (`UD-Q4_K_M`, 4-bit) | **OOM** *(23.66 GB weights)* | **OOM** | **OOM** | **OOM** |
