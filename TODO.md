# Project TODO & Sequential Progress Tracker

Single source of truth for everything completed (`[x]`) and remaining (`[ ]`) in exact execution order for **Track A (Flagship Coding-Only Qwen4)** and **Track B (PQEP Low-Bit Routing Study)**.

---

## Stage 1 — Anatomy of `Qwen/Qwen4-35B-A3B` *(0 Credits — Local CPU)*
- [x] **1.1** Verify official upstream repositories (`Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`, `unsloth/Qwen4-35B-A3B-GGUF`, `CerebrasResearch/reap`)
- [x] **1.2** Initialize open-source repository structure (`README.md`, `.gitignore`, `docs/journal.md`)
- [x] **1.3** Fetch official metadata (`config.json`, `model.safetensors.index.json`, and HF API summaries — zero weights downloaded)
- [x] **1.4** Write and run `scripts/inspect_architecture.py` to pull exact safetensors headers across all 33 shards
- [x] **1.5** Generate exact component breakdown & VRAM pruning table (`docs/stage1_architecture_breakdown.md`) — verified 91.9% of GPU-resident backbone is routed experts & FP8 is 56.04 GB total

## Stage 2 — Dual-Track Calibration & Local Dry-Run Toolkit *(0 Credits — Local CPU)*
- [x] **2.1** Elevate **Track B (PQEP Reality Checks)** alongside **Track A (Flagship Coding Model)** in `README.md` and `docs/journal.md`
- [x] **2.2** Inspect `transformers` Qwen4 MoE source (`modeling_qwen4_moe.py`) and Cerebras REAP math (`observer.py`, `pruning_metrics.py`)
- [x] **2.3** Design 6-domain coding + agentic calibration recipe (`docs/stage2_calibration_design.md`) and builder (`scripts/build_calibration_dataset.py`)
- [x] **2.4** Generate offline 64-sample stratified smoke calibration dataset (`data/calibration/coding_calib_smoke_64.jsonl`)
- [x] **2.5** Write memory-efficient Qwen4 REAP profiler (`scripts/profile_reap.py`) with blockwise FP8 & unfused fallback support
- [x] **2.6** Write zero-GPU shard-by-shard BF16 surgical slicer (`scripts/prune_qwen4.py`)
- [x] **2.7** Write Track B PQEP depth-drift & critical-casualty analyzer (`scripts/analyze_pqep.py`)
- [x] **2.8** Run local dry-run verification suite (`scripts/dry_run_verify.py` — 4/4 tests passing)

## Stage 3 — Colab Profiling: Track A Ground Truth + Track B PQEP Drift *(~25–60 Colab Credits)*
- [x] **3.1** Write expert heatmap, domain specialization, convergence & depth-drift visualizer (`scripts/plot_heatmaps.py`)
- [x] **3.2** Build turnkey resumable Colab notebook (`notebooks/stage3_colab_profiling.ipynb`) with Google Drive persistence & `--resume` checkpointing
- [x] **3.3** *(On Colab CPU — 0 GPU credits)* Generate high-scale blended **Option A + Option B** deduplicated calibration set (`coding_calib_blend_24576.jsonl`, `sha256:b379e60bcaab9423`, ~30.25M est. tokens, 12,328 duplicates removed) and save to Google Drive (`/content/drive/MyDrive/qwen-coding-model/calibration/`)
- [x] **3.4** *(On Colab A100-40GB — ~8 min)* Ran 64-sample sequential FP8 smoke test on `Qwen/Qwen4-35B-A3B-FP8` (`transformers 5.27.1`, `missing=0 / unexpected=0` across all 40 layers + 20.48 GB CPU FP8 PLE cache, `NaN/Inf=0`, 292/10,240 dead slots, installed `flash-linear-attention 0.6.2`)
- [x] **3.5** **Track A (Ground Truth):** Ran full **24,576-sample** blended FP8 REAP profiling on `Qwen/Qwen4-35B-A3B-FP8` via 14-layer GPU Super-Blocks (`30.91 GB` peak VRAM, `2.22 seq/s`, `0` NaN/Inf, `1 / 10,240` dead slots, final convergence **Top-50% = 99.81% / Top-75% = 99.84% / Spearman = 0.99986**) → saved `results/saliency_qwen4_fp8.json` + 8 archived milestones on Drive
- [x] **3.6** **Track B (PQEP Reality Check #1 & #2):** Ran exact sample-matched (`4,096` samples, resumable up to `24,576`) low-bit profiling across **`sim4bit`** (`ρ=0.9981`, `0.00%` casualties), **`sim2bit`** (`ρ=0.6199`, `18.40%` casualties @ 50%, Deep `26.56%`), and **`sim1.5bit`** BitNet absmean ternary (`ρ=0.7811`, `1.56%` casualties @ 25%) → saved all saliency JSONs on Drive
- [x] **3.7** Ran `scripts/triangulate_reap.py`, `scripts/analyze_pqep.py` (all 3 precisions vs. matched `at_4096.json`), and `scripts/plot_heatmaps.py` → generated Option A vs. Option B 3-Tier Consensus Triangulation report (`86.9%` Core Keep @ 50%, `93.9%` @ 25%), all 3 PQEP depth-drift reports + per-layer CSVs, and all 4 publication figures (`reap_saliency_heatmap.png`, `domain_specialization.png`, `calibration_convergence.png`, `pqep_depth_drift.png`)
- [x] **3.8** Logged full Stage 3 findings, engineering breakthroughs, and results tables in `docs/journal.md` and saved permanent notebook backup to Google Drive (`notebooks/stage3_colab_profiling.ipynb`)

## Stage 4 — Surgical Pruning, GGUF Export & Iso-VRAM Benchmarking *(~100–250 Colab Credits)*
- [x] **4.1** Built Stage 4 Colab slicing + `llama.cpp` GGUF conversion notebook (`notebooks/stage4_prune_and_gguf.ipynb`), upgraded `scripts/prune_qwen4.py` with HF single-shard streaming (`--repo-id`, `--delete-cache-shard`, `--resume`, `tokenizer-compat` promotion), and created `scripts/eval_iso_vram.py` (coding smoke + EvalPlus + Iso-VRAM aggregator)
- [x] **4.2** **Track A Pruning Frontier:** Surgically slice original BF16 `Qwen/Qwen4-35B-A3B` (strip vision + MTP) at multiple ratios:
  - [x] `25% pruned` (192 experts — `Qwen4-35B-A3B-Coding-REAP25`, `Q4_K_M`/`Q5_K_M`/`Q6_K` in `brijksharma/Qwen4-35B-A3B-Coding-REAP25-GGUF`)
  - [x] `40% pruned` (154 experts — `Qwen4-35B-A3B-Coding-REAP40`, `Q4_K_M`/`Q5_K_M`/`Q6_K`/`Q8_0` in `brijksharma/Qwen4-35B-A3B-Coding-REAP40-GGUF`)
  - [x] `50% pruned` (128 experts — `Qwen4-35B-A3B-Coding-REAP50`, `Q4_K_M`/`Q5_K_M`/`Q6_K`/`Q8_0` in `brijksharma/Qwen4-35B-A3B-Coding-REAP50-GGUF`)
  - [ ] *(Optional)* `60% pruned` (102 experts)
- [x] **4.3** **Track B Progressive PQEP Test:** Ran 2-step progressive loop (`sim1.5bit` conservative 25% cut → reload 192 experts at `sim4bit`, 4,096 samples, `Top-50% = 99.25%`, `Spearman = 0.99899`) → **cut critical casualties `10.5×` (`18.40% → 1.76%`)** & recovered **`94.4%`** Top-50% FP8 agreement → sliced BF16 `PQEP50`, quantized `Q5_K_M` (`27.64 GB`), and published to [`brijksharma/Qwen4-35B-A3B-Coding-PQEP50-GGUF`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-GGUF)
- [x] **4.4** Converted complete Track A pruning frontier (`REAP25`, `REAP40`, `REAP50` — **11 GGUFs, `387.58 GB` total**) from original unquantized BF16 via upstream `llama.cpp` (`qwen4exp.py`, patched with `fdatasync + POSIX_FADV_DONTNEED` streaming PLE flush) and published to dedicated per-tier repos ([`REAP50`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP50-GGUF), [`REAP40`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP40-GGUF), [`REAP25`](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-REAP25-GGUF))
- [x] **4.5** Run **Trustworthy Standard + Real-World Iso-VRAM Coding Benchmarks** *(7 contenders complete!)*:
  - [x] **16 GB & 24 GB EvalPlus Showdown (`HumanEval+` & `MBPP+` + Smoke + Token Consumption):** Completed all 4 baseline/REAP50 contenders on L4 (`REAP50-Q5_K_M` beat `UD-IQ2_XS` on `MBPP+` `70.6%` vs `67.7%`, `+27%` tok/s, `-23%` tokens; `REAP50-Q8_0` tied `UD-Q3_K_XL` on `HumanEval` `91.5%` w/ zero healing — see `results/iso_vram_showdown.md`)
  - [x] **Pruning Cliff Showdown (24 GB tier):** Benchmarked `REAP25-Q5_K_M` (**`92.1%` HE / `73.5%` MBPP+ #1 overall! / `21/23` BIM in 7.2m** — beats `UD-Q3_K_XL`!) & `REAP40-Q6_K` (`17.42 GiB`, **`91.5%` HE / `73.0%` MBPP+** with `-31%` fewer MBPP tokens, `17/23` BIM)
  - [ ] *(Optional extra suites)* `LiveCodeBench`, `BigCodeBench`, `BFCL`
  - [x] **Real-world end-to-end agentic build:** [`local-llm-bim-coding-benchmark`](https://github.com/aldovinojr-star/local-llm-bim-coding-benchmark) across all 6 Track A contenders @ `128K` context, thinking ON (`REAP25-Q5_K_M` **`21/23`** in 7.2m; `REAP50-Q5_K_M` **`20/23`** + `README.md`; `REAP50-Q8_0` `19/23`; `REAP40-Q6_K` `17/23`) + **128K → 1M Long-Context VRAM Probe** (`REAP50-Q5_K_M` fits **1M context in `21.99 GiB`**, while `UD-Q3_K_XL` OOMs at 512K!)
  - [x] **PQEP showdown:** Progressive `PQEP50-Q5_K_M` (`13.09 GiB`) **beat 1-shot FP8 `REAP50-Q5_K_M` across ALL 4 EvalPlus metrics** (`90.2%` vs `87.8%` HE, `85.4%` vs `84.8%` HE+, `84.9%` vs `83.9%` MBPP, **`72.0%` vs `70.6%` MBPP+** — and **`+4.3%`** over `UD-IQ2_XS` `67.7%` with `-29.5%` fewer tokens!)
- [x] **4.6** Logged full 7-contender benchmark tables, `0% → 25% → 40% → 50%` pruning cliff curve & Track B Progressive `PQEP50` breakthrough in `docs/journal.md` and `results/iso_vram_showdown.md`

## Stage 5 — Optional Healing & Community Release *(Remaining Credits)*
- [x] **5.1** *(Superseded & upgraded into **Stage 6** below)* Originally scoped as a lightweight A100 LoRA healing pass — expanded into full Pure-BF16 `PQEP50-v2` healing + 3D MoE LoRA + unfrozen routers + execution-verified "Verify & Correct" RFT/DPO + coding `imatrix` on G4 96GB
- [x] **5.2** Published clean Hugging Face Model Cards across all 4 dedicated repos (`REAP50`, `REAP40`, `REAP25`, `PQEP50`) with exact VRAM tables, PLE CPU-offload instructions, HF sidebar explanation, and full 7-contender results
- [x] **5.3** Uploaded winning coding-specialized GGUFs (12 GGUFs across 4 dedicated repos; next quant pass in `stage4_prune_and_gguf.ipynb` ready with `--tensor-type per_layer_token_embd=q4_0` for exact `11.52 GB` PLE) + raw `40×256` saliency & PQEP dataset ([`brijksharma/Qwen4-35B-A3B-Coding-REAP-Saliency`](https://huggingface.co/datasets/brijksharma/Qwen4-35B-A3B-Coding-REAP-Saliency)) to Hugging Face Hub
- [x] **5.4** Published public GitHub repository ([`kishorsharma/qwen-coding-model`](https://github.com/kishorsharma/qwen-coding-model)), complete lab `docs/journal.md`, and ready-to-post community writeup (`docs/community_writeup.md`)

---

## Stage 6 — `PQEP50-v2`: Pure-BF16 Healing, Execution-Verified "Verify & Correct" Dataset & Imatrix Release
> Full design spec: [`docs/v2_healing_plan.md`](docs/v2_healing_plan.md). Target base: **`PQEP50`** (`128` experts, `18.92B` GPU backbone = `37.8 GB` BF16; `20.48B` PLE frozen in CPU FP8 RAM).

- [x] **6.0** *(Colab CPU — 0 GPU credits, ~5 sec)* **v1 HF Cross-Link:** Added `PQEP50`, raw saliency dataset, and GitHub repo links across all 5 existing Hugging Face cards (`REAP50`, `REAP40`, `REAP25`, `PQEP50`, `REAP-Saliency`)
- [x] **6.1** *(Colab CPU — 0 GPU credits, finished in 73.1s 8-core build + 17.7s 8-core full validation)* **Strict Coding-Only Frontier Mix (`sft_curated` v3: `25,736` rows, `125,956` turns, `108.95M` est. tokens across 12 frontier repos / 17 teachers):**
  - [x] Audited & integrated 12 frontier repos (`Qwen4-Max xhigh` + `Hy4-Flash high` test-verified OpenCode, `Nebius SWE-rebench` resolved=1 Opus 5/GPT-5.6 Sol, `Claude Opus 5.5`, `GPT-5.6 Sol Codex`, `GPT-5.6 Luna`, `DeepSeek-V4.1-Flash` Agentic SWE + Nemotron Competitive Coding, `Qwen4-35B-A3B` on-policy anchor, `Fable-5/5.1`, and rebalanced `r0b0tlab`; dropped `OpenThoughts3`, broken `Fable-5.1 10k`, and `90,140` non-coding Luna rows)
  - [x] Built & ran 8-core [`scripts/build_v2_coding_dataset.py`](scripts/build_v2_coding_dataset.py): stripped `258,255 / 283,991` (`90.9%`) raw rows → **`24,967` train + `769` val** (`67.4%` thinking / `32.6%` non-thinking; **`9,567` upstream execution-verified**; `0` non-coding tools; **`25,736/25,736` 100% pass** on Qwen4 `chat_template.jinja`)
  - [x] Spot-checked all frontier slices & published v3 Zstd Parquet + `curation_stats.json` to Google Drive + Hugging Face ([`brijksharma/Qwen4-Coding-Verified-Dataset`](https://huggingface.co/datasets/brijksharma/Qwen4-Coding-Verified-Dataset)) and saved [`results/v2_curation_stats.json`](results/v2_curation_stats.json)
- [x] **6.2** *(Colab **G4 96GB**, 5.99 hrs, `41.58M` tokens)* **Round 1 Pure-BF16 LoRA Healing SFT on `PQEP50`:**
  - [x] Kept `20.48B` PLE 100% frozen in native BF16 CPU RAM (`0 GB` VRAM, `36.25 GiB` post-load / `56.87 GiB` peak VRAM); pre-tokenized all `24,967` rows across 48 CPU cores (`13.5s`)
  - [x] Passed 10-step smoke check (`val_loss 0.6189 → 0.6132`), then upgraded MoE LoRA to Blackwell `torch._grouped_mm` (`6.1×` faster, `0.0` grad diff) + masked chunked `lm_head` CE (`-30 GiB` VRAM, `~1,950 tok/s`)
  - [x] Completed `400/400` Pure-BF16 steps (`r=32` 250 Linear LoRA + `r=16` 80 3D MoE LoRA + 40 unfrozen `mlp.gate` routers = `510.20M` params, cosine LR `1.5e-5`): **monotonic held-out `val_loss` drop `0.6183 (ppl 1.86) → 0.5555 (step 100) → 0.5411 (step 200) → 0.5375 (step 300) → 0.5368 (ppl 1.71, step 400, -13.2%)`**, saved all checkpoints + `final/` to Drive
- [x] **6.3** *(Colab **G4 96GB**, ~2.2 hrs)* **Rigorous "Verify & Correct" Loop + Saved Refined Dataset + Round 2 RFT & DPO:**
  - [x] Merged Round-1 `PQEP50-SFT` BF16 → `Q5_K_M` (`25.08 GB`, `q4_0`-PLE) and ran batched `llama-server --parallel 16` (`-c 131072`, `~800 tok/s`, `0` truncations) across **`2,000` strictly unseen, double-decontaminated medium & hard `KodCode-V1` tasks**
  - [x] Auto-verified every output across 48 CPU cores (`/dev/shm` isolated sandbox) with 2 real-traceback repair turns: **Turn 0 `1,074/2,000` (`53.7%`) → Turn 1 `+403` (`73.9%`) → Turn 2 `+143` = `1,620/2,000` (`81.0%`, `+27.3%` jump!)**
  - [x] Published `verified_rft` (**`1,620` rows**, `12.14 MB`) + `verify_correct_pairs` (**`546` pairs**, `14.52 MB`: `270` anti-overthinking `EmptyCode` fixes + `160` `AssertionError` fixes + `116` API/import/syntax/runtime fixes) to **`brijksharma/Qwen4-Coding-Verified-Dataset`** on Hugging Face Hub
  - [x] Completed **Round 2 Pure-BF16 DPO + RPO** (`35/35` steps, `LR = 3e-6`, `beta = 0.1`, `rpo_alpha = 0.1` on all `546` verified repair pairs; `loss 0.7695 → 0.16–0.30`, `margin -0.059 → +2.9–5.2`, `pref_acc 37.5% → 93.8–100%`) → saved `final_dpo/` on Google Drive
- [x] **6.4** *(Colab **G4 96GB**, ~1.2 hrs)* **Lossless BF16 Merge, Coding Imatrix + `q4_0`-PLE GGUF Export & Held-Out EvalPlus (`PQEP50-v2`):**
  - [x] Merged Round-2 DPO + LoRA + router deltas in FP32→BF16 → converted BF16 GGUF (`--no-mtp`) → generated 632-tensor coding **`imatrix`** (`pqep50_v2_imatrix.dat`, `192 MB`) → quantized all 4 tiers (`Q4_K_M` `22 GiB`, `Q5_K_M` `24 GiB`, `Q6_K` `26 GiB`, `Q8_0` `30 GiB`) with `--tensor-type per_layer_token_embd=q4_0 --tensor-type ple_conv1d=bf16` (**0 fallbacks!**)
  - [x] Ran held-out **EvalPlus (`550` tasks)** via [`scripts/run_stage64_eval.py`](scripts/run_stage64_eval.py): **Smoke `8/8` (`98.0 tok/s`)**, **`HumanEval 92.7%` (+2.5%)**, **`HumanEval+ 87.8%` (+2.4%)**, **`MBPP 85.2%` (+0.3%)**, **`MBPP+ 72.8%` (+0.8%, `+5.1%` over `UD-IQ2_XS`!)**, while slashing output tokens **`-56.4%` (HE)** & **`-60.1%` (MBPP)**!
  - [x] Published all 4 GGUFs + `pqep50_v2_imatrix.dat` + updated Model Card to [**`brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v2-GGUF`**](https://huggingface.co/brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v2-GGUF) and updated 3-split HF Viewer Dataset Card on [**`brijksharma/Qwen4-Coding-Verified-Dataset`**](https://huggingface.co/datasets/brijksharma/Qwen4-Coding-Verified-Dataset)
- [x] **6.5** *(COMPLETE — Strict Linear Plan Steps 1–3: Failure-Driven "Hard-380" STaR Cure & Go/No-Go Gate -> **`PQEP50-v3` WON!**)*
  - [x] Diagnostic re-run of `380` unsolved Stage 6.3b tasks on **DPO-healed `PQEP50-v2`** (`--max-tokens 6144`, 1 repair turn): cured **`112 / 380` (`29.5%`)** (`52` first-try + `60` Turn-1 repairs), lifting cumulative 2,000-task unseen `KodCode` pass rate from **`81.0% → 86.6%` (`1,732 / 2,000`)**
  - [x] **Step 1 (STaR Cure):** Matched `268/268` `KodCode-V1` verified reference solutions, ran Pass A + Pass B concise STaR rationalization on `PQEP50-v2-Q5_K_M`, 100% sandbox-verified **`+134` newly passing tasks** (`10` unassisted + `124` STaR-cured: `53` `EmptyCode`, `38` `AssertionError`, `16` timeouts, `17` runtime/import), combined with `60` Hard-380 self-repairs = **`184` verified pairs**, and published **`hard_380_cured`** split to `brijksharma/Qwen4-Coding-Verified-Dataset`
  - [x] **Step 2 (Round-3 Pure-BF16 Micro-DPO + `/dev/shm` RAM-Disk Merge):** Overlapped CPU BF16 re-slicing (`11.2 min`, `0%` GPU), trained gentle Round-3 Pure-BF16 micro-DPO/RPO (`11/11` steps, `LR=1.5e-6`, `rpo_alpha=0.25`, `loss 0.9995 → 0.356–0.432`, `margin -0.295 → +1.57–2.14`, `pref_acc 31.2% → 87.5–93.8%`), merged `73.4 GiB` in `/dev/shm` RAM-disk, and built `PQEP50-v3-Q5_K_M.gguf` (`25.08 GB`, `q4_0`-PLE + coding `imatrix`)
  - [x] **Step 3 (EvalPlus Go/No-Go Gate — PASSED `4 / 4` GREEN!):** `PQEP50-v3-Q5_K_M` (`13.1 GiB`, `177.9 tok/s` Smoke `8/8`) beat `PQEP50-v2` on ALL 4 metrics (**`HumanEval 93.9%` #1 overall (+1.2% vs v2 / +3.7% vs v1)**, **`HumanEval+ 89.6%` #1 overall (+1.8% vs v2 / +4.2% vs v1)**, **`MBPP 85.4%` (+0.2%)**, **`MBPP+ 73.3%` (+0.5%, tied 24 GB Unpruned `UD-Q3_K_XL` & `+5.6%` over `UD-IQ2_XS`!)**, `-58.2%` to `-60.7%` fewer tokens!) → exporting `Q4_K_M`/`Q6_K`/`Q8_0` & uploading **`brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF`** *(finishing ~4:00 PM IST)*
- [ ] **6.6** *(Steps 4–5 — Full 5-Suite Publication Benchmark ONCE on Locked Winner `PQEP50-v3-Q5_K_M` + Iso-Precision `UD-Q5_K_XL` Ceiling + Final Docs & G4 Disconnect)*
  - [x] **EvalPlus (`PQEP50-v3-Q5_K_M`):** **`HumanEval 93.9%` / `HumanEval+ 89.6%` / `MBPP 85.4%` / `MBPP+ 73.3%`**
  - [ ] **Step 4a — 23-Check 128K BIM (`local-llm-bim-coding-benchmark`):** Autonomous multi-file software engineering at 128K context with Thinking ON
  - [ ] **Step 4b — BigCodeBench (`Hard` v0.1.4, `148` tasks):** Real-world multi-library Python engineering tasks
  - [ ] **Step 4c — LiveCodeBench (`test6`, post-cutoff competitive programming):** Contamination-free algorithmic reasoning
  - [ ] **Step 4d — BFCL (`v3` AST tool-use):** Function-calling accuracy (`simple`, `multiple`, `parallel`, `parallel_multiple`, `irrelevance`)
  - [ ] **Step 4e — Iso-Precision Ceiling (`unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_XL` EvalPlus, overlapped on port `18082`):** Exact `Q5` vs. `Q5` (`256` experts vs. our `128`-expert `PQEP50-v3`) comparison!
  - [ ] **Step 5 — Final Release Packaging:** Stamp complete 5-suite leaderboard into HF Model Card, HF Dataset Card (adding `hard_380_cured` split YAML), `results/iso_vram_showdown.md`, `README.md`, `docs/journal.md`, and `TODO.md` → push to GitHub → **disconnect G4**
