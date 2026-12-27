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
- [ ] **5.1** *(Optional)* Lightweight LoRA / logit-distillation healing pass (~3–5 hrs A100) — deferred since zero-shot `REAP25-Q5_K_M` already beat `UD-Q3_K_XL` at 24 GB and `PQEP50-Q5_K_M` beat `UD-IQ2_XS` by `+4.3%` on `MBPP+` at 16 GB
- [x] **5.2** Published clean Hugging Face Model Cards across all 4 dedicated repos (`REAP50`, `REAP40`, `REAP25`, `PQEP50`) with exact VRAM tables, PLE CPU-offload instructions, HF sidebar explanation, and full 7-contender results
- [x] **5.3** Uploaded winning coding-specialized GGUFs (12 GGUFs across 4 dedicated repos; next quant pass in `stage4_prune_and_gguf.ipynb` ready with `--tensor-type per_layer_token_embd=q4_0` for exact `11.52 GB` PLE) + raw `40×256` saliency & PQEP dataset ([`brijksharma/Qwen4-35B-A3B-Coding-REAP-Saliency`](https://huggingface.co/datasets/brijksharma/Qwen4-35B-A3B-Coding-REAP-Saliency)) to Hugging Face Hub
- [x] **5.4** Published public GitHub repository ([`kishorsharma/qwen-coding-model`](https://github.com/kishorsharma/qwen-coding-model)), complete lab `docs/journal.md`, and ready-to-post community writeup (`docs/community_writeup.md`)

---

## Stage 6 — `PQEP50-v2`: Pure-BF16 Healing, Execution-Verified "Verify & Correct" Dataset & Imatrix Release
> Full design spec: [`docs/v2_healing_plan.md`](docs/v2_healing_plan.md). Target base: **`PQEP50`** (`128` experts, `18.92B` GPU backbone = `37.8 GB` BF16; `20.48B` PLE frozen in CPU FP8 RAM).

- [x] **6.0** *(Colab CPU — 0 GPU credits, ~5 sec)* **v1 HF Cross-Link:** Added `PQEP50`, raw saliency dataset, and GitHub repo links across all 5 existing Hugging Face cards (`REAP50`, `REAP40`, `REAP25`, `PQEP50`, `REAP-Saliency`)
- [x] **6.1** *(Colab CPU — 0 GPU credits, finished in 33.4s 8-core build + 5.4s 8-core full validation)* **Strict Coding-Only Frontier Mix (`sft_curated` v2: `24,449` rows, `68,723` turns, `55.45M` est. tokens across 9 frontier teachers):**
  - [x] Inspected live schemas of 8 frontier datasets (`Opus 5.5`, `Fable 5.1`, `GPT-5.6 Sol Codex`, `DeepSeek-V4.1-Flash`, `Qwen4-35B-A3B` on-policy, `Fable-5`, `r0b0tlab`; dropped `OpenThoughts3-1.2M` and skipped corrupted `Fable-5.1 10k` with `76K` `unknown_tool` errors + `4,980` internal seed-authoring prompts)
  - [x] Built & ran 8-core [`scripts/build_v2_coding_dataset.py`](scripts/build_v2_coding_dataset.py): stripped `113,682 / 138,131` (`82.3%`) raw rows (`69,599` non-coding, `26,575` prefix steps, `4,984` seed-authoring meta-prompts, `3,001` non-dev/fictional tools, `450` benchmark + 13-gram leaks, `327` bad Python ASTs) → **`23,716` train + `733` val** (`63.2%` thinking / `36.8%` non-thinking; `6,557` upstream verified; `0` non-coding tools; **`24,449/24,449` 100% pass** on Qwen4 `chat_template.jinja`)
  - [x] Spot-checked all frontier slices & published v2 Zstd Parquet + `curation_stats.json` to Google Drive + Hugging Face ([`brijksharma/Qwen4-Coding-Verified-Dataset`](https://huggingface.co/datasets/brijksharma/Qwen4-Coding-Verified-Dataset)) and saved [`results/v2_curation_stats.json`](results/v2_curation_stats.json)
- [ ] **6.2** *(Colab **G4 96GB** or **H100 80GB**, ~2.5–4 hrs)* **Round 1 Pure-BF16 LoRA Healing SFT on `PQEP50`:**
  - [ ] Keep `20.48B` PLE 100% frozen in CPU FP8 RAM (`0 GB` VRAM); pre-tokenize & sequence-pack in parallel (`num_proc=os.cpu_count()`, `dataloader_num_workers=os.cpu_count()`)
  - [ ] Run 10-step smoke verification (VRAM, gradients, assistant-only loss masking) before full launch
  - [ ] Train BF16 LoRA (`r=32, α=64`) on Attention/DeltaNet + Shared Expert + Routed Experts + **unfrozen MoE router gates (`mlp.gate`, 21M params)**, cosine LR `1.5e-5`, 1–2 epochs, eval checkpoints every 250 steps
- [ ] **6.3** *(Colab **G4 96GB** or **H100 80GB**, ~2.5–3 hrs)* **Rigorous "Verify & Correct" Loop + Saved Refined Dataset + Round 2 RFT & DPO:**
  - [ ] Generate outputs from Round-1 `PQEP50-SFT` on **2,000–3,000 held-out non-benchmark unit-tested coding/debugging tasks** using batched `llama-server --parallel 8`
  - [ ] Auto-verify every output in parallel across all CPU cores (`ProcessPoolExecutor(max_workers=os.cpu_count())`) in a real Python/`pytest` + JSON-schema sandbox; feed exact tracebacks/test failures back on failed tasks to generate **100%-passing verified repairs**
  - [ ] Save & publish `verified_rft` + `verify_correct_pairs` `(prompt, tests, rejected_attempt, execution_feedback, chosen_verified_solution, repair_trajectory)` to **`brijksharma/Qwen4-Coding-Verified-Dataset`** on Hugging Face Hub
  - [ ] Run short **Round 2 RFT + DPO** pass (`LR = 5e-6`) on verified repair pairs & multi-turn traceback traces
- [ ] **6.4** *(Colab CPU → **L4 24GB**, ~1.5–2 hrs)* **Lossless BF16 Merge, Imatrix + `q4_0`-PLE GGUF Export & Clean Held-Out Eval:**
  - [ ] Merge LoRA + router deltas cleanly into original BF16 `PQEP50` → convert to BF16 GGUF → generate coding **imatrix** → quantize `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0` with **`--tensor-type per_layer_token_embd=q4_0`** (exact `11.52 GB` PLE, zero fallback)
  - [ ] Run held-out **EvalPlus (`HumanEval+`, `MBPP+`) + 23-check 128K BIM + `LiveCodeBench`** comparing **Zero-Shot `PQEP50` → Round 1 SFT → Round 2 Verify-Correct + Imatrix**
  - [ ] Publish **`brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v2-GGUF`**, log full Stage 6 results in `docs/journal.md`, and push to GitHub
