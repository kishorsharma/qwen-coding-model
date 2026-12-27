# Stage 6 Blueprint — `PQEP50-v2` Pure-BF16 Healing, Execution-Verified "Verify & Correct" Dataset & Imatrix Release

## Goal
Heal our winning 16 GB 2-step pruned model (**`PQEP50`**, `128` experts, `18.92B` GPU backbone, currently `90.2%` HumanEval / `85.4%` HumanEval+ / `84.9%` MBPP / `72.0%` MBPP+ with zero fine-tuning) via **pure-BF16 LoRA SFT + Execution-Verified "Verify & Correct" RFT/DPO**, while producing a clean, reusable, execution-verified coding dataset on Hugging Face Hub.

---

## Stage-by-Stage Execution & Compute Plan

### Stage 6.0 — v1 HF Cross-Link *(Colab CPU — 0 GPU credits, ~5 sec)*
- Add `PQEP50`, raw `40×256` saliency dataset (`brijksharma/Qwen4-35B-A3B-Coding-REAP-Saliency`), and GitHub repo (`https://github.com/kishorsharma/qwen-coding-model`) links across all 5 existing HF cards.

### Stage 6.1 — Strict Coding-Only Dataset Filtering & Curation *(Colab CPU — 0 GPU credits, ~45–60 min)*
Before any training begins, every source dataset is strictly filtered for high-value coding data:

| Source | Target Share | Rows | Filtering Rules |
| :--- | :---: | :---: | :--- |
| `DSFFGFG456/fable-5-coding-and-debugging-traces` | ~50% | ~10K–12K | Coding, debugging, refactoring, tool invocation & error recovery traces; convert tool calls strictly to native Qwen4 `<tool_call>` / `<think>` format; drop truncated or failed sessions. |
| `r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation` | ~30% | ~6K–8K | Streamed (never download all 22.9M rows); strictly filtered to **English coding + SWE + tool-use**; cap verbosity; normalize `<think>` tags. |
| Clean Qwen4 Coding Anchor | ~20% | ~4K–5K | Native Qwen4 coding distribution (including ~25–30% non-thinking direct-code pairs) to prevent catastrophic forgetting of EvalPlus / non-thinking sharpness. |
| `open-thoughts/OpenThoughts3-1.2M` | **0% (Dropped)** | 0 | Distilled mostly from weaker `QwQ-32B` (and 70% math) — excluded to prevent capability regression and overthinking bloat. |

**Mandatory Quality & Integrity Gates (`scripts/build_v2_coding_dataset.py`):**
1. **Executable Pre-Checks:** Validate standalone Python blocks via `ast.parse()` and tool-call arguments via `json.loads()`; drop broken final answers.
2. **Deduplication & Verbosity Cap:** Exact + near-duplicate prompt dedup; drop runaway `<think>` traces (`> 6K–8K` tokens on simple prompts).
3. **Zero-Leakage Decontamination:** Exact + 13-gram overlap filter against `HumanEval`, `HumanEval+`, `MBPP`, `MBPP+`, `BIM PROMPT.md`, and `LiveCodeBench`.
4. **Human Spot-Check:** Inspect random formatted samples before spending any GPU credits, then persist as the `sft_curated` split of `brijksharma/Qwen4-Coding-Verified-Dataset`.

### Stage 6.2 — Round 1 Pure-BF16 Healing LoRA SFT *(Colab G4 96GB or H100 80GB, ~2.5–4 hrs)*
- **Memory layout:** Full unquantized **BF16 `PQEP50` GPU backbone (`37.8 GB`)** + **frozen CPU FP8 PLE (`20.48 GB` System RAM, `0 GB` VRAM)** → ~55–65 GB peak VRAM on **G4 (96 GB)** or **H100 (80 GB)** with **zero 4-bit QLoRA approximation**.
- **Trainable targets:** BF16 LoRA (`r=32, α=64`) on Attention/DeltaNet + Shared Expert + Routed Experts + **unfrozen MoE router gates (`mlp.gate`, 21M params)** to directly heal post-pruning routing shift.
- **Training hygiene:** Assistant-only loss masking (user prompts & tool stdout masked), cosine LR `1.5e-5`, 5% warmup, 1–2 epochs, 10-step smoke check first, eval checkpoints every 250 steps.

### Stage 6.3 — Rigorous "Verify & Correct" Loop + Saved Refined Dataset + Round 2 RFT & DPO *(Colab G4 96GB or H100 80GB, ~2.5–3 hrs)*
1. **Batched Sandbox Generation:** Run Round-1 `PQEP50-SFT` (`llama-server --parallel 8`) on **2,000–3,000 non-benchmark unit-tested coding/debugging tasks** inside a real Python/`pytest` + JSON-schema sandbox (**strictly disjoint** from HumanEval/MBPP/BIM/LiveCodeBench).
2. **Automatic Execution Verification:** Run real test suites on every generated output.
3. **Traceback-Driven Verified Repair:** For every failing task, feed the real pytest/traceback error back to produce a **100%-passing verified correction** (self-correction or unpruned `Qwen4-35B-A3B` teacher). Only solutions that pass 100% of unit tests are accepted.
4. **Publish Refined Dataset (`brijksharma/Qwen4-Coding-Verified-Dataset`):**
   - `sft_curated` — Stage 6.1 filtered, syntax-checked, decontaminated Qwen4-format trajectories.
   - `verified_rft` — 100% test-passing coding solutions from the sandbox.
   - `verify_correct_pairs` — `(prompt, tests, rejected_attempt, execution_feedback, chosen_verified_solution, repair_trajectory)`.
5. **Round 2 RFT + DPO (`LR = 5e-6`):** Short pass teaching the model both multi-turn traceback repair (RFT) and preference for verified passing code over its own failures (DPO).

### Stage 6.4 — Lossless Merge, Imatrix + `q4_0`-PLE Export & Held-Out Eval *(CPU → L4 24GB, ~1.5–2 hrs)*
- Merge BF16 LoRA + unfrozen router weights directly into original BF16 `PQEP50` → convert to BF16 GGUF → build coding **imatrix** → quantize `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0` with **`--tensor-type per_layer_token_embd=q4_0`** (exact `11.52 GB` PLE, zero fallback → `~24.5 GB` `Q5_K_M`, `~30.6 GB` `Q8_0`).
- Benchmark apples-to-apples on **L4 24GB**: **Zero-Shot `PQEP50` → Round 1 SFT → Round 2 Verify-Correct + Imatrix** across held-out **EvalPlus (`HumanEval+`, `MBPP+`), 23-check 128K BIM, and `LiveCodeBench`**.
- Publish **`brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v2-GGUF`**, log full findings in `docs/journal.md`, and push to GitHub.
