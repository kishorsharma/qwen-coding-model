# Stage 1 — Exact Architecture & VRAM Breakdown of `Qwen/Qwen4-35B-A3B`

> Generated directly from the official Hugging Face safetensors headers (`scripts/inspect_architecture.py`) — **0 GPU credits used, 0 weight bytes downloaded.**

## 1. High-Level Architecture Summary

- **Architecture:** `Qwen4MoeForConditionalGeneration` (`language_model_only` flag supported in `config.json`)
- **Total Stored Parameters (BF16):** `56,823,261,843` (**56.82B**, **105.84 GB**)
- **Official FP8 Checkpoint (`Qwen/Qwen4-35B-A3B-FP8`):** **56.04 GB** (BF16: 3.33B, I64: 0.00B, F8_E4M3: 53.50B)
- **Decoder Layers:** `40` (30 Linear/Gated DeltaNet + 10 Full Sparse Attention)
- **MoE Geometry:** `256` routed experts/layer, `8` active/token, `hidden_size=2048`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`
- **PLE / Engram N-Gram Table:** `ple_layer_ids=[2]`, `ngram_size=3`, `heads_per_ngram=8`, `split_ngram_parts=128`
- **Native Context Window:** `1,048,576` tokens (1M)

## 2. Exact Component Breakdown (Where Do the 105.8 GiB Live?)

| Component | Tensors | Parameters | % of Total | BF16 Size (GiB) |
| :--- | ---: | ---: | ---: | ---: |
| Routed MoE Experts (256 × 40 layers) — PRUNABLE | 80 | 32.212B | 56.69% | 60.00 GB |
| PLE / Engram N-Gram Lookup Tables (Layer 2, CPU/SSD offloadable) | 128 | 20.480B | 36.04% | 38.15 GB |
| Token Embeddings + LM Head (vocab 248,320) | 2 | 1.017B | 1.79% | 1.89 GB |
| Linear Attention / Gated DeltaNet (30 layers) | 270 | 1.012B | 1.78% | 1.88 GB |
| MTP Speculative Head — Routed Experts (Optional/Prunable) | 2 | 805.31M | 1.42% | 1.50 GB |
| Vision Encoder + Merger (27 blocks) — STRIPPABLE | 333 | 446.57M | 0.79% | 0.83 GB |
| RMSNorms & Hyper-Connections | 323 | 343.02M | 0.60% | 0.64 GB |
| Full Sparse Attention + Indexer (10 layers) | 90 | 285.74M | 0.50% | 0.53 GB |
| Shared Experts (40 layers, always active) | 160 | 125.91M | 0.22% | 0.23 GB |
| MTP Speculative Head — Attention & Norms (Optional) | 29 | 53.32M | 0.09% | 0.10 GB |
| PLE Key/Value Projections & Conv1D (Layer 2) | 9 | 21.03M | 0.04% | 0.04 GB |
| MoE Router Gates (40 layers) | 40 | 20.97M | 0.04% | 0.04 GB |
| **TOTAL** | **1466** | **56.823B** | **100.00%** | **105.84 GB** |

### Key Takeaways From the Exact Numbers

1. **Routed Experts dominate the GPU-resident backbone:** Out of the **35.038B** text-only transformer backbone (excluding offloaded PLE, Vision, and MTP), **32.212B (91.9%)** is pure routed experts!
2. **Vision + MTP are free savings for text-only coding:** Dropping the vision encoder (**446.57M**) and optional MTP head (**858.62M**) immediately removes **1.305B** parameters (**2.43 GB** in BF16) with zero impact on text coding quality.
3. **PLE / Engram N-Gram table is huge (20.480B / 38.15 GB BF16),** but lives in a single lookup layer and is designed to stay offloaded in CPU RAM / SSD — so pruning routed experts directly shrinks **VRAM**!
4. **Routed experts are fused 3D tensors** (`gate_up_proj` and `down_proj`), making surgical slicing extraordinarily clean: just 3 tensor slices per layer (`gate_up_proj`, `down_proj`, `gate.weight`).

## 3. Key Tensor Shapes Verified From Shard Headers

| Tensor Name | Dtype | Exact Shape | Size (BF16) |
| :--- | :--- | :--- | ---: |
| `model.language_model.layers.0.mlp.experts.gate_up_proj` | `BF16` | `[256, 1024, 2048]` | 1.00 GB |
| `model.language_model.layers.0.mlp.experts.down_proj` | `BF16` | `[256, 2048, 512]` | 0.50 GB |
| `model.language_model.layers.0.mlp.gate.weight` | `BF16` | `[256, 2048]` | 0.00 GB |
| `model.language_model.layers.0.mlp.shared_expert.gate_proj.weight` | `BF16` | `[512, 2048]` | 0.00 GB |
| `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight` | `BF16` | `[1250028, 128]` | 0.30 GB |
| `model.language_model.embed_tokens.weight` | `BF16` | `[248320, 2048]` | 0.95 GB |
| `lm_head.weight` | `BF16` | `[248320, 2048]` | 0.95 GB |
| `mtp.layers.0.mlp.experts.gate_up_proj` | `BF16` | `[256, 1024, 2048]` | 1.00 GB |

## 4. Projected VRAM Footprint — Pruned Coding-Only Qwen4 (Text-Only, PLE Offloaded to RAM/SSD)

Estimated **GPU VRAM for model weights** (excluding KV cache; vision & MTP stripped; PLE n-gram table kept off-VRAM in system RAM/SSD as in Unsloth/llama.cpp). Recall that **active parameters per token stay ~3B** across all variants (8 active experts + shared expert).

| Pruning Level | Backbone Params | IQ2_XS | Q3_K_M | Q4_K_M | Q5_K_M | Q6_K | Q8_0 | BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% (Baseline, 256 exp) | 35.038B | 10.7 GB | 15.0 GB | 20.5 GB | 23.7 GB | 27.2 GB | 35.0 GB | 65.3 GB |
| 25% Pruned (192 exp) | 26.979B | 8.4 GB | 11.7 GB | 15.9 GB | 18.4 GB | 21.0 GB | 27.0 GB | 50.3 GB |
| 40% Pruned (154 exp) | 22.144B | 7.1 GB | 9.8 GB | 13.2 GB | 15.2 GB | 17.3 GB | 22.2 GB | 41.2 GB |
| 50% Pruned (128 exp) | 18.921B | 6.2 GB | 8.5 GB | 11.3 GB | 13.0 GB | 14.8 GB | 19.0 GB | 35.2 GB |
| 60% Pruned (102 exp) | 15.698B | 5.3 GB | 7.2 GB | 9.5 GB | 10.9 GB | 12.4 GB | 15.8 GB | 29.2 GB |

### Why This Table Proves the Project's Core Thesis

- **16 GB VRAM Tier (RTX 4060 Ti 16GB / 4080 16GB / 16–24 GB Mac):**
  - Unpruned 35B forces you into **`IQ2_XS` (10.7 GB)** or **`Q3_K_M` (15.0 GB)** with almost no KV-cache headroom.
  - At **50% pruned (128 coding experts)**, **`Q4_K_M` (11.3 GB)** and **`Q5_K_M` (13.0 GB)** fit comfortably inside 16 GB with room for long-context KV cache!
- **24 GB VRAM Tier (RTX 3090 / 4090 / 32 GB Mac):**
  - Unpruned 35B caps out around **`Q4_K_M` (20.5 GB)**.
  - At **50% pruned (128 coding experts)**, **`Q6_K` (14.8 GB)** and even **`Q8_0` (19.0 GB — near-lossless 8-bit!)** fit cleanly in 24 GB VRAM!
- **Colab Profiling Reality Check (A100/H100 80 GB):**
  - Full BF16 backbone (with PLE kept on CPU RAM) is **65.26 GB** — fits on a single 80 GB A100/H100!
  - Even better: `Qwen/Qwen4-35B-A3B-FP8` is only **56.04 GB total** (routed experts + PLE in FP8; all attention, routers, shared experts, and embeddings kept in full **BF16**) — meaning the **entire** FP8 checkpoint fits inside a single 80 GB GPU with ~24 GB of free headroom!
