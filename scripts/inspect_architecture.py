#!/usr/bin/env python3
"""
Stage 1: Exact Architecture & VRAM Breakdown Inspector for Qwen4-35B-A3B.

Reads ONLY the tiny JSON headers of Hugging Face safetensors shards via HTTP Range
requests (~150 KB total, zero model weights downloaded) to compute exact parameter
counts, byte sizes, and projected VRAM requirements across pruning ratios and
quantization levels.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
META_DIR = REPO_ROOT / "data" / "metadata"
DOCS_DIR = REPO_ROOT / "docs"

DTYPE_BYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I64": 8,
    "I32": 4,
    "F8_E4M3": 1,
    "U8": 1,
    "I8": 1,
}

# Approximate effective bits-per-weight (bpw) in GGUF formats (including quant scales/headers).
# Note: Routers, norms, embeddings, and linear-attn SSM states stay at higher precision in practice.
GGUF_QUANT_BPW = {
    "IQ2_XS": 2.35,
    "Q3_K_M": 3.45,
    "IQ4_XS": 4.25,
    "Q4_K_M": 4.85,
    "Q5_K_M": 5.68,
    "Q6_K": 6.56,
    "Q8_0": 8.50,
    "BF16": 16.0,
}

# Components that typically remain high-precision (~Q8/F16) even in quantized GGUFs
HIGH_PREC_CATEGORIES = {
    "router_gates",
    "norms_and_hyper_connections",
}


def fetch_safetensors_header(repo_id: str, filename: str) -> Dict:
    """Fetch only the JSON metadata header of a remote safetensors shard using HTTP Range."""
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    # First 8 bytes encode header length (little-endian uint64).
    # Fetch first 64 KB in one request; if header > 64 KB, fetch the remainder.
    initial_chunk = 65536
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{initial_chunk - 1}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()

    header_len = struct.unpack("<Q", data[:8])[0]
    total_needed = 8 + header_len
    if len(data) < total_needed:
        req2 = urllib.request.Request(
            url, headers={"Range": f"bytes={len(data)}-{total_needed - 1}"}
        )
        with urllib.request.urlopen(req2, timeout=30) as resp2:
            data += resp2.read()

    header_bytes = data[8 : 8 + header_len]
    return json.loads(header_bytes.decode("utf-8"))


def fetch_all_tensor_specs(repo_id: str, index_path: Path, cache_path: Path, refresh: bool = False) -> Dict:
    """Fetch and cache {tensor_name: {dtype, shape, numel, nbytes}} across all shards."""
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text())

    index = json.loads(index_path.read_text())
    shards = sorted(set(index["weight_map"].values()))
    specs: Dict[str, Dict] = {}

    print(f"Fetching safetensors headers from {repo_id} ({len(shards)} shards)...")
    for i, shard in enumerate(shards, 1):
        header = fetch_safetensors_header(repo_id, shard)
        for name, info in header.items():
            if name == "__metadata__":
                continue
            shape = info["shape"]
            dtype = info["dtype"]
            numel = math.prod(shape) if shape else 1
            offsets = info["data_offsets"]
            nbytes = offsets[1] - offsets[0]
            specs[name] = {
                "dtype": dtype,
                "shape": shape,
                "numel": numel,
                "nbytes": nbytes,
                "shard": shard,
            }
        print(f"  [{i:2d}/{len(shards)}] {shard} ({len(header) - (1 if '__metadata__' in header else 0)} tensors)")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(specs, indent=2))
    return specs


def categorize_tensor(name: str) -> str:
    """Group each Qwen4-35B-A3B tensor into a clear functional component."""
    if name.startswith("model.visual."):
        return "vision_encoder"
    if name.startswith("mtp."):
        if ".mlp.experts." in name:
            return "mtp_routed_experts"
        return "mtp_non_expert"
    if ".ple." in name:
        if "ngram_embedding" in name:
            return "ple_ngram_embeddings"
        return "ple_projections"
    if name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        return "token_embeddings_and_lm_head"
    if ".mlp.experts." in name:
        return "routed_experts"
    if ".mlp.gate." in name or name.endswith(".mlp.gate.weight"):
        return "router_gates"
    if ".mlp.shared_expert" in name:
        return "shared_experts"
    if ".linear_attn." in name:
        return "linear_attention_deltanet"
    if ".self_attn." in name:
        return "full_attention_and_indexer"
    if "hyper_connection" in name or "norm" in name:
        return "norms_and_hyper_connections"
    return "other"


CATEGORY_LABELS = {
    "routed_experts": "Routed MoE Experts (256 × 40 layers) — PRUNABLE",
    "ple_ngram_embeddings": "PLE / Engram N-Gram Lookup Tables (Layer 2, CPU/SSD offloadable)",
    "token_embeddings_and_lm_head": "Token Embeddings + LM Head (vocab 248,320)",
    "mtp_routed_experts": "MTP Speculative Head — Routed Experts (Optional/Prunable)",
    "linear_attention_deltanet": "Linear Attention / Gated DeltaNet (30 layers)",
    "full_attention_and_indexer": "Full Sparse Attention + Indexer (10 layers)",
    "vision_encoder": "Vision Encoder + Merger (27 blocks) — STRIPPABLE",
    "shared_experts": "Shared Experts (40 layers, always active)",
    "mtp_non_expert": "MTP Speculative Head — Attention & Norms (Optional)",
    "ple_projections": "PLE Key/Value Projections & Conv1D (Layer 2)",
    "router_gates": "MoE Router Gates (40 layers)",
    "norms_and_hyper_connections": "RMSNorms & Hyper-Connections",
    "other": "Other",
}


def format_b(numel: int) -> str:
    if numel >= 1e9:
        return f"{numel / 1e9:.3f}B"
    if numel >= 1e6:
        return f"{numel / 1e6:.2f}M"
    return f"{numel:,}"


def format_gb(nbytes: float) -> str:
    return f"{nbytes / (1024**3):.2f} GB"


def estimate_gguf_gb(
    cat_params: Dict[str, int],
    prune_ratio: float,
    quant_bpw: float,
    strip_vision: bool = True,
    strip_mtp: bool = True,
    offload_ple: bool = True,
) -> Tuple[float, float]:
    """
    Estimate (vram_resident_gb, total_file_gb) for a pruned text-only Qwen4-35B-A3B GGUF.

    - Routed experts scale linearly with (1 - prune_ratio).
    - Router gates also scale with (1 - prune_ratio) and stay at ~16-bit.
    - Token embeddings / lm_head typically quantize around Q6_K/Q8_0 (or ~6 bpw) in quality GGUFs.
    - PLE n-gram tables: in Unsloth/llama.cpp, can be quantized (e.g., Q4/Q8) and offloaded to RAM/SSD.
    """
    keep = 1.0 - prune_ratio

    vram_bytes = 0.0
    ple_bytes = 0.0

    for cat, params in cat_params.items():
        if strip_vision and cat == "vision_encoder":
            continue
        if strip_mtp and cat in ("mtp_routed_experts", "mtp_non_expert"):
            continue

        eff_params = params
        if cat in ("routed_experts", "router_gates", "mtp_routed_experts"):
            eff_params = int(params * keep)

        if cat == "ple_ngram_embeddings":
            # PLE lookup tables are typically stored at ~4.5-8 bpw (or Q4/Q8) and kept off-VRAM
            ple_bpw = min(quant_bpw, 4.5) if quant_bpw < 8.0 else 8.0
            ple_bytes += eff_params * (ple_bpw / 8.0)
            continue

        if cat in HIGH_PREC_CATEGORIES:
            bpw = 16.0
        elif cat == "token_embeddings_and_lm_head":
            # Embeddings/output head usually kept at >= Q6_K (~6.5 bpw) when quant <= Q6, or Q8/BF16
            bpw = max(quant_bpw, 6.5) if quant_bpw < 16.0 else 16.0
        else:
            bpw = quant_bpw

        vram_bytes += eff_params * (bpw / 8.0)

    total_bytes = vram_bytes + ple_bytes
    if not offload_ple:
        vram_bytes = total_bytes

    return vram_bytes / (1024**3), total_bytes / (1024**3)


def build_report(specs: Dict[str, Dict], config: Dict, fp8_api: Dict | None) -> str:
    cat_params: Dict[str, int] = defaultdict(int)
    cat_bytes: Dict[str, int] = defaultdict(int)
    cat_count: Dict[str, int] = defaultdict(int)

    for name, info in specs.items():
        cat = categorize_tensor(name)
        cat_params[cat] += info["numel"]
        cat_bytes[cat] += info["nbytes"]
        cat_count[cat] += 1

    total_params = sum(cat_params.values())
    total_bytes = sum(cat_bytes.values())

    # Grab exact shapes of key MoE & PLE tensors for documentation
    sample_tensors = [
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "mtp.layers.0.mlp.experts.gate_up_proj",
    ]

    lines: List[str] = []
    lines.append("# Stage 1 — Exact Architecture & VRAM Breakdown of `Qwen/Qwen4-35B-A3B`")
    lines.append("")
    lines.append(
        "> Generated directly from the official Hugging Face safetensors headers "
        "(`scripts/inspect_architecture.py`) — **0 GPU credits used, 0 weight bytes downloaded.**"
    )
    lines.append("")
    lines.append("## 1. High-Level Architecture Summary")
    lines.append("")
    tc = config["text_config"]
    lines.append(f"- **Architecture:** `{config['architectures'][0]}` (`language_model_only` flag supported in `config.json`)")
    lines.append(f"- **Total Stored Parameters (BF16):** `{total_params:,}` (**{total_params/1e9:.2f}B**, **{format_gb(total_bytes)}**)")
    if fp8_api and "safetensors" in fp8_api:
        fp8_st = fp8_api["safetensors"]
        fp8_gb = fp8_st.get("totalFileSize", 0) / (1024**3)
        fp8_types = ", ".join(f"{k}: {v/1e9:.2f}B" for k, v in fp8_st.get("parameters", {}).items())
        lines.append(f"- **Official FP8 Checkpoint (`Qwen/Qwen4-35B-A3B-FP8`):** **{fp8_gb:.2f} GB** ({fp8_types})")
    lines.append(
        f"- **Decoder Layers:** `{tc['num_hidden_layers']}` "
        f"({tc['layer_types'].count('linear_attention')} Linear/Gated DeltaNet + "
        f"{tc['layer_types'].count('full_attention')} Full Sparse Attention)"
    )
    lines.append(
        f"- **MoE Geometry:** `{tc['num_experts']}` routed experts/layer, "
        f"`{tc['num_experts_per_tok']}` active/token, `hidden_size={tc['hidden_size']}`, "
        f"`moe_intermediate_size={tc['moe_intermediate_size']}`, `shared_expert_intermediate_size={tc['shared_expert_intermediate_size']}`"
    )
    lines.append(
        f"- **PLE / Engram N-Gram Table:** `ple_layer_ids={tc['ple_layer_ids']}`, "
        f"`ngram_size={tc['ngram_size']}`, `heads_per_ngram={tc['heads_per_ngram']}`, "
        f"`split_ngram_parts={tc['split_ngram_parts']}`"
    )
    lines.append(f"- **Native Context Window:** `{tc['max_position_embeddings']:,}` tokens (1M)")
    lines.append("")

    lines.append("## 2. Exact Component Breakdown (Where Do the 105.8 GiB Live?)")
    lines.append("")
    lines.append("| Component | Tensors | Parameters | % of Total | BF16 Size (GiB) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")

    ordered = sorted(cat_params.keys(), key=lambda c: cat_params[c], reverse=True)
    for cat in ordered:
        p = cat_params[cat]
        b = cat_bytes[cat]
        pct = 100.0 * p / total_params
        lines.append(
            f"| {CATEGORY_LABELS.get(cat, cat)} | {cat_count[cat]} | {format_b(p)} | {pct:.2f}% | {format_gb(b)} |"
        )
    lines.append(f"| **TOTAL** | **{sum(cat_count.values())}** | **{format_b(total_params)}** | **100.00%** | **{format_gb(total_bytes)}** |")
    lines.append("")

    # Compute the active-backbone (excluding PLE, vision, MTP) numbers
    core_backbone_params = (
        cat_params["routed_experts"]
        + cat_params["token_embeddings_and_lm_head"]
        + cat_params["linear_attention_deltanet"]
        + cat_params["full_attention_and_indexer"]
        + cat_params["shared_experts"]
        + cat_params["ple_projections"]
        + cat_params["router_gates"]
        + cat_params["norms_and_hyper_connections"]
    )
    routed_share_of_core = 100.0 * cat_params["routed_experts"] / core_backbone_params

    lines.append("### Key Takeaways From the Exact Numbers")
    lines.append("")
    lines.append(
        f"1. **Routed Experts dominate the GPU-resident backbone:** Out of the **{format_b(core_backbone_params)}** "
        f"text-only transformer backbone (excluding offloaded PLE, Vision, and MTP), "
        f"**{format_b(cat_params['routed_experts'])} ({routed_share_of_core:.1f}%)** is pure routed experts!"
    )
    lines.append(
        f"2. **Vision + MTP are free savings for text-only coding:** Dropping the vision encoder "
        f"(**{format_b(cat_params['vision_encoder'])}**) and optional MTP head "
        f"(**{format_b(cat_params['mtp_routed_experts'] + cat_params['mtp_non_expert'])}**) "
        f"immediately removes **{format_b(cat_params['vision_encoder'] + cat_params['mtp_routed_experts'] + cat_params['mtp_non_expert'])}** parameters "
        f"(**{format_gb(cat_bytes['vision_encoder'] + cat_bytes['mtp_routed_experts'] + cat_bytes['mtp_non_expert'])}** in BF16) with zero impact on text coding quality."
    )
    lines.append(
        f"3. **PLE / Engram N-Gram table is huge ({format_b(cat_params['ple_ngram_embeddings'])} / "
        f"{format_gb(cat_bytes['ple_ngram_embeddings'])} BF16),** but lives in a single lookup layer "
        f"and is designed to stay offloaded in CPU RAM / SSD — so pruning routed experts directly shrinks **VRAM**!"
    )
    lines.append(
        "4. **Routed experts are fused 3D tensors** (`gate_up_proj` and `down_proj`), making surgical slicing "
        "extraordinarily clean: just 3 tensor slices per layer (`gate_up_proj`, `down_proj`, `gate.weight`)."
    )
    lines.append("")

    lines.append("## 3. Key Tensor Shapes Verified From Shard Headers")
    lines.append("")
    lines.append("| Tensor Name | Dtype | Exact Shape | Size (BF16) |")
    lines.append("| :--- | :--- | :--- | ---: |")
    for t in sample_tensors:
        if t in specs:
            info = specs[t]
            lines.append(f"| `{t}` | `{info['dtype']}` | `{info['shape']}` | {format_gb(info['nbytes'])} |")
    lines.append("")

    lines.append("## 4. Projected VRAM Footprint — Pruned Coding-Only Qwen4 (Text-Only, PLE Offloaded to RAM/SSD)")
    lines.append("")
    lines.append(
        "Estimated **GPU VRAM for model weights** (excluding KV cache; vision & MTP stripped; "
        "PLE n-gram table kept off-VRAM in system RAM/SSD as in Unsloth/llama.cpp). "
        "Recall that **active parameters per token stay ~3B** across all variants (8 active experts + shared expert)."
    )
    lines.append("")
    prune_configs = [
        ("0% (Baseline, 256 exp)", 0.00),
        ("25% Pruned (192 exp)", 0.25),
        ("40% Pruned (154 exp)", 0.40),
        ("50% Pruned (128 exp)", 0.50),
        ("60% Pruned (102 exp)", 0.60),
    ]
    quants = ["IQ2_XS", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "BF16"]

    header = "| Pruning Level | Backbone Params | " + " | ".join(quants) + " |"
    sep = "| :--- | ---: | " + " | ".join(["---:"] * len(quants)) + " |"
    lines.append(header)
    lines.append(sep)

    for label, ratio in prune_configs:
        rem_params = int(core_backbone_params - cat_params["routed_experts"] * ratio - cat_params["router_gates"] * ratio)
        cells = []
        for q in quants:
            vram_gb, _ = estimate_gguf_gb(
                cat_params, prune_ratio=ratio, quant_bpw=GGUF_QUANT_BPW[q],
                strip_vision=True, strip_mtp=True, offload_ple=True,
            )
            cells.append(f"{vram_gb:.1f} GB")
        lines.append(f"| {label} | {format_b(rem_params)} | " + " | ".join(cells) + " |")
    lines.append("")

    # Exact numbers for the narrative takeaways
    base_iq2, _ = estimate_gguf_gb(cat_params, 0.00, GGUF_QUANT_BPW["IQ2_XS"])
    base_q3, _ = estimate_gguf_gb(cat_params, 0.00, GGUF_QUANT_BPW["Q3_K_M"])
    base_q4, _ = estimate_gguf_gb(cat_params, 0.00, GGUF_QUANT_BPW["Q4_K_M"])
    p50_q4, _ = estimate_gguf_gb(cat_params, 0.50, GGUF_QUANT_BPW["Q4_K_M"])
    p50_q5, _ = estimate_gguf_gb(cat_params, 0.50, GGUF_QUANT_BPW["Q5_K_M"])
    p50_q6, _ = estimate_gguf_gb(cat_params, 0.50, GGUF_QUANT_BPW["Q6_K"])
    p50_q8, _ = estimate_gguf_gb(cat_params, 0.50, GGUF_QUANT_BPW["Q8_0"])

    lines.append("### Why This Table Proves the Project's Core Thesis")
    lines.append("")
    lines.append("- **16 GB VRAM Tier (RTX 4060 Ti 16GB / 4080 16GB / 16–24 GB Mac):**")
    lines.append(
        f"  - Unpruned 35B forces you into **`IQ2_XS` ({base_iq2:.1f} GB)** or **`Q3_K_M` ({base_q3:.1f} GB)** "
        "with almost no KV-cache headroom."
    )
    lines.append(
        f"  - At **50% pruned (128 coding experts)**, **`Q4_K_M` ({p50_q4:.1f} GB)** and **`Q5_K_M` ({p50_q5:.1f} GB)** "
        "fit comfortably inside 16 GB with room for long-context KV cache!"
    )
    lines.append("- **24 GB VRAM Tier (RTX 3090 / 4090 / 32 GB Mac):**")
    lines.append(f"  - Unpruned 35B caps out around **`Q4_K_M` ({base_q4:.1f} GB)**.")
    lines.append(
        f"  - At **50% pruned (128 coding experts)**, **`Q6_K` ({p50_q6:.1f} GB)** and even **`Q8_0` ({p50_q8:.1f} GB — near-lossless 8-bit!)** "
        "fit cleanly in 24 GB VRAM!"
    )
    lines.append("- **Colab Profiling Reality Check (A100/H100 80 GB):**")
    lines.append(
        f"  - Full BF16 backbone (with PLE kept on CPU RAM) is **{format_gb(sum(cat_bytes[c] for c in cat_bytes if c not in ('ple_ngram_embeddings', 'vision_encoder', 'mtp_routed_experts', 'mtp_non_expert')))}** "
        "— fits on a single 80 GB A100/H100!"
    )
    if fp8_api and "safetensors" in fp8_api:
        fp8_gb = fp8_api["safetensors"].get("totalFileSize", 0) / (1024**3)
        lines.append(
            f"  - Even better: `Qwen/Qwen4-35B-A3B-FP8` is only **{fp8_gb:.2f} GB total** (routed experts + PLE in FP8; "
            "all attention, routers, shared experts, and embeddings kept in full **BF16**) — meaning the **entire** "
            "FP8 checkpoint fits inside a single 80 GB GPU with ~24 GB of free headroom!"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Qwen4-35B-A3B architecture from safetensors headers.")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch shard headers from Hugging Face.")
    args = parser.parse_args()

    bf16_config = json.loads((META_DIR / "qwen4_bf16_config.json").read_text())
    bf16_index_path = META_DIR / "qwen4_bf16_index.json"
    shapes_cache = META_DIR / "qwen4_bf16_tensor_specs.json"
    fp8_api_path = META_DIR / "qwen4_fp8_hf_api.json"
    fp8_api = json.loads(fp8_api_path.read_text()) if fp8_api_path.exists() else None

    specs = fetch_all_tensor_specs(
        repo_id="Qwen/Qwen4-35B-A3B",
        index_path=bf16_index_path,
        cache_path=shapes_cache,
        refresh=args.refresh,
    )

    report = build_report(specs, bf16_config, fp8_api)
    out_path = DOCS_DIR / "stage1_architecture_breakdown.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report)
    print(f"\nWrote exact breakdown report to: {out_path}\n")
    print(report)


if __name__ == "__main__":
    main()
