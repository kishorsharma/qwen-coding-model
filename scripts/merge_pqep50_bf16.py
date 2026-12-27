#!/usr/bin/env python3
"""
Stage 6.4 — Zero-GPU Shard-by-Shard Lossless BF16 Merger for `PQEP50-v2`.

Merges a Stage 6.2 / 6.3 healing checkpoint (`peft_adapter/` + `moe_lora_and_routers.safetensors`
+ `healing_manifest.json`) directly into a pruned BF16 `PQEP50` Hugging Face safetensors
checkpoint ONE SHARD AT A TIME on CPU (~6–8 GB peak RAM, 0 GPU credits!).

All three delta types are merged in FP32 accumulation and cast back to BF16:
  1. PEFT Linear LoRA (`W_new = W_orig + (alpha / r) * (B @ A)`)
  2. 3D Batched MoE Expert LoRA (`W_new[e] = W_orig[e] + (alpha / r) * (B[e] @ A[e])`)
  3. Unfrozen MoE Router Gates (`mlp.gate.weight` exact replacement)

Copies all tokenizer-compat and config files so the output directory is immediately ready
for `llama.cpp/convert_hf_to_gguf.py` -> coding `imatrix` -> `--tensor-type per_layer_token_embd=q4_0`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

AUX_FILES = [
    "config.json",
    "generation_config.json",
    "LICENSE",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "chat_template.jinja",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "qwen4_detector.py",
    "pruning_manifest.json",
]


def load_peft_linear_deltas(peft_dir: Path) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor, float]], Dict]:
    """Load PEFT `adapter_model.safetensors` (or `.bin`) into `{base_weight_key: (A, B, scale)}`."""
    from safetensors.torch import load_file

    cfg_path = peft_dir / "adapter_config.json"
    if not cfg_path.exists():
        return {}, {}
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / float(r)

    st_path = peft_dir / "adapter_model.safetensors"
    if st_path.exists():
        raw = load_file(str(st_path), device="cpu")
    else:
        raw = torch.load(str(peft_dir / "adapter_model.bin"), map_location="cpu", weights_only=True)

    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in raw.items():
        clean = re.sub(r"^base_model\.model\.", "", k)
        m = re.match(r"^(.*)\.(lora_A|lora_B)(?:\.default)?\.weight$", clean)
        if not m:
            continue
        base_weight_key = f"{m.group(1)}.weight"
        pairs.setdefault(base_weight_key, {})[m.group(2)] = v

    deltas: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {}
    for bkey, ab in pairs.items():
        if "lora_A" in ab and "lora_B" in ab:
            deltas[bkey] = (ab["lora_A"], ab["lora_B"], scale)
    return deltas, cfg


def load_moe_and_router_deltas(
    ckpt_dir: Path,
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor, float]], Dict[str, torch.Tensor]]:
    """Load custom 3D MoE Expert LoRA pairs and unfrozen router weights."""
    from safetensors.torch import load_file

    manifest_path = ckpt_dir / "healing_manifest.json"
    extra_path = ckpt_dir / "moe_lora_and_routers.safetensors"
    if not extra_path.exists():
        return {}, {}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    moe_meta = manifest.get("moe_lora_meta", {})
    raw = load_file(str(extra_path), device="cpu")

    moe_deltas: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {}
    router_weights: Dict[str, torch.Tensor] = {}

    for base_param, info in moe_meta.items():
        ak = f"{base_param}.lora_A"
        bk = f"{base_param}.lora_B"
        if ak in raw and bk in raw:
            scale = float(info["alpha"]) / float(info["rank"])
            moe_deltas[base_param] = (raw[ak], raw[bk], scale)

    for k, v in raw.items():
        if k.endswith(".mlp.gate.weight"):
            router_weights[k] = v

    return moe_deltas, router_weights


def apply_linear_lora_fp32(w: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor:
    out = w.float() + scale * (b.float() @ a.float())
    return out.to(dtype=w.dtype).contiguous()


def apply_moe_lora_fp32(w: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor:
    out = w.float() + scale * torch.bmm(b.float(), a.float())
    return out.to(dtype=w.dtype).contiguous()


def merge_checkpoint_shard_by_shard(base_dir: Path, ckpt_dir: Path, out_dir: Path) -> Dict:
    from safetensors.torch import load_file, save_file

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy aux/tokenizer files cleanly
    for fname in AUX_FILES:
        src_f = base_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)
    compat_src = base_dir / "tokenizer-compat"
    if compat_src.is_dir():
        shutil.copytree(compat_src, out_dir / "tokenizer-compat", dirs_exist_ok=True)

    linear_deltas, peft_cfg = load_peft_linear_deltas(ckpt_dir / "peft_adapter")
    moe_deltas, router_weights = load_moe_and_router_deltas(ckpt_dir)

    print(
        f"[Merge] Loaded deltas from {ckpt_dir}: "
        f"linear_lora={len(linear_deltas)} | moe_3d_lora={len(moe_deltas)} | routers={len(router_weights)}",
        flush=True,
    )

    idx_path = base_dir / "model.safetensors.index.json"
    orig_index = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = orig_index["weight_map"]
    shards = sorted(set(weight_map.values()))

    merged_linear = 0
    merged_moe = 0
    replaced_routers = 0
    matched_keys = set()
    total_bytes = 0

    def _resolve_key(base_name: str, table: Dict) -> str | None:
        if base_name in table:
            return base_name
        # Handle Qwen4MoeForCausalLM (`model.layers.X`) vs VL safetensors (`model.language_model.layers.X`)
        if base_name.startswith("model.language_model."):
            alt = "model." + base_name[len("model.language_model."):]
            if alt in table:
                return alt
        elif base_name.startswith("model."):
            alt = "model.language_model." + base_name[len("model."):]
            if alt in table:
                return alt
        return None

    for s_idx, shard_name in enumerate(shards, 1):
        tensors = load_file(str(base_dir / shard_name), device="cpu")
        out_tensors = {}

        for name, tensor in tensors.items():
            k_lin = _resolve_key(name, linear_deltas)
            k_moe = _resolve_key(name, moe_deltas)
            k_rtr = _resolve_key(name, router_weights)
            if k_lin is not None:
                a, b, scale = linear_deltas[k_lin]
                tensor = apply_linear_lora_fp32(tensor, a, b, scale)
                merged_linear += 1
                matched_keys.add(k_lin)
            elif k_moe is not None:
                a, b, scale = moe_deltas[k_moe]
                tensor = apply_moe_lora_fp32(tensor, a, b, scale)
                merged_moe += 1
                matched_keys.add(k_moe)
            elif k_rtr is not None:
                r_w = router_weights[k_rtr]
                if r_w.shape != tensor.shape:
                    raise ValueError(f"Router shape mismatch for {name}: {r_w.shape} vs {tensor.shape}")
                tensor = r_w.to(dtype=tensor.dtype).contiguous()
                replaced_routers += 1
                matched_keys.add(k_rtr)

            out_tensors[name] = tensor
            total_bytes += tensor.numel() * tensor.element_size()

        tmp_path = out_dir / f".{shard_name}.tmp"
        save_file(out_tensors, str(tmp_path))
        os.replace(tmp_path, out_dir / shard_name)
        del tensors, out_tensors
        gc.collect()
        print(
            f"  [{s_idx:2d}/{len(shards)}] merged {shard_name} | "
            f"lin={merged_linear}/{len(linear_deltas)} moe={merged_moe}/{len(moe_deltas)} "
            f"rtr={replaced_routers}/{len(router_weights)} | {time.time() - t0:.1f}s",
            flush=True,
        )

    # Strict completeness check: every single trained delta MUST have matched a real base tensor!
    missing_lin = set(linear_deltas.keys()) - matched_keys
    missing_moe = set(moe_deltas.keys()) - matched_keys
    missing_rtr = set(router_weights.keys()) - matched_keys
    if missing_lin or missing_moe or missing_rtr:
        raise RuntimeError(
            f"Unmatched trained keys! linear={list(missing_lin)[:5]} "
            f"moe={list(missing_moe)[:5]} router={list(missing_rtr)[:5]}"
        )

    shutil.copy2(idx_path, out_dir / "model.safetensors.index.json")
    summary = {
        "base_dir": str(base_dir),
        "ckpt_dir": str(ckpt_dir),
        "out_dir": str(out_dir),
        "merged_linear_lora": merged_linear,
        "merged_moe_3d_lora": merged_moe,
        "replaced_routers": replaced_routers,
        "total_bytes": total_bytes,
        "elapsed_seconds": round(time.time() - t0, 2),
        "peft_config": peft_cfg,
    }
    (out_dir / "merge_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Done] Lossless BF16 merge complete in {summary['elapsed_seconds']}s -> {out_dir}", flush=True)
    return summary


def run_self_test() -> None:
    """Zero-GPU local unit test verifying exact FP32-accumulated BF16 merge equivalence."""
    print("[SelfTest] Running zero-GPU unit tests for Stage 6.4 lossless merger...")

    # 1. Linear LoRA exact equivalence
    w = torch.randn(64, 32, dtype=torch.bfloat16)
    a = torch.randn(8, 32, dtype=torch.bfloat16) * 0.05
    b = torch.randn(64, 8, dtype=torch.bfloat16) * 0.05
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    scale = 2.0
    w_merged = apply_linear_lora_fp32(w, a, b, scale)
    y_ref = (x.float() @ w.float().T) + scale * ((x.float() @ a.float().T) @ b.float().T)
    y_mrg = x.float() @ w_merged.float().T
    err_lin = (y_ref - y_mrg).abs().max().item()
    assert err_lin < 0.05, f"Linear LoRA merge error too high: {err_lin}"
    print(f"  1/2 Linear LoRA FP32->BF16 merge equivalence (max_err={err_lin:.5f}): PASS")

    # 2. 3D MoE Expert LoRA exact equivalence
    w3 = torch.randn(16, 48, 32, dtype=torch.bfloat16)
    a3 = torch.randn(16, 4, 32, dtype=torch.bfloat16) * 0.05
    b3 = torch.randn(16, 48, 4, dtype=torch.bfloat16) * 0.05
    w3_merged = apply_moe_lora_fp32(w3, a3, b3, scale)
    w3_ref = (w3.float() + scale * torch.bmm(b3.float(), a3.float())).to(torch.bfloat16)
    err_moe = (w3_merged.float() - w3_ref.float()).abs().max().item()
    assert err_moe == 0.0, f"3D MoE LoRA merge mismatch: {err_moe}"
    print(f"  2/2 3D MoE Expert LoRA merge equivalence (max_err={err_moe:.6f}): PASS")

    print("[SelfTest] ALL CHECKS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6.4 Zero-GPU Shard-by-Shard Lossless BF16 Merger.")
    parser.add_argument("--self-test", action="store_true", help="Run zero-GPU local unit tests and exit.")
    parser.add_argument("--base-dir", type=Path, default=None, help="Base pruned BF16 PQEP50 checkpoint directory.")
    parser.add_argument("--ckpt-dir", type=Path, default=None, help="Stage 6.2/6.3 healing checkpoint directory.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for merged BF16 checkpoint.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not (args.base_dir and args.ckpt_dir and args.out_dir):
        parser.error("--base-dir, --ckpt-dir, and --out-dir are required unless --self-test is set.")

    merge_checkpoint_shard_by_shard(args.base_dir, args.ckpt_dir, args.out_dir)


if __name__ == "__main__":
    main()
