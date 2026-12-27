#!/usr/bin/env python3
"""
Stage 2/4: Zero-GPU Shard-by-Shard Surgical Slicer for Qwen4-35B-A3B.

Reads a saved REAP saliency JSON (from Track A or Track B) and surgically prunes
routed MoE experts directly from a BF16 Hugging Face checkpoint ONE SHARD AT A TIME
on CPU RAM (~6–8 GB peak RAM even for the 105.8 GB full checkpoint!).

Supports TWO source modes:
  1. Local directory (`--src /path/to/checkpoint`)
  2. Hugging Face Hub streaming (`--repo-id Qwen/Qwen4-35B-A3B --delete-cache-shard`):
     Downloads ONE 3.2 GB BF16 shard at a time, slices it on CPU, writes the pruned
     shard(s), and immediately deletes the cached raw shard — cutting peak disk from
     ~180 GB down to ~75 GB on Google Colab!

Key guarantees:
  1. Uniform expert count across all 40 layers (required for llama.cpp/GGUF/vLLM/MLX).
  2. Clean axis-0 slicing on the exact 3 MoE tensors per layer:
       - `*.layers.{L}.mlp.experts.gate_up_proj` : [256, 1024, 2048] -> [K, 1024, 2048]
       - `*.layers.{L}.mlp.experts.down_proj`    : [256, 2048, 512]  -> [K, 2048, 512]
       - `*.layers.{L}.mlp.gate.weight`          : [256, 2048]       -> [K, 2048]
  3. Optional `--strip-vision` (drops 333 `model.visual.*` tensors & sets
     `language_model_only: true`) and `--strip-mtp` (drops 31 `mtp.*` tensors).
  4. GGUF-ready tokenizer packaging: copies `tokenizer-compat/` AND places standard
     `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, and
     `chat_template.jinja` in the output root for `llama.cpp` `convert_hf_to_gguf.py`.
  5. Writes `pruning_manifest.json` with exact kept expert IDs per layer.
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
from typing import Dict, List, Optional, Tuple

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.(experts\.(?:gate_up_proj|down_proj)|gate\.weight)$")

ROOT_AUX_FILES = [
    "LICENSE",
    "generation_config.json",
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
]

COMPAT_TOKENIZER_FILES = [
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/chat_template.jinja",
]


def select_experts_to_keep(
    saliency_data: Dict,
    prune_ratio: float,
    metric: str = "reap",
    min_experts: int = 8,
) -> Tuple[int, Dict[int, List[int]]]:
    """
    Compute the uniform kept expert count K and sorted kept expert indices per layer.
    Preserving original ascending order of kept indices avoids unnecessary permutation.
    """
    num_experts = int(saliency_data["metadata"]["num_experts"])
    keep_k = max(min_experts, int(round(num_experts * (1.0 - prune_ratio))))
    if keep_k > num_experts:
        keep_k = num_experts

    kept_by_layer: Dict[int, List[int]] = {}
    for layer_str, ldata in saliency_data["layers"].items():
        layer_idx = int(layer_str)
        scores = ldata[metric]
        if len(scores) != num_experts:
            raise ValueError(f"Layer {layer_idx}: expected {num_experts} scores, got {len(scores)}")

        freqs = ldata.get("expert_frequency", [0] * num_experts)
        ranked = sorted(
            range(num_experts),
            key=lambda e: (scores[e], freqs[e], -e),
            reverse=True,
        )
        kept_by_layer[layer_idx] = sorted(ranked[:keep_k])

    return keep_k, kept_by_layer


def update_qwen4_config(
    orig_config: Dict,
    keep_k: int,
    strip_vision: bool,
    strip_mtp: bool,
) -> Dict:
    """Return an updated config.json matching the pruned checkpoint."""
    cfg = json.loads(json.dumps(orig_config))

    if "text_config" in cfg:
        cfg["text_config"]["num_experts"] = keep_k
        if strip_mtp:
            cfg["text_config"]["mtp_num_hidden_layers"] = 0
            cfg["text_config"].pop("mtp", None)
        if strip_vision:
            cfg["language_model_only"] = True
            cfg.pop("vision_config", None)
    else:
        cfg["num_experts"] = keep_k
        if strip_mtp:
            cfg["mtp_num_hidden_layers"] = 0
            cfg.pop("mtp", None)

    return cfg


def should_drop_tensor(name: str, strip_vision: bool, strip_mtp: bool) -> bool:
    if strip_vision and name.startswith("model.visual."):
        return True
    if strip_mtp and name.startswith("mtp."):
        return True
    return False


def match_prunable_tensor(name: str) -> Optional[int]:
    """Return layer index if `name` is one of the 3 per-layer MoE tensors (excluding MTP)."""
    if name.startswith("mtp."):
        return None
    m = LAYER_RE.search(name)
    if not m:
        return None
    return int(m.group(1))


def _copy_local_aux_files(src_dir: Path, dst_dir: Path, promote_compat_tokenizer: bool = True) -> None:
    for fname in ROOT_AUX_FILES:
        src_file = src_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, dst_dir / fname)

    compat_src = src_dir / "tokenizer-compat"
    if compat_src.is_dir():
        compat_dst = dst_dir / "tokenizer-compat"
        compat_dst.mkdir(parents=True, exist_ok=True)
        for p in compat_src.iterdir():
            if p.is_file():
                shutil.copy2(p, compat_dst / p.name)
                if promote_compat_tokenizer:
                    # Place standard HF/GGUF tokenizer files at root for llama.cpp convert_hf_to_gguf.py
                    shutil.copy2(p, dst_dir / p.name)


def _download_hf_aux_files(repo_id: str, dst_dir: Path, promote_compat_tokenizer: bool = True) -> Tuple[Dict, Dict]:
    from huggingface_hub import hf_hub_download

    cfg_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json"))
    idx_path = Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json"))
    orig_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    orig_index = json.loads(idx_path.read_text(encoding="utf-8"))

    for fname in ROOT_AUX_FILES:
        try:
            p = Path(hf_hub_download(repo_id=repo_id, filename=fname))
            shutil.copy2(p, dst_dir / fname)
        except Exception:
            pass

    compat_dst = dst_dir / "tokenizer-compat"
    for rel in COMPAT_TOKENIZER_FILES:
        try:
            p = Path(hf_hub_download(repo_id=repo_id, filename=rel))
            compat_dst.mkdir(parents=True, exist_ok=True)
            base = Path(rel).name
            shutil.copy2(p, compat_dst / base)
            if promote_compat_tokenizer:
                shutil.copy2(p, dst_dir / base)
        except Exception:
            pass

    return orig_config, orig_index


def _delete_hf_cached_file(cached_path: Path) -> None:
    """Remove both symlink and resolved blob in HF hub cache to keep Colab disk bounded."""
    try:
        target = cached_path.resolve()
        if cached_path.is_symlink() or cached_path.exists():
            cached_path.unlink(missing_ok=True)
        if target.exists() and target != cached_path:
            target.unlink(missing_ok=True)
    except Exception as e:
        print(f"  [warn] could not delete cached shard {cached_path}: {e}")


def prune_safetensors_checkpoint(
    src_dir: Optional[Path],
    dst_dir: Path,
    saliency_path: Path,
    prune_ratio: float,
    metric: str = "reap",
    strip_vision: bool = True,
    strip_mtp: bool = True,
    repo_id: Optional[str] = None,
    delete_cache_shard: bool = False,
    promote_compat_tokenizer: bool = True,
    resume: bool = False,
) -> Dict:
    """Stream through a Hugging Face safetensors checkpoint shard-by-shard on CPU."""
    import torch
    from safetensors.torch import load_file, save_file

    if src_dir is None and not repo_id:
        raise ValueError("Provide either --src (local directory) or --repo-id (HF Hub streaming).")

    t0 = time.time()
    saliency_data = json.loads(saliency_path.read_text(encoding="utf-8"))
    keep_k, kept_by_layer = select_experts_to_keep(
        saliency_data, prune_ratio=prune_ratio, metric=metric
    )

    dst_dir.mkdir(parents=True, exist_ok=True)

    if repo_id:
        orig_config, orig_index = _download_hf_aux_files(
            repo_id=repo_id, dst_dir=dst_dir, promote_compat_tokenizer=promote_compat_tokenizer
        )
        source_label = f"hf://{repo_id}"
    else:
        assert src_dir is not None
        orig_config = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
        orig_index = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        _copy_local_aux_files(src_dir, dst_dir, promote_compat_tokenizer=promote_compat_tokenizer)
        source_label = str(src_dir)

    new_config = update_qwen4_config(
        orig_config, keep_k=keep_k, strip_vision=strip_vision, strip_mtp=strip_mtp
    )
    (dst_dir / "config.json").write_text(json.dumps(new_config, indent=2), encoding="utf-8")

    weight_map: Dict[str, str] = orig_index["weight_map"]
    shards = sorted(set(weight_map.values()))
    new_weight_map: Dict[str, str] = {}
    total_size = 0
    dropped_count = 0
    sliced_count = 0
    kept_shards: List[str] = []

    print(
        f"Pruning {source_label} -> {dst_dir} | metric={metric} | keep_k={keep_k} "
        f"| strip_vision={strip_vision} | strip_mtp={strip_mtp} "
        f"| delete_cache_shard={delete_cache_shard}"
    )

    for shard_idx, shard_name in enumerate(shards, 1):
        out_shard_path = dst_dir / shard_name

        # Resume support: inspect already-written shard header without re-downloading!
        if resume and out_shard_path.exists() and out_shard_path.stat().st_size > 0:
            from safetensors import safe_open

            with safe_open(str(out_shard_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    new_weight_map[k] = shard_name
                    sl = f.get_slice(k)
                    shape = sl.get_shape()
                    n_el = 1
                    for d in shape:
                        n_el *= d
                    dtype_bytes = 2 if "BF16" in str(sl.get_dtype()) or "F16" in str(sl.get_dtype()) else 8
                    total_size += n_el * dtype_bytes
                    if match_prunable_tensor(k) is not None:
                        sliced_count += 1
            kept_shards.append(shard_name)
            print(f"  [{shard_idx:2d}/{len(shards)}] [RESUME SKIP] {shard_name} already present")
            continue

        # Check if ALL tensors in this shard would be dropped (skip downloading pure-vision/MTP shards!)
        shard_keys = [k for k, v in weight_map.items() if v == shard_name]
        if all(should_drop_tensor(k, strip_vision=strip_vision, strip_mtp=strip_mtp) for k in shard_keys):
            dropped_count += len(shard_keys)
            print(f"  [{shard_idx:2d}/{len(shards)}] [SKIPPED ALL DROPPED] {shard_name} ({len(shard_keys)} tensors)")
            continue

        cached_hf_path: Optional[Path] = None
        if repo_id:
            from huggingface_hub import hf_hub_download

            cached_hf_path = Path(hf_hub_download(repo_id=repo_id, filename=shard_name))
            shard_path = cached_hf_path
        else:
            assert src_dir is not None
            shard_path = src_dir / shard_name

        tensors = load_file(str(shard_path), device="cpu")
        out_tensors = {}

        for name, tensor in tensors.items():
            if should_drop_tensor(name, strip_vision=strip_vision, strip_mtp=strip_mtp):
                dropped_count += 1
                continue

            layer_idx = match_prunable_tensor(name)
            if layer_idx is not None:
                if layer_idx not in kept_by_layer:
                    raise KeyError(f"Missing saliency entry for layer {layer_idx} ({name})")
                idx_tensor = torch.tensor(kept_by_layer[layer_idx], dtype=torch.long)
                tensor = tensor.index_select(0, idx_tensor).contiguous()
                sliced_count += 1

            out_tensors[name] = tensor
            total_size += tensor.numel() * tensor.element_size()

        if out_tensors:
            tmp_path = dst_dir / f".{shard_name}.tmp"
            save_file(out_tensors, str(tmp_path))
            os.replace(tmp_path, out_shard_path)
            kept_shards.append(shard_name)
            for k in out_tensors:
                new_weight_map[k] = shard_name

        del tensors, out_tensors
        gc.collect()

        if cached_hf_path is not None and delete_cache_shard:
            _delete_hf_cached_file(cached_hf_path)

        elapsed = time.time() - t0
        print(
            f"  [{shard_idx:2d}/{len(shards)}] processed {shard_name} | "
            f"cum={total_size / (1024**3):.2f} GiB | elapsed={elapsed:.1f}s"
        )

    new_index = {
        "metadata": {"total_size": total_size},
        "weight_map": new_weight_map,
    }
    (dst_dir / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2), encoding="utf-8")

    manifest = {
        "source": source_label,
        "saliency_file": str(saliency_path),
        "metric": metric,
        "prune_ratio": prune_ratio,
        "original_num_experts": saliency_data["metadata"]["num_experts"],
        "kept_num_experts": keep_k,
        "strip_vision": strip_vision,
        "strip_mtp": strip_mtp,
        "dropped_tensors": dropped_count,
        "sliced_tensors": sliced_count,
        "total_bytes": total_size,
        "elapsed_seconds": round(time.time() - t0, 2),
        "kept_experts_by_layer": {str(k): v for k, v in sorted(kept_by_layer.items())},
    }
    (dst_dir / "pruning_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\nDone in {time.time() - t0:.1f}s! Sliced {sliced_count} MoE tensors, dropped {dropped_count} tensors. "
        f"New checkpoint size: {total_size / (1024**3):.2f} GiB across {len(kept_shards)} shards."
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Shard-by-shard CPU surgical slicer for Qwen4-35B-A3B.")
    parser.add_argument("--src", type=Path, default=None, help="Path to local BF16 HF checkpoint directory.")
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="HF Hub repo ID for single-shard streaming (e.g. Qwen/Qwen4-35B-A3B).",
    )
    parser.add_argument("--dst", type=Path, required=True, help="Output directory for pruned checkpoint.")
    parser.add_argument("--saliency", type=Path, required=True, help="REAP saliency JSON from Stage 3.")
    parser.add_argument("--prune-ratio", type=float, required=True, help="Fraction of experts to prune (e.g. 0.50).")
    parser.add_argument("--metric", choices=["reap", "weighted_ean_sum", "expert_frequency"], default="reap")
    parser.add_argument("--keep-vision", action="store_true", help="Keep vision encoder weights.")
    parser.add_argument("--keep-mtp", action="store_true", help="Keep MTP speculative head weights.")
    parser.add_argument(
        "--delete-cache-shard",
        action="store_true",
        help="When using --repo-id, delete each downloaded raw BF16 shard immediately after slicing.",
    )
    parser.add_argument("--resume", action="store_true", help="Skip shards already written in --dst.")
    args = parser.parse_args()

    prune_safetensors_checkpoint(
        src_dir=args.src,
        dst_dir=args.dst,
        saliency_path=args.saliency,
        prune_ratio=args.prune_ratio,
        metric=args.metric,
        strip_vision=not args.keep_vision,
        strip_mtp=not args.keep_mtp,
        repo_id=args.repo_id,
        delete_cache_shard=args.delete_cache_shard,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
