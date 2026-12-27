#!/usr/bin/env python3
"""
Stage 2/3: Memory-Efficient REAP Saliency & Routing Profiler for Qwen4-35B-A3B.

Supports BOTH Track A (Flagship FP8 / BF16 Ground Truth) and Track B (PQEP Low-Bit Study):
  - Directly wraps `Qwen4MoeTextExperts.forward` (32x faster than dense 256-expert observers
    and uses near-zero extra VRAM because only the top-8 routed experts per token are scored).
  - Computes all 6 Cerebras REAP metrics per layer x per expert (in float64 accumulators):
      1. expert_frequency              : |T_{l,e}| (number of routed tokens)
      2. weighted_expert_frequency_sum : sum_{t in T} g_{l,e}(x_t)
      3. ean_sum                       : sum_{t in T} ||f_{l,e}(x_t)||_2
      4. ean_mean                      : ean_sum / max(freq, 1)
      5. weighted_ean_sum              : sum_{t in T} g_{l,e}(x_t) * ||f_{l,e}(x_t)||_2
      6. reap (Cerebras exact formula) : weighted_ean_sum / max(freq, 1)
  - Also records per-domain breakdowns (python/typescript/agentic/sql/debugging/general)
    so we can generate domain specialization heatmaps across all 40 layers.
  - Supports `--precision fp8 | bf16 | int4 | sim2bit | sim1.5bit` for Track A & Track B.

Usage (on Colab A100/H100 or Kaggle T4):
  python3 scripts/profile_reap.py \
      --model Qwen/Qwen4-35B-A3B-FP8 \
      --precision fp8 \
      --calib data/calibration/coding_calib_v1_1024.jsonl \
      --max-seq-len 1024 \
      --out results/saliency_qwen4_fp8.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _rank_average_ties(values: Sequence[float]) -> List[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    rx = _rank_average_ties(x)
    ry = _rank_average_ties(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def compute_snapshot_convergence(
    prev_reap: Dict[int, List[float]],
    curr_reap: Dict[int, List[float]],
) -> Dict[str, float]:
    """
    Compare two per-layer REAP snapshots (e.g., at sample N-512 vs sample N)
    to measure ranking stability across all MoE layers.
    """
    layer_ids = sorted(set(prev_reap.keys()) & set(curr_reap.keys()))
    if not layer_ids:
        return {"mean_spearman": 0.0, "top50_overlap_pct": 0.0, "top75_overlap_pct": 0.0}

    rhos = []
    ov50 = []
    ov75 = []
    for l_idx in layer_ids:
        p = prev_reap[l_idx]
        c = curr_reap[l_idx]
        n = len(p)
        rhos.append(_spearman_corr(p, c))
        k50 = max(1, n // 2)
        k75 = max(1, int(round(n * 0.75)))
        p50 = set(sorted(range(n), key=lambda i: (p[i], -i), reverse=True)[:k50])
        c50 = set(sorted(range(n), key=lambda i: (c[i], -i), reverse=True)[:k50])
        p75 = set(sorted(range(n), key=lambda i: (p[i], -i), reverse=True)[:k75])
        c75 = set(sorted(range(n), key=lambda i: (c[i], -i), reverse=True)[:k75])
        ov50.append(100.0 * len(p50 & c50) / k50)
        ov75.append(100.0 * len(p75 & c75) / k75)

    return {
        "mean_spearman": round(sum(rhos) / len(rhos), 6),
        "top50_overlap_pct": round(sum(ov50) / len(ov50), 3),
        "top75_overlap_pct": round(sum(ov75) / len(ov75), 3),
    }


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically so Colab disconnects never corrupt checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def load_calibration_jsonl(path: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if max_samples is not None and len(records) >= max_samples:
                break
    return records


def dequant_fp8_blockwise(w, scale_inv, target_dtype, block_size: int = 128):
    """
    Dequantize a single 2D FP8 weight slice `[out_dim, in_dim]` using Qwen4-FP8's
    `weight_block_size=[128, 128]` inverse scale tensor `[ceil(out/128), ceil(in/128)]`.
    Runs cleanly on both A100 and H100 (no H100-only FP8 GEMM kernel required).
    """
    wf = w.to(target_dtype)
    if scale_inv is None:
        return wf
    s = scale_inv.to(target_dtype)
    if s.ndim == 0 or s.numel() == 1:
        return wf * s
    # Expand each [128, 128] block scale to match weight dimensions
    s_exp = s.repeat_interleave(block_size, dim=-2).repeat_interleave(block_size, dim=-1)
    s_exp = s_exp[: wf.shape[-2], : wf.shape[-1]]
    return wf * s_exp


def fake_quantize_tensor_per_channel(w, bits: float):
    """
    Lightweight symmetric per-row fake quantization for Track B PQEP simulation
    (keeps routers & attention in high precision while quantizing routed experts).
    - bits=2.0 -> 4 levels (-1.5, -0.5, +0.5, +1.5)
    - bits=1.5 -> ternary (-1, 0, +1) AbsMean (BitNet 1.58-bit style)
    """
    import torch

    orig_dtype = w.dtype
    wf = w.float()
    if bits <= 1.6:
        scale = wf.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        q = (wf / scale).round().clamp(-1.0, 1.0)
        return (q * scale).to(orig_dtype)
    qmax = (2 ** (int(round(bits)) - 1)) - 1
    if qmax < 1:
        qmax = 1
    scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
    q = (wf / scale).round().clamp(-qmax, qmax)
    return (q * scale).to(orig_dtype)


class Qwen4ReapProfiler:
    """
    Wraps `Qwen4MoeTextExperts` modules in-place to record exact Cerebras REAP metrics
    with zero dense `[num_experts, seq_len, hidden_dim]` memory blowup.
    """

    def __init__(self, model, num_experts: int, fake_quant_bits: Optional[float] = None):
        import torch

        self.model = model
        self.num_experts = num_experts
        self.fake_quant_bits = fake_quant_bits
        self.current_domain: str = "all"
        self.current_valid_mask: Optional[Any] = None

        self.layers: Dict[int, Dict[str, Any]] = {}
        self.domain_freq: Dict[str, Dict[int, Any]] = defaultdict(dict)
        self.domain_weighted_ean: Dict[str, Dict[int, Any]] = defaultdict(dict)
        self._orig_forwards: List[tuple] = []

        # Discover all Qwen4MoeTextExperts layers
        experts_found = 0
        for name, mod in model.named_modules():
            cls_name = mod.__class__.__name__
            if cls_name == "Qwen4MoeTextExperts" or (
                hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj") and "mtp" not in name
            ):
                layer_idx = self._parse_layer_idx(name, experts_found)
                self._init_layer_state(layer_idx, torch)
                self._wrap_experts_module(mod, layer_idx, torch)
                experts_found += 1

        if experts_found == 0:
            raise RuntimeError(
                "No Qwen4MoeTextExperts modules found! Check transformers version (>=5.26) and model class."
            )
        print(f"[REAP Profiler] Attached exact routed-token hooks to {experts_found} MoE layers.")

    @staticmethod
    def _parse_layer_idx(name: str, fallback: int) -> int:
        for part in name.split("."):
            if part.isdigit():
                return int(part)
        return fallback

    def _init_layer_state(self, layer_idx: int, torch) -> None:
        self.layers[layer_idx] = {
            "total_tokens": 0,
            "expert_frequency": torch.zeros(self.num_experts, dtype=torch.int64),
            "weighted_expert_frequency_sum": torch.zeros(self.num_experts, dtype=torch.float64),
            "ean_sum": torch.zeros(self.num_experts, dtype=torch.float64),
            "weighted_ean_sum": torch.zeros(self.num_experts, dtype=torch.float64),
            "max_activations": torch.zeros(self.num_experts, dtype=torch.float32),
        }

    def _ensure_domain_buffers(self, domain: str, layer_idx: int, torch) -> None:
        if layer_idx not in self.domain_freq[domain]:
            self.domain_freq[domain][layer_idx] = torch.zeros(self.num_experts, dtype=torch.int64)
            self.domain_weighted_ean[domain][layer_idx] = torch.zeros(self.num_experts, dtype=torch.float64)

    def _wrap_experts_module(self, mod, layer_idx: int, torch) -> None:
        import torch.nn.functional as F

        orig_forward = mod.forward
        self._orig_forwards.append((mod, orig_forward))
        profiler = self

        def profiled_forward(hidden_states, top_k_index, top_k_weights):
            # hidden_states: (total_tokens, hidden_dim)
            # top_k_index  : (total_tokens, top_k)
            # top_k_weights: (total_tokens, top_k)
            final_hidden_states = torch.zeros_like(hidden_states)
            valid_mask = profiler.current_valid_mask
            domain = profiler.current_domain
            profiler._ensure_domain_buffers(domain, layer_idx, torch)

            with torch.no_grad():
                n_exp = mod.num_experts
                expert_mask = F.one_hot(top_k_index, num_classes=n_exp + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

                state = profiler.layers[layer_idx]
                if valid_mask is not None:
                    valid_mask_dev = valid_mask.to(hidden_states.device)
                    state["total_tokens"] += int(valid_mask_dev.sum().item())
                else:
                    valid_mask_dev = None
                    state["total_tokens"] += int(hidden_states.shape[0])

                for e_tensor in expert_hit:
                    e = int(e_tensor[0].item())
                    if e == n_exp:
                        continue
                    top_k_pos, token_idx = torch.where(expert_mask[e])
                    current_state = hidden_states[token_idx]

                    if hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
                        w_gu = mod.gate_up_proj[e]
                        w_dn = mod.down_proj[e]
                        gu_scale = getattr(mod, "gate_up_proj_scale_inv", None)
                        dn_scale = getattr(mod, "down_proj_scale_inv", None)
                        if w_gu.dtype != current_state.dtype or gu_scale is not None:
                            w_gu = dequant_fp8_blockwise(
                                w_gu,
                                gu_scale[e] if gu_scale is not None else None,
                                current_state.dtype,
                            )
                        if w_dn.dtype != current_state.dtype or dn_scale is not None:
                            w_dn = dequant_fp8_blockwise(
                                w_dn,
                                dn_scale[e] if dn_scale is not None else None,
                                current_state.dtype,
                            )
                        if profiler.fake_quant_bits is not None:
                            w_gu = fake_quantize_tensor_per_channel(w_gu, profiler.fake_quant_bits)
                            w_dn = fake_quantize_tensor_per_channel(w_dn, profiler.fake_quant_bits)

                        gate, up = F.linear(current_state, w_gu).chunk(2, dim=-1)
                        act = mod.act_fn(gate) * up
                        unweighted_out = F.linear(act, w_dn)
                    else:
                        # Unfused per-expert ModuleList fallback (handles FP8Linear / BNB4bit natively)
                        expert_mod = mod[e]
                        unweighted_out = expert_mod(current_state)
                    weights_e = top_k_weights[token_idx, top_k_pos]

                    # Filter out padding tokens for metric accumulation
                    if valid_mask_dev is not None:
                        keep = valid_mask_dev[token_idx]
                        out_valid = unweighted_out[keep]
                        w_valid = weights_e[keep]
                    else:
                        out_valid = unweighted_out
                        w_valid = weights_e

                    if out_valid.numel() > 0:
                        norms = torch.linalg.norm(out_valid.float(), dim=-1)
                        wf = w_valid.float()
                        w_ean = (norms * wf).sum().item()
                        cnt = int(out_valid.shape[0])

                        state["expert_frequency"][e] += cnt
                        state["weighted_expert_frequency_sum"][e] += wf.sum().item()
                        state["ean_sum"][e] += norms.sum().item()
                        state["weighted_ean_sum"][e] += w_ean
                        max_val = float(out_valid.float().max().item())
                        if max_val > float(state["max_activations"][e].item()):
                            state["max_activations"][e] = max_val

                        profiler.domain_freq[domain][layer_idx][e] += cnt
                        profiler.domain_weighted_ean[domain][layer_idx][e] += w_ean

                    weighted_out = unweighted_out * weights_e.unsqueeze(-1)
                    final_hidden_states.index_add_(
                        0, token_idx, weighted_out.to(final_hidden_states.dtype)
                    )

            return final_hidden_states

        mod.forward = profiled_forward

    def restore(self) -> None:
        for mod, orig_forward in self._orig_forwards:
            mod.forward = orig_forward
        self._orig_forwards.clear()

    def get_reap_snapshot(self) -> Dict[int, List[float]]:
        snap: Dict[int, List[float]] = {}
        for layer_idx in sorted(self.layers.keys()):
            st = self.layers[layer_idx]
            freq = st["expert_frequency"].tolist()
            w_ean = st["weighted_ean_sum"].tolist()
            snap[layer_idx] = [
                w_ean[i] / freq[i] if freq[i] > 0 else 0.0 for i in range(self.num_experts)
            ]
        return snap

    def load_from_dict(self, payload: Dict[str, Any]) -> int:
        """Restore exact float64 accumulators & per-domain buffers from a saved checkpoint."""
        import torch

        layers_in = payload.get("layers", {})
        for l_str, l_data in layers_in.items():
            l_idx = int(l_str)
            if l_idx not in self.layers:
                continue
            st = self.layers[l_idx]
            st["total_tokens"] = int(l_data["total_tokens"])
            st["expert_frequency"] = torch.tensor(l_data["expert_frequency"], dtype=torch.int64)
            st["weighted_expert_frequency_sum"] = torch.tensor(
                l_data["weighted_expert_frequency_sum"], dtype=torch.float64
            )
            st["ean_sum"] = torch.tensor(l_data["ean_sum"], dtype=torch.float64)
            st["weighted_ean_sum"] = torch.tensor(l_data["weighted_ean_sum"], dtype=torch.float64)
            st["max_activations"] = torch.tensor(l_data["max_activations"], dtype=torch.float32)

        for dom, dom_layers in payload.get("by_domain", {}).items():
            for l_str, d_data in dom_layers.items():
                l_idx = int(l_str)
                freq_list = d_data["expert_frequency"]
                if "weighted_ean_sum" in d_data:
                    w_list = d_data["weighted_ean_sum"]
                else:
                    reap_list = d_data["reap"]
                    w_list = [reap_list[i] * freq_list[i] for i in range(len(freq_list))]
                self.domain_freq[dom][l_idx] = torch.tensor(freq_list, dtype=torch.int64)
                self.domain_weighted_ean[dom][l_idx] = torch.tensor(w_list, dtype=torch.float64)

        return int(payload.get("metadata", {}).get("processed_samples", payload.get("metadata", {}).get("num_samples", 0)))

    def export_dict(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        layers_out: Dict[str, Any] = {}
        dead_total = 0
        for layer_idx in sorted(self.layers.keys()):
            st = self.layers[layer_idx]
            freq = st["expert_frequency"].tolist()
            w_freq = st["weighted_expert_frequency_sum"].tolist()
            ean_sum = st["ean_sum"].tolist()
            w_ean_sum = st["weighted_ean_sum"].tolist()
            reap = [w_ean_sum[i] / freq[i] if freq[i] > 0 else 0.0 for i in range(self.num_experts)]
            ean_mean = [ean_sum[i] / freq[i] if freq[i] > 0 else 0.0 for i in range(self.num_experts)]
            dead_in_layer = sum(1 for c in freq if c == 0)
            dead_total += dead_in_layer

            layers_out[str(layer_idx)] = {
                "total_tokens": st["total_tokens"],
                "dead_experts": dead_in_layer,
                "expert_frequency": freq,
                "weighted_expert_frequency_sum": w_freq,
                "ean_sum": ean_sum,
                "ean_mean": ean_mean,
                "weighted_ean_sum": w_ean_sum,
                "reap": reap,
                "max_activations": st["max_activations"].tolist(),
            }

        domains_out: Dict[str, Any] = {}
        for dom in sorted(self.domain_freq.keys()):
            domains_out[dom] = {}
            for layer_idx in sorted(self.domain_freq[dom].keys()):
                f_list = self.domain_freq[dom][layer_idx].tolist()
                w_list = self.domain_weighted_ean[dom][layer_idx].tolist()
                domains_out[dom][str(layer_idx)] = {
                    "expert_frequency": f_list,
                    "weighted_ean_sum": w_list,
                    "reap": [w_list[i] / f_list[i] if f_list[i] > 0 else 0.0 for i in range(self.num_experts)],
                }

        return {
            "metadata": {
                **metadata,
                "num_layers": len(self.layers),
                "num_experts": self.num_experts,
                "total_dead_expert_slots": dead_total,
                "total_expert_slots": len(self.layers) * self.num_experts,
            },
            "layers": layers_out,
            "by_domain": domains_out,
        }


def load_qwen4_model(
    model_id: str,
    precision: str,
    max_gpu_gb: Optional[int] = None,
    max_cpu_gb: Optional[int] = None,
    offload_dir: Optional[str] = None,
):
    import torch
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat")
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    fake_quant_bits = None

    load_kwargs: Dict[str, Any] = {"device_map": "auto"}
    if max_gpu_gb is not None or max_cpu_gb is not None:
        max_mem: Dict[Any, str] = {}
        if max_gpu_gb is not None:
            max_mem[0] = f"{max_gpu_gb}GiB"
        if max_cpu_gb is not None:
            max_mem["cpu"] = f"{max_cpu_gb}GiB"
        load_kwargs["max_memory"] = max_mem
    if offload_dir:
        Path(offload_dir).mkdir(parents=True, exist_ok=True)
        load_kwargs["offload_folder"] = offload_dir
        load_kwargs["offload_buffers"] = True

    if precision == "fp8":
        model = Qwen4MoeForCausalLM.from_pretrained(model_id, dtype="auto", **load_kwargs)
    elif precision == "bf16":
        model = Qwen4MoeForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **load_kwargs)
    elif precision == "int4":
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        model = Qwen4MoeForCausalLM.from_pretrained(model_id, quantization_config=bnb, **load_kwargs)
    elif precision in ("sim2bit", "sim1.5bit"):
        fake_quant_bits = 2.0 if precision == "sim2bit" else 1.5
        model = Qwen4MoeForCausalLM.from_pretrained(model_id, dtype="auto", **load_kwargs)
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    model.eval()
    return model, tokenizer, fake_quant_bits


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Qwen4-35B-A3B REAP saliency & routing stats.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument(
        "--precision",
        choices=["fp8", "bf16", "int4", "sim2bit", "sim1.5bit"],
        default="fp8",
    )
    parser.add_argument("--calib", type=Path, required=True, help="Frozen calibration JSONL path.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-gpu-gb", type=int, default=None, help="Optional max VRAM GiB for device_map='auto' (e.g. 20 on L4).")
    parser.add_argument("--max-cpu-gb", type=int, default=None, help="Optional max CPU RAM GiB for device_map='auto' (e.g. 46 on L4).")
    parser.add_argument("--offload-dir", type=str, default="/tmp/qwen4_offload", help="Disk offload fallback dir if needed.")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=512,
        help="Atomically save checkpoint & log convergence every N samples (0 = only at end).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume seamlessly from an existing partial JSON at --out.",
    )
    parser.add_argument(
        "--stop-on-converge",
        type=float,
        default=0.0,
        help="Optional early stop if 2 consecutive checkpoints exceed this Top-50%% overlap %% (e.g. 99.6). 0 = disabled (run all).",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch

    records = load_calibration_jsonl(args.calib, args.max_samples)
    print(f"Loaded {len(records)} calibration sequences from {args.calib}")

    t0 = time.time()
    model, tokenizer, fake_quant_bits = load_qwen4_model(
        args.model,
        args.precision,
        max_gpu_gb=args.max_gpu_gb,
        max_cpu_gb=args.max_cpu_gb,
        offload_dir=args.offload_dir,
    )
    num_experts = getattr(model.config, "num_experts", None) or model.config.text_config.num_experts

    profiler = Qwen4ReapProfiler(model, num_experts=num_experts, fake_quant_bits=fake_quant_bits)
    device = model.get_input_embeddings().weight.device

    start_idx = 0
    prior_elapsed = 0.0
    convergence_history: List[Dict[str, Any]] = []
    prev_snapshot: Optional[Dict[int, List[float]]] = None

    if args.resume and args.out.exists():
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        start_idx = profiler.load_from_dict(existing)
        prior_elapsed = float(existing.get("metadata", {}).get("elapsed_seconds", 0.0))
        convergence_history = list(existing.get("metadata", {}).get("convergence_history", []))
        prev_snapshot = profiler.get_reap_snapshot()
        print(f"[RESUME] Restored {start_idx}/{len(records)} processed samples from {args.out}")

    def build_payload(processed: int, completed: bool) -> Dict[str, Any]:
        return profiler.export_dict(
            metadata={
                "model_id": args.model,
                "precision": args.precision,
                "fake_quant_bits": fake_quant_bits,
                "calib_file": str(args.calib),
                "num_samples": len(records),
                "processed_samples": processed,
                "completed": completed,
                "max_seq_len": args.max_seq_len,
                "elapsed_seconds": round(prior_elapsed + (time.time() - t0), 2),
                "convergence_history": convergence_history,
            }
        )

    processed = start_idx
    consecutive_converged = 0

    try:
        with torch.no_grad():
            for idx in range(start_idx + 1, len(records) + 1):
                rec = records[idx - 1]
                enc = tokenizer(
                    rec["text"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.max_seq_len,
                )
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)

                profiler.current_domain = rec.get("domain", "unknown")
                profiler.current_valid_mask = attn_mask.view(-1).bool()

                _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                processed = idx

                if idx % 32 == 0 or idx == len(records):
                    elapsed = time.time() - t0
                    done_this_run = idx - start_idx
                    print(
                        f"  [{idx:5d}/{len(records)}] session_elapsed={elapsed:.1f}s "
                        f"({done_this_run / max(elapsed, 1e-6):.2f} seq/s)"
                    )

                if args.checkpoint_every > 0 and (idx % args.checkpoint_every == 0) and idx < len(records):
                    curr_snapshot = profiler.get_reap_snapshot()
                    if prev_snapshot is not None:
                        conv = compute_snapshot_convergence(prev_snapshot, curr_snapshot)
                        entry = {"samples": idx, **conv}
                        convergence_history.append(entry)
                        print(
                            f"  [CHECKPOINT @ {idx}] Top-50% overlap={conv['top50_overlap_pct']:.2f}% | "
                            f"Top-75% overlap={conv['top75_overlap_pct']:.2f}% | "
                            f"Spearman={conv['mean_spearman']:.5f}"
                        )
                        if args.stop_on_converge > 0.0 and conv["top50_overlap_pct"] >= args.stop_on_converge:
                            consecutive_converged += 1
                        else:
                            consecutive_converged = 0
                    else:
                        print(f"  [CHECKPOINT @ {idx}] Initial convergence baseline saved.")
                    prev_snapshot = curr_snapshot
                    atomic_write_json(args.out, build_payload(processed=idx, completed=False))

                    if args.stop_on_converge > 0.0 and consecutive_converged >= 2:
                        print(
                            f"  [CONVERGED] Top-50% overlap >= {args.stop_on_converge}% for 2 consecutive checkpoints. Stopping early!"
                        )
                        break
    finally:
        profiler.restore()

    # Final convergence point if we have a previous snapshot
    if prev_snapshot is not None and processed > start_idx:
        curr_snapshot = profiler.get_reap_snapshot()
        if not convergence_history or convergence_history[-1]["samples"] != processed:
            conv = compute_snapshot_convergence(prev_snapshot, curr_snapshot)
            convergence_history.append({"samples": processed, **conv})

    payload = build_payload(processed=processed, completed=True)
    atomic_write_json(args.out, payload)
    print(f"\nSaved REAP saliency artifact to {args.out} ({processed}/{len(records)} samples)")
    print(
        f"Dead expert slots (0 activations): "
        f"{payload['metadata']['total_dead_expert_slots']} / {payload['metadata']['total_expert_slots']}"
    )


if __name__ == "__main__":
    main()
