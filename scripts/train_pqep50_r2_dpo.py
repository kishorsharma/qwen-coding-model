#!/usr/bin/env python3
"""
Stage 6.3 — Round 2 Pure-BF16 DPO + RPO Refinement Trainer for `PQEP50-v2`.

Loads a Stage 6.2 `PQEP50-SFT` healing checkpoint (`peft_adapter/` + `moe_lora_and_routers.safetensors`)
on top of the Pure-BF16 `PQEP50` base with:
  - Native 0-VRAM CPU PLE lookup (`ple_embedding` on CPU RAM)
  - Blackwell `torch._grouped_mm` 3D MoE Expert LoRA (`FastMoELoRAExperts`)
  - Unfrozen MoE router gates (`mlp.gate.weight`)
  - Zero-extra-VRAM exact DPO: precomputes `(ref_logp_chosen, ref_logp_rejected)` once under
    `torch.no_grad()` so we NEVER load a second 35B reference model in VRAM!
  - RPO (DPO + `rpo_alpha * NLL_chosen`) loss prevents reward hacking & keeps code syntax razor sharp.
  - Saves in the exact same Stage 6.2 checkpoint layout so `merge_pqep50_bf16.py` merges losslessly!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse exact battle-tested primitives from Stage 6.2 trainer
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_pqep50_bf16 import (  # noqa: E402
    FastMoELoRAExperts,
    attach_moe_expert_lora,
    build_assistant_only_labels,
    save_healing_checkpoint,
)

DEFAULT_SYSTEM = (
    "You are an expert Python software engineer. Write complete, clean, bug-free Python code "
    "that satisfies every specification and edge case. Return your solution inside a single "
    "```python ... ``` code block."
)


def compute_sequence_logprob_chunked(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute exact `(sum_logprob, mean_nll)` over supervised assistant tokens (`labels != -100`)
    using 1,024-token chunked `lm_head` projection (saves ~30 GiB VRAM on Qwen4's 248K vocab).
    """
    inner = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
    backbone = inner.model
    lm_head = inner.lm_head

    out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = out.last_hidden_state[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_y = shift_labels.reshape(-1)
    valid_mask = flat_y != -100
    valid_h = flat_h[valid_mask]
    valid_y = flat_y[valid_mask]
    n_valid = valid_y.numel()
    if n_valid == 0:
        z = flat_h.sum() * 0.0
        return z, z

    def _chunk_nll_sum(h_c: torch.Tensor, y_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c).float()
        return F.cross_entropy(logits_c, y_c, reduction="sum")

    nll_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        if torch.is_grad_enabled():
            c_nll = torch.utils.checkpoint.checkpoint(
                _chunk_nll_sum, valid_h[start:end], valid_y[start:end], use_reentrant=False
            )
        else:
            c_nll = _chunk_nll_sum(valid_h[start:end], valid_y[start:end])
        nll_sum = nll_sum + c_nll

    sum_logprob = -nll_sum
    mean_nll = nll_sum / float(n_valid)
    return sum_logprob, mean_nll


def dpo_rpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    chosen_mean_nll: torch.Tensor,
    beta: float = 0.1,
    rpo_alpha: float = 0.1,
) -> Tuple[torch.Tensor, float, float]:
    """Exact DPO + RPO-NLL loss. Returns `(loss, reward_margin, accuracy)`."""
    pi_logratios = policy_chosen_logp - policy_rejected_logp
    ref_logratios = ref_chosen_logp - ref_rejected_logp
    logits = beta * (pi_logratios - ref_logratios)
    dpo_l = -F.logsigmoid(logits)
    total_l = dpo_l + rpo_alpha * chosen_mean_nll
    margin = float(logits.detach().item())
    acc = 1.0 if margin > 0.0 else 0.0
    return total_l, margin, acc


def load_stage62_checkpoint_for_dpo(
    model_dir: Path,
    sft_ckpt_dir: Path,
) -> nn.Module:
    """Load base BF16 PQEP50 (0-VRAM CPU PLE) + Stage 6.2 PEFT LoRA + FastMoELoRAExperts + routers."""
    from accelerate.hooks import remove_hook_from_module
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    tc = getattr(cfg, "text_config", cfg)
    ple_layers = getattr(tc, "ple_layer_ids", [1]) or [1]

    device_map: Dict[str, Any] = {"": 0}
    ple_prefixes = set()
    idx_file = Path(model_dir) / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
        for k in wmap:
            m_ple = re.match(r"^(.*\.ple\.ple_embedding)(?:\.|$)", k)
            if m_ple:
                ple_prefixes.add(m_ple.group(1))
    for lid in ple_layers:
        for cand_lid in (lid, max(0, lid - 1)):
            ple_prefixes.add(f"model.language_model.layers.{cand_lid}.ple.ple_embedding")
            ple_prefixes.add(f"model.layers.{cand_lid}.ple.ple_embedding")
    for pref in sorted(ple_prefixes):
        device_map[pref] = "cpu"

    print(f"[DPO Model] Loading BF16 PQEP50 from {model_dir} + Stage 6.2 adapter {sft_ckpt_dir}...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        device_map=device_map,
        attn_implementation="sdpa",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    base_model.config.use_cache = False
    for p in base_model.parameters():
        p.requires_grad_(False)

    # Strip ALL Accelerate dispatch hooks and hf_device_map so PEFT never re-dispatches
    # `embed_tokens` or other GPU layers to CPU; keep ONLY `ple.ple_embedding.ngram_embedding` on CPU.
    remove_hook_from_module(base_model, recurse=True)
    if hasattr(base_model, "hf_device_map"):
        delattr(base_model, "hf_device_map")

    for mod_name, mod in base_model.named_modules():
        if mod_name.endswith(".ple.ple_embedding"):
            for bname, buf in list(mod.named_buffers(recurse=False)):
                setattr(mod, bname, buf.to("cuda:0"))
            if hasattr(mod, "ngram_embedding"):
                mod.ngram_embedding.to("cpu")

    # Sanity check: ensure embed_tokens and lm_head are on CUDA
    for check_name, check_p in base_model.named_parameters():
        if ".ple.ple_embedding.ngram_embedding" not in check_name and check_p.device.type != "cuda":
            raise RuntimeError(f"Unexpected CPU parameter before PEFT load: {check_name} on {check_p.device}")

    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # 1. Load Stage 6.2 PEFT Linear LoRA directly (no accelerate.dispatch_model!)
    peft_dir = sft_ckpt_dir / "peft_adapter"
    lora_cfg = LoraConfig.from_pretrained(str(peft_dir))
    lora_cfg.inference_mode = False
    model = get_peft_model(base_model, lora_cfg)
    peft_st = peft_dir / "adapter_model.safetensors"
    peft_sd = (
        load_file(str(peft_st), device="cpu")
        if peft_st.exists()
        else torch.load(str(peft_dir / "adapter_model.bin"), map_location="cpu", weights_only=True)
    )
    set_peft_model_state_dict(model, peft_sd)
    n_peft_lora = 0
    for pname, p in model.named_parameters():
        if "lora_" in pname:
            if p.device.type != "cuda":
                p.data = p.data.to(device="cuda:0", dtype=torch.bfloat16)
            p.requires_grad_(True)
            n_peft_lora += 1
    print(f"  Restored {n_peft_lora} PEFT Linear LoRA tensors on cuda:0.", flush=True)

    # 2. Load Stage 6.2 FastMoELoRAExperts + unfrozen router gates
    manifest = json.loads((sft_ckpt_dir / "healing_manifest.json").read_text(encoding="utf-8"))
    extra_path = sft_ckpt_dir / "moe_lora_and_routers.safetensors"
    extra_sd = load_file(str(extra_path), device="cpu") if extra_path.exists() else {}

    moe_meta = manifest.get("moe_lora_meta", {})
    if moe_meta:
        first_info = next(iter(moe_meta.values()))
        attach_moe_expert_lora(model, rank=int(first_info["rank"]), alpha=float(first_info["alpha"]))
        loaded_moe = 0
        for mod_name, mod in model.named_modules():
            if isinstance(mod, FastMoELoRAExperts):
                clean = re.sub(r"^base_model\.model\.", "", mod_name)
                for proj_key, attr_a, attr_b in (
                    (f"{clean}.gate_up_proj", "gate_up_lora_A", "gate_up_lora_B"),
                    (f"{clean}.down_proj", "down_lora_A", "down_lora_B"),
                ):
                    if f"{proj_key}.lora_A" in extra_sd:
                        with torch.no_grad():
                            getattr(mod, attr_a).copy_(extra_sd[f"{proj_key}.lora_A"].to(device="cuda:0", dtype=torch.bfloat16))
                            getattr(mod, attr_b).copy_(extra_sd[f"{proj_key}.lora_B"].to(device="cuda:0", dtype=torch.bfloat16))
                        loaded_moe += 1
        print(f"  Restored {loaded_moe} 3D MoE Expert LoRA pairs.", flush=True)

    loaded_rtr = 0
    for pname, p in model.named_parameters():
        if ".mlp.gate.weight" in pname and "lora_" not in pname:
            clean = re.sub(r"^base_model\.model\.", "", pname)
            if clean in extra_sd:
                with torch.no_grad():
                    p.copy_(extra_sd[clean].to(device=p.device, dtype=p.dtype))
                p.requires_grad_(True)
                loaded_rtr += 1
    print(f"  Restored & unfroze {loaded_rtr} MoE router gates.", flush=True)

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model


def encode_pair_side(
    tokenizer: Any,
    prompt: str,
    reasoning: str,
    content: str,
    max_seq_len: int,
    im_start_id: int,
    im_end_id: int,
    asst_pref: List[int],
) -> Optional[Tuple[List[int], List[int]]]:
    asst_msg: Dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        asst_msg["reasoning_content"] = reasoning
    msgs = [
        {"role": "system", "content": DEFAULT_SYSTEM},
        {"role": "user", "content": prompt},
        asst_msg,
    ]
    is_think = bool(reasoning)
    rendered = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False, enable_thinking=is_think
    )
    ids = tokenizer.encode(rendered, add_special_tokens=False)[:max_seq_len]
    labels = build_assistant_only_labels(ids, im_start_id, im_end_id, asst_pref)
    if sum(1 for x in labels if x != -100) < 8:
        return None
    return ids, labels


def run_dpo(args: argparse.Namespace) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_pref = tokenizer.encode("assistant\n", add_special_tokens=False)

    # 1. Load & tokenize verify_correct_pairs.jsonl
    pairs: List[Dict[str, Any]] = []
    with args.pairs_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ch = encode_pair_side(
                tokenizer, r["prompt"], r.get("chosen_reasoning", ""), r["chosen_content"],
                args.max_seq_len, im_start_id, im_end_id, asst_pref,
            )
            rj = encode_pair_side(
                tokenizer, r["prompt"], r.get("rejected_reasoning", ""), r["rejected_content"],
                args.max_seq_len, im_start_id, im_end_id, asst_pref,
            )
            if ch and rj:
                pairs.append({"id": r.get("id", ""), "chosen": ch, "rejected": rj})
            if args.max_pairs and len(pairs) >= args.max_pairs:
                break
    print(f"[DPO] Loaded {len(pairs):,} verified (chosen, rejected) coding pairs.", flush=True)
    assert len(pairs) > 0, "No valid DPO pairs found!"

    # 2. Load Stage 6.2 SFT model
    model = load_stage62_checkpoint_for_dpo(args.model_dir, args.sft_ckpt_dir)

    # 3. Cache exact reference logprobs ONCE under no_grad (0 extra VRAM!)
    t_ref = time.time()
    model.eval()
    ref_cache: List[Tuple[float, float]] = []
    with torch.no_grad():
        for idx, pr in enumerate(pairs):
            c_ids, c_lbl = pr["chosen"]
            r_ids, r_lbl = pr["rejected"]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                c_lp, _ = compute_sequence_logprob_chunked(
                    model,
                    torch.tensor([c_ids], device="cuda:0"),
                    torch.ones((1, len(c_ids)), dtype=torch.long, device="cuda:0"),
                    torch.tensor([c_lbl], device="cuda:0"),
                )
                r_lp, _ = compute_sequence_logprob_chunked(
                    model,
                    torch.tensor([r_ids], device="cuda:0"),
                    torch.ones((1, len(r_ids)), dtype=torch.long, device="cuda:0"),
                    torch.tensor([r_lbl], device="cuda:0"),
                )
            ref_cache.append((float(c_lp.item()), float(r_lp.item())))
            if (idx + 1) % 100 == 0 or (idx + 1) == len(pairs):
                print(f"  [RefCache] {idx + 1}/{len(pairs)} cached ({time.time() - t_ref:.1f}s)", flush=True)

    # 4. Run Round 2 DPO + RPO refinement
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    total_steps = max(1, int(math.ceil((len(pairs) * args.epochs) / args.grad_accum)))
    warmup = max(2, int(total_steps * 0.08))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.train()

    indices = list(range(len(pairs)))
    step = 0
    for ep in range(int(math.ceil(args.epochs))):
        random.shuffle(indices)
        ptr = 0
        while ptr < len(indices) and step < total_steps:
            batch_idxs = indices[ptr : ptr + args.grad_accum]
            ptr += args.grad_accum
            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            margin_acc = 0.0
            acc_sum = 0.0
            t_s = time.time()

            for pi in batch_idxs:
                pr = pairs[pi]
                ref_c, ref_r = ref_cache[pi]
                c_ids, c_lbl = pr["chosen"]
                r_ids, r_lbl = pr["rejected"]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pol_c, ch_nll = compute_sequence_logprob_chunked(
                        model,
                        torch.tensor([c_ids], device="cuda:0"),
                        torch.ones((1, len(c_ids)), dtype=torch.long, device="cuda:0"),
                        torch.tensor([c_lbl], device="cuda:0"),
                    )
                    pol_r, _ = compute_sequence_logprob_chunked(
                        model,
                        torch.tensor([r_ids], device="cuda:0"),
                        torch.ones((1, len(r_ids)), dtype=torch.long, device="cuda:0"),
                        torch.tensor([r_lbl], device="cuda:0"),
                    )
                    loss_i, m_i, a_i = dpo_rpo_loss(
                        pol_c, pol_r,
                        torch.tensor(ref_c, device="cuda:0"),
                        torch.tensor(ref_r, device="cuda:0"),
                        ch_nll,
                        beta=args.beta,
                        rpo_alpha=args.rpo_alpha,
                    )
                (loss_i / float(len(batch_idxs))).backward()
                loss_acc += float(loss_i.item()) / float(len(batch_idxs))
                margin_acc += m_i / float(len(batch_idxs))
                acc_sum += a_i / float(len(batch_idxs))

            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            optimizer.step()
            scheduler.step()
            step += 1
            print(
                f"  [DPO] step {step:3d}/{total_steps} | loss={loss_acc:.4f} | margin={margin_acc:+.3f} | "
                f"pref_acc={100*acc_sum:.1f}% | gnorm={gnorm:.2f} | lr={scheduler.get_last_lr()[0]:.2e} | {time.time()-t_s:.1f}s",
                flush=True,
            )

    save_healing_checkpoint(
        model,
        args.out_dir / "final_dpo",
        step=step,
        meta={"stage": "6.3_r2_dpo", "pairs": len(pairs), "beta": args.beta, "rpo_alpha": args.rpo_alpha},
    )
    print(f"[Done] Stage 6.3 Round-2 DPO complete -> {args.out_dir / 'final_dpo'}", flush=True)


def run_self_test() -> None:
    print("[SelfTest] Running Stage 6.3 Round-2 DPO/RPO math unit tests...")
    pc = torch.tensor(-10.0, requires_grad=True)
    pr = torch.tensor(-12.0, requires_grad=True)
    rc = torch.tensor(-11.0)
    rr = torch.tensor(-11.5)
    nll = torch.tensor(0.5, requires_grad=True)
    loss, margin, acc = dpo_rpo_loss(pc, pr, rc, rr, nll, beta=0.1, rpo_alpha=0.1)
    assert abs(margin - 0.15) < 1e-5 and acc == 1.0
    loss.backward()
    assert pc.grad is not None and pc.grad.item() < 0  # pushes chosen logprob UP
    assert pr.grad is not None and pr.grad.item() > 0  # pushes rejected logprob DOWN
    print(f"  1/1 DPO+RPO loss ({loss.item():.4f}), margin ({margin:+.3f}) & grad signs: PASS")
    print("[SelfTest] ALL CHECKS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6.3 Round-2 Pure-BF16 DPO/RPO Trainer.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--sft-ckpt-dir", type=Path, default=None)
    parser.add_argument("--pairs-file", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-seq-len", type=int, default=6144)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--rpo-alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not (args.model_dir and args.sft_ckpt_dir and args.pairs_file and args.out_dir):
        parser.error("--model-dir, --sft-ckpt-dir, --pairs-file, and --out-dir are required unless --self-test is set.")

    run_dpo(args)


if __name__ == "__main__":
    main()
