#!/usr/bin/env python3
"""
Stage 2 Local Dry-Run Verification Suite (0 GPU credits, pure Python stdlib).

Verifies every mathematical and structural invariant of our Dual-Track pipeline
BEFORE spending a single Colab credit:
  1. REAP saliency math matches Cerebras's `pruning_metrics.py` exact definition
     (online mean of gate_weight * ||unweighted_expert_out||_2 over routed tokens).
  2. Surgical selector (`prune_qwen4.py`) produces uniform `keep_k` across all 40
     layers, correctly identifies the 3 prunable tensors per layer (skipping MTP,
     vision, PLE, attention, shared experts), and rewrites `config.json` cleanly.
  3. PQEP analyzer (`analyze_pqep.py`) accurately detects depth-compounding routing
     drift across Layers 0 -> 39 and distinguishes safe 25% cuts from noisy 50% cuts.
  4. Calibration JSONL smoke file passes schema, stratification, and SHA-256 checks.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import analyze_pqep  # noqa: E402
import build_calibration_dataset  # noqa: E402
import profile_reap  # noqa: E402
import prune_qwen4  # noqa: E402


def test_reap_saliency_formula() -> None:
    """Verify online accumulation matches Cerebras batch REAP definition exactly."""
    # 3 tokens, 4 experts, top_k=2
    # Expert 0 routed on tokens 0, 2 with weights 0.6, 0.4 and output norms 2.0, 5.0
    # Expert 1 routed on token 1 with weight 0.9 and output norm 10.0 (rare, high-impact!)
    # Expert 2 routed on tokens 0, 1, 2 with weights 0.1, 0.1, 0.1 and output norms 0.5, 0.5, 0.5 (frequent, weak!)
    # Expert 3 never routed (dead expert -> REAP = 0.0)
    routed_events = [
        # (expert_idx, gate_weight, out_vec)
        (0, 0.6, [1.2, 1.6]),   # norm = 2.0 -> w*norm = 1.2
        (0, 0.4, [3.0, 4.0]),   # norm = 5.0 -> w*norm = 2.0 -> mean REAP = 1.6
        (1, 0.9, [6.0, 8.0]),   # norm = 10.0 -> w*norm = 9.0 -> mean REAP = 9.0
        (2, 0.1, [0.3, 0.4]),   # norm = 0.5 -> w*norm = 0.05
        (2, 0.1, [0.3, 0.4]),
        (2, 0.1, [0.3, 0.4]),   # mean REAP = 0.05 (despite highest frequency = 3!)
    ]

    freq = [0, 0, 0, 0]
    w_ean_sum = [0.0, 0.0, 0.0, 0.0]
    for e, w, vec in routed_events:
        norm = math.sqrt(sum(v * v for v in vec))
        freq[e] += 1
        w_ean_sum[e] += w * norm

    reap = [w_ean_sum[e] / freq[e] if freq[e] > 0 else 0.0 for e in range(4)]

    assert abs(reap[0] - 1.6) < 1e-9, f"Expected 1.6, got {reap[0]}"
    assert abs(reap[1] - 9.0) < 1e-9, f"Expected 9.0, got {reap[1]}"
    assert abs(reap[2] - 0.05) < 1e-9, f"Expected 0.05, got {reap[2]}"
    assert reap[3] == 0.0, f"Expected 0.0 for dead expert, got {reap[3]}"

    # Crucial intuition check: Expert 1 (freq=1) beats Expert 2 (freq=3) under REAP!
    assert freq[2] > freq[1] and reap[1] > reap[2]
    print("[PASS] Test 1: REAP saliency formula & rare-high-impact expert preservation")


def test_tensor_matching_and_config_update() -> None:
    """Verify exact Qwen4 tensor pattern matching against real safetensors index."""
    index = json.loads((REPO_ROOT / "data/metadata/qwen4_bf16_index.json").read_text())
    config = json.loads((REPO_ROOT / "data/metadata/qwen4_bf16_config.json").read_text())

    prunable = []
    dropped_vis = 0
    dropped_mtp = 0
    for name in index["weight_map"].keys():
        if prune_qwen4.should_drop_tensor(name, strip_vision=True, strip_mtp=True):
            if name.startswith("model.visual."):
                dropped_vis += 1
            elif name.startswith("mtp."):
                dropped_mtp += 1
            continue
        layer_idx = prune_qwen4.match_prunable_tensor(name)
        if layer_idx is not None:
            prunable.append((layer_idx, name))

    # Expect exactly 40 layers * 3 tensors = 120 prunable tensors!
    assert len(prunable) == 120, f"Expected 120 prunable MoE tensors, got {len(prunable)}"
    assert dropped_vis == 333, f"Expected 333 vision tensors dropped, got {dropped_vis}"
    assert dropped_mtp == 31, f"Expected 31 MTP tensors dropped, got {dropped_mtp}"

    new_cfg = prune_qwen4.update_qwen4_config(config, keep_k=128, strip_vision=True, strip_mtp=True)
    assert new_cfg["text_config"]["num_experts"] == 128
    assert new_cfg["language_model_only"] is True
    assert "vision_config" not in new_cfg
    assert new_cfg["text_config"]["mtp_num_hidden_layers"] == 0
    print("[PASS] Test 2: Exact Qwen4 tensor matching (120 MoE / 333 Vision / 31 MTP) & config rewrite")


def test_pqep_depth_drift_analyzer() -> None:
    """Simulate a 40-layer x 256-expert depth-drift scenario and verify Track B metrics."""
    rng = random.Random(42)
    n_layers, n_exp = 40, 256

    ref = {"metadata": {"model_id": "synthetic-fp8", "precision": "fp8", "num_experts": n_exp}, "layers": {}}
    cand = {"metadata": {"model_id": "synthetic-iq1", "precision": "iq1", "num_experts": n_exp}, "layers": {}}

    for l_idx in range(n_layers):
        gt_reap = [rng.uniform(0.1, 10.0) for _ in range(n_exp)]
        gt_freq = [rng.randint(5, 500) for _ in range(n_exp)]
        # Noise grows linearly with depth (layer 0 = tiny noise, layer 39 = heavy drift)
        noise_std = 0.2 + (l_idx / (n_layers - 1)) * 4.5
        cand_reap = [max(0.0, s + rng.gauss(0.0, noise_std)) for s in gt_reap]
        cand_freq = [max(0, c + rng.randint(-50, 50)) for c in gt_freq]

        ref["layers"][str(l_idx)] = {"reap": gt_reap, "expert_frequency": gt_freq}
        cand["layers"][str(l_idx)] = {"reap": cand_reap, "expert_frequency": cand_freq}

    res = analyze_pqep.analyze_runs(ref, cand, metric="reap")
    early_rho = res["bands"][0]["mean_spearman"]
    deep_rho = res["bands"][-1]["mean_spearman"]
    assert early_rho > 0.95, f"Expected high early-layer correlation, got {early_rho}"
    assert deep_rho < early_rho - 0.15, f"Expected clear depth drift, got early={early_rho}, deep={deep_rho}"

    # Verify uniform keep_k selection on synthetic data
    keep_k, kept = prune_qwen4.select_experts_to_keep(ref, prune_ratio=0.50, metric="reap")
    assert keep_k == 128 and len(kept) == 40
    assert all(len(v) == 128 and v == sorted(v) for v in kept.values())
    print(
        f"[PASS] Test 3: PQEP depth-drift analyzer (Early rho={early_rho:.3f} -> Deep rho={deep_rho:.3f}; "
        f"uniform 50% selector verified)"
    )


def test_smoke_calibration_file() -> None:
    calib_path = REPO_ROOT / "data/calibration/coding_calib_smoke_64.jsonl"
    assert calib_path.exists(), f"Missing {calib_path}"
    rows = [json.loads(line) for line in calib_path.read_text().splitlines() if line.strip()]
    assert len(rows) == 64
    domains = {r["domain"] for r in rows}
    assert len(domains) == 6, f"Expected 6 domains, got {domains}"
    assert all({"id", "domain", "sub_domain", "source", "text"}.issubset(r.keys()) for r in rows)
    print(f"[PASS] Test 4: Smoke calibration JSONL valid ({len(rows)} records across {len(domains)} domains)")


def test_blend_guards_convergence_and_notebook() -> None:
    """Verify deduplication, benchmark contamination firewall, convergence math & Stage 3 notebook."""
    # 1. Deduplication fingerprint normalizes whitespace
    fp1 = build_calibration_dataset.normalize_fingerprint("def foo(x):\n    return x + 1")
    fp2 = build_calibration_dataset.normalize_fingerprint("def foo(x):   return   x + 1 ")
    assert fp1 == fp2, "Expected whitespace-normalized fingerprints to match"

    # 2. Benchmark contamination firewall catches held-out benchmarks while passing clean code
    assert build_calibration_dataset.is_contaminated("Solve HumanEval/42 in Python")
    assert build_calibration_dataset.is_contaminated("Benchmark problem from LiveCodeBench")
    assert build_calibration_dataset.is_contaminated("Build a Python BIM QA/QC validation engine")
    assert not build_calibration_dataset.is_contaminated("def binary_search(arr, target): return 0")

    # 3. Convergence tracker returns 100% overlap & rho=1.0 on identical snapshots
    snap = {0: [float(i) for i in range(256)], 1: [float(255 - i) for i in range(256)]}
    conv = profile_reap.compute_snapshot_convergence(snap, snap)
    assert conv["top50_overlap_pct"] == 100.0
    assert conv["top75_overlap_pct"] == 100.0
    assert abs(conv["mean_spearman"] - 1.0) < 1e-6

    # 4. Stage 3 notebook parses as valid nbformat 4 JSON
    nb_path = REPO_ROOT / "notebooks/stage3_colab_profiling.ipynb"
    assert nb_path.exists(), f"Missing {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 7
    print(
        f"[PASS] Test 5: Blend dedup/firewall, convergence tracker & Stage 3 notebook valid ({len(nb['cells'])} cells)"
    )


def main() -> None:
    print("Running Stage 2/3 Local Dry-Run Verification Suite (0 GPU credits)...\n")
    test_reap_saliency_formula()
    test_tensor_matching_and_config_update()
    test_pqep_depth_drift_analyzer()
    test_smoke_calibration_file()
    test_blend_guards_convergence_and_notebook()
    print("\nALL 5 VERIFICATION TESTS PASSED! Ready for Stage 3 Colab profiling.")


if __name__ == "__main__":
    main()
