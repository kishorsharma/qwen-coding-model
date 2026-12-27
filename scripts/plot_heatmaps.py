#!/usr/bin/env python3
"""
Stage 3.1: Publication-Grade REAP Saliency, Domain Specialization,
Calibration Convergence & Track B PQEP Depth-Drift Visualizer.

Generates up to 4 clean figures from Stage 3 profiling JSON artifacts:
  1. reap_saliency_heatmap.png       : 40x256 raw + sorted REAP saliency with 25/40/50/60% cut lines
  2. domain_specialization.png       : Pairwise Top-50% expert overlap matrix across coding domains
  3. pqep_depth_drift.png            : Layer 0 -> 39 Spearman rho, Top-50% overlap & critical casualties
  4. calibration_convergence.png     : Ranking convergence vs. sample count (if convergence_history present)

Usage:
  python3 scripts/plot_heatmaps.py \
      --ref results/saliency_qwen4_fp8.json \
      --cand int4=results/saliency_qwen4_int4.json sim2bit=results/saliency_qwen4_sim2bit.json sim1.5bit=results/saliency_qwen4_sim1.5bit.json \
      --out-dir results/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import analyze_pqep  # noqa: E402


def _import_plotting():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "matplotlib and numpy are required for scripts/plot_heatmaps.py.\n"
            "Install with: pip install matplotlib numpy"
        ) from exc
    return plt, np


def plot_saliency_heatmap(ref_data: Dict, metric: str, out_path: Path) -> None:
    plt, np = _import_plotting()

    layer_ids = sorted(int(k) for k in ref_data["layers"].keys())
    num_layers = len(layer_ids)
    num_experts = int(ref_data["metadata"]["num_experts"])

    raw = np.zeros((num_layers, num_experts), dtype=np.float64)
    sorted_mat = np.zeros((num_layers, num_experts), dtype=np.float64)
    retained_mass = {}

    for row_i, l_idx in enumerate(layer_ids):
        vals = np.array(ref_data["layers"][str(l_idx)][metric], dtype=np.float64)
        vmax = vals.max() if vals.max() > 0 else 1.0
        raw[row_i] = vals / vmax
        s_vals = np.sort(vals)[::-1]
        sorted_mat[row_i] = s_vals / vmax

    # Compute mean % of total saliency mass retained at each pruning cut
    for pct in (25, 40, 50, 60):
        keep_k = max(1, int(round(num_experts * (1.0 - pct / 100.0))))
        masses = []
        for row_i, l_idx in enumerate(layer_ids):
            vals = np.sort(np.array(ref_data["layers"][str(l_idx)][metric], dtype=np.float64))[::-1]
            tot = vals.sum()
            masses.append(100.0 * vals[:keep_k].sum() / tot if tot > 0 else 0.0)
        retained_mass[pct] = float(np.mean(masses))

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)

    im0 = axes[0].imshow(raw, aspect="auto", cmap="inferno", interpolation="nearest", vmin=0.0, vmax=1.0)
    axes[0].set_title(
        f"Qwen4-35B-A3B Normalized {metric.upper()} Saliency Across All {num_layers} Layers × {num_experts} Experts (Raw Expert Index)",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_ylabel("Decoder Layer (0 → 39)")
    axes[0].set_xlabel("Routed Expert Index")
    fig.colorbar(im0, ax=axes[0], fraction=0.02, pad=0.01, label="Layer-Normalized Saliency")

    im1 = axes[1].imshow(sorted_mat, aspect="auto", cmap="viridis", interpolation="nearest", vmin=0.0, vmax=1.0)
    axes[1].set_title(
        "Sorted Per-Layer Expert Saliency (Descending) & Candidate Pruning Cut Lines",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_ylabel("Decoder Layer (0 → 39)")
    axes[1].set_xlabel("Expert Rank Within Layer (0 = Highest Saliency)")

    cut_styles = [
        (25, "#00e5ff", "--"),
        (40, "#ffea00", "-."),
        (50, "#ff5252", "-"),
        (60, "#ffffff", ":"),
    ]
    for pct, color, ls in cut_styles:
        keep_k = max(1, int(round(num_experts * (1.0 - pct / 100.0))))
        axes[1].axvline(
            x=keep_k - 0.5,
            color=color,
            linestyle=ls,
            linewidth=2.0,
            label=f"Prune {pct}% (keep {keep_k}, retains {retained_mass[pct]:.1f}% mass)",
        )
    axes[1].legend(loc="lower right", frameon=True, facecolor="#111111", edgecolor="white", labelcolor="white", fontsize=9)
    fig.colorbar(im1, ax=axes[1], fraction=0.02, pad=0.01, label="Layer-Normalized Saliency")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[PLOT] Saved {out_path}")


def plot_domain_specialization(ref_data: Dict, out_path: Path) -> None:
    plt, np = _import_plotting()

    by_domain = ref_data.get("by_domain", {})
    domains = sorted(by_domain.keys())
    if len(domains) < 2:
        print("[SKIP] Domain specialization plot requires >= 2 domains in `by_domain`.")
        return

    num_experts = int(ref_data["metadata"]["num_experts"])
    keep_k = max(1, num_experts // 2)
    layer_ids = sorted(int(k) for k in ref_data["layers"].keys())

    # Pairwise Top-50% overlap averaged across all layers
    n_dom = len(domains)
    overlap_mat = np.zeros((n_dom, n_dom), dtype=np.float64)
    per_layer_div = []

    for l_idx in layer_ids:
        l_str = str(l_idx)
        top_sets = {}
        for dom in domains:
            if l_str in by_domain[dom]:
                scores = by_domain[dom][l_str]["reap"]
                top_sets[dom] = analyze_pqep.top_k_set(scores, keep_k)
        layer_overlaps = []
        for i, d1 in enumerate(domains):
            for j, d2 in enumerate(domains):
                if d1 in top_sets and d2 in top_sets:
                    ov = 100.0 * len(top_sets[d1] & top_sets[d2]) / keep_k
                    overlap_mat[i, j] += ov / len(layer_ids)
                    if i < j:
                        layer_overlaps.append(ov)
        per_layer_div.append(float(np.mean(layer_overlaps)) if layer_overlaps else 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

    im = axes[0].imshow(overlap_mat, cmap="YlGnBu", vmin=30.0, vmax=100.0)
    axes[0].set_xticks(range(n_dom))
    axes[0].set_yticks(range(n_dom))
    axes[0].set_xticklabels(domains, rotation=35, ha="right", fontsize=9)
    axes[0].set_yticklabels(domains, fontsize=9)
    axes[0].set_title(f"Mean Top-{keep_k} Expert Overlap Across Domains (%)", fontsize=11, fontweight="bold")
    for i in range(n_dom):
        for j in range(n_dom):
            val = overlap_mat[i, j]
            axes[0].text(
                j,
                i,
                f"{val:.1f}%",
                ha="center",
                va="center",
                color="white" if val > 72 else "black",
                fontsize=8,
                fontweight="bold" if i == j else "normal",
            )
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="Top-50% Overlap (%)")

    axes[1].plot(layer_ids, per_layer_div, marker="o", linewidth=2.0, markersize=4, color="#2563eb")
    axes[1].fill_between(layer_ids, per_layer_div, alpha=0.15, color="#2563eb")
    axes[1].set_title("Cross-Domain Expert Overlap by Layer Depth", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Decoder Layer (0 → 39)")
    axes[1].set_ylabel(f"Mean Pairwise Top-{keep_k} Overlap (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[PLOT] Saved {out_path}")


def plot_pqep_depth_drift(
    ref_data: Dict,
    candidates: List[Tuple[str, Dict]],
    metric: str,
    out_path: Path,
) -> None:
    plt, np = _import_plotting()
    if not candidates:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    palette = ["#2563eb", "#ea580c", "#dc2626", "#7c3aed", "#059669"]

    for idx, (label, cand_data) in enumerate(candidates):
        color = palette[idx % len(palette)]
        res = analyze_pqep.analyze_runs(ref_data, cand_data, metric=metric)
        layers = [r["layer"] for r in res["per_layer"]]
        rhos = [r["spearman"] for r in res["per_layer"]]
        ov50 = [r["ratios"]["50"]["overlap_pct"] for r in res["per_layer"]]
        cas25 = [r["ratios"]["25"]["critical_casualty_pct"] for r in res["per_layer"]]
        cas50 = [r["ratios"]["50"]["critical_casualty_pct"] for r in res["per_layer"]]

        axes[0].plot(layers, rhos, marker="o", markersize=3, linewidth=2.0, color=color, label=f"{label} (mean={res['overall_mean_spearman']:.3f})")
        axes[1].plot(layers, ov50, marker="s", markersize=3, linewidth=2.0, color=color, label=f"{label} (mean={res['overall_overlap_50']:.1f}%)")
        axes[2].plot(layers, cas25, linestyle="--", linewidth=1.8, color=color, label=f"{label} @25% cut ({res['overall_crit_casualty_25']:.1f}%)")
        axes[2].plot(layers, cas50, linestyle="-", linewidth=2.0, color=color, label=f"{label} @50% cut ({res['overall_crit_casualty_50']:.1f}%)")

    axes[0].set_title("PQEP Reality Check #1: Spearman ρ vs. Depth", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Decoder Layer (0 → 39)")
    axes[0].set_ylabel("Spearman Rank Correlation (ρ)")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].axhline(0.90, color="#16a34a", linestyle=":", alpha=0.7, label="Strong proxy (0.90)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8, loc="lower left")

    axes[1].set_title("Top-128 (50%-Cut) Expert Overlap vs. Depth", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Decoder Layer (0 → 39)")
    axes[1].set_ylabel("Overlap with Ground Truth (%)")
    axes[1].set_ylim(40, 102)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8, loc="lower left")

    axes[2].set_title("Critical-Expert Casualties (Top-25% GT Dropped)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Decoder Layer (0 → 39)")
    axes[2].set_ylabel("Critical Casualties (%) — Lower is Better")
    axes[2].set_ylim(-1, max(25, axes[2].get_ylim()[1]))
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend(fontsize=8, loc="upper left")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[PLOT] Saved {out_path}")


def plot_convergence_curve(ref_data: Dict, out_path: Path) -> None:
    plt, _ = _import_plotting()
    history = ref_data.get("metadata", {}).get("convergence_history", [])
    if not history:
        print("[SKIP] No `convergence_history` in reference JSON metadata.")
        return

    xs = [h["samples"] for h in history]
    ov50 = [h["top50_overlap_pct"] for h in history]
    ov75 = [h["top75_overlap_pct"] for h in history]
    rhos = [h["mean_spearman"] * 100.0 for h in history]

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.plot(xs, ov50, marker="o", linewidth=2.2, color="#dc2626", label="Top-50% (128 experts) Overlap vs. Prev Checkpoint")
    ax.plot(xs, ov75, marker="s", linewidth=2.0, color="#2563eb", label="Top-75% (192 experts) Overlap vs. Prev Checkpoint")
    ax.plot(xs, rhos, marker="^", linewidth=1.8, linestyle="--", color="#059669", label="Mean Spearman ρ (×100)")
    ax.axhline(99.0, color="#6b7280", linestyle=":", linewidth=1.3, label="99.0% stability reference")

    ax.set_title("REAP Expert Saliency Convergence vs. Calibration Sample Count", fontsize=12, fontweight="bold")
    ax.set_xlabel("Unique Calibration Samples Processed")
    ax.set_ylabel("Stability Metric (%)")
    ax.set_ylim(max(80.0, min(ov50 + rhos) - 2.0), 100.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[PLOT] Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 3 REAP heatmaps & Track B PQEP plots.")
    parser.add_argument("--ref", type=Path, required=True, help="Ground-truth REAP saliency JSON (e.g., FP8 full run).")
    parser.add_argument(
        "--pqep-ref",
        type=Path,
        default=None,
        help="Optional sample-matched ground-truth JSON for PQEP depth-drift plot (defaults to --ref).",
    )
    parser.add_argument(
        "--cand",
        nargs="*",
        default=[],
        help="Optional low-bit candidate JSONs as `label=path/to/file.json` (or bare path).",
    )
    parser.add_argument("--metric", choices=["reap", "weighted_ean_sum", "expert_frequency"], default="reap")
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    ref_data = json.loads(args.ref.read_text(encoding="utf-8"))
    pqep_ref_data = json.loads(args.pqep_ref.read_text(encoding="utf-8")) if args.pqep_ref else ref_data

    candidates: List[Tuple[str, Dict]] = []
    for item in args.cand:
        if "=" in item:
            label, p_str = item.split("=", 1)
        else:
            p_str = item
            label = Path(p_str).stem
        candidates.append((label, json.loads(Path(p_str).read_text(encoding="utf-8"))))

    plot_saliency_heatmap(ref_data, args.metric, args.out_dir / "reap_saliency_heatmap.png")
    plot_domain_specialization(ref_data, args.out_dir / "domain_specialization.png")
    plot_convergence_curve(ref_data, args.out_dir / "calibration_convergence.png")
    if candidates:
        plot_pqep_depth_drift(pqep_ref_data, candidates, args.metric, args.out_dir / "pqep_depth_drift.png")


if __name__ == "__main__":
    main()
