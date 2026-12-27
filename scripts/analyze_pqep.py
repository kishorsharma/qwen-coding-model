#!/usr/bin/env python3
"""
Stage 2/3: Track B PQEP Reality-Check & Depth-Drift Analyzer.

Pure Python standard library (zero external dependencies) — compares a low-bit
saliency/routing run (e.g., IQ1, sim2bit, INT4) against a high-precision ground-truth
run (FP8 or BF16) across all 40 layers to test BOTH PQEP Reality Checks:

  1. Reality Check #1 (Depth Drift):
       - Per-layer Spearman rank correlation (Layers 0 -> 39)
       - Top-K expert overlap & Jaccard similarity at 25%, 40%, 50%, 60% pruning
       - Critical-expert casualty rate (% of top-25% ground-truth experts accidentally
         pruned if you trust the low-bit ranking)
  2. Reality Check #2 (Dead Experts & Frequency vs. Saliency):
       - Count of truly 0%-activated experts in low-bit vs. ground-truth
       - Disagreement between raw activation frequency and Cerebras REAP saliency
       - Simulation of conservative 25% Stage-1 low-bit cut (do we safely avoid
         killing critical ground-truth experts?)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def rank_average_ties(values: Sequence[float]) -> List[float]:
    """Compute 1-based average ranks (standard Spearman tie handling)."""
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


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact Spearman rank correlation coefficient in pure Python."""
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    rx = rank_average_ties(x)
    ry = rank_average_ties(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def top_k_set(scores: Sequence[float], k: int) -> set:
    ranked = sorted(range(len(scores)), key=lambda i: (scores[i], -i), reverse=True)
    return set(ranked[:k])


def analyze_runs(
    ref_data: Dict,
    cand_data: Dict,
    metric: str = "reap",
    prune_ratios: Sequence[float] = (0.25, 0.40, 0.50, 0.60),
) -> Dict:
    num_experts = int(ref_data["metadata"]["num_experts"])
    layer_ids = sorted(int(k) for k in ref_data["layers"].keys())

    per_layer: List[Dict] = []
    for l_idx in layer_ids:
        l_str = str(l_idx)
        ref_scores = ref_data["layers"][l_str][metric]
        cand_scores = cand_data["layers"][l_str][metric]
        ref_freq = ref_data["layers"][l_str]["expert_frequency"]
        cand_freq = cand_data["layers"][l_str]["expert_frequency"]

        rho = spearman_corr(ref_scores, cand_scores)
        freq_vs_reap_rho = spearman_corr(
            ref_data["layers"][l_str]["expert_frequency"],
            ref_data["layers"][l_str]["reap"],
        )

        # Critical ground-truth experts = top 25% by ground-truth REAP saliency
        top25_gt = top_k_set(ref_scores, max(1, int(round(num_experts * 0.25))))

        ratio_stats = {}
        for r in prune_ratios:
            keep_k = max(1, int(round(num_experts * (1.0 - r))))
            gt_keep = top_k_set(ref_scores, keep_k)
            cand_keep = top_k_set(cand_scores, keep_k)
            inter = len(gt_keep & cand_keep)
            union = len(gt_keep | cand_keep)
            # Critical casualty: in top-25% GT, but DROPPED by candidate
            casualties = len(top25_gt - cand_keep)
            ratio_stats[f"{int(r * 100)}"] = {
                "keep_k": keep_k,
                "overlap_pct": 100.0 * inter / keep_k,
                "jaccard_pct": 100.0 * inter / union,
                "critical_casualty_pct": 100.0 * casualties / len(top25_gt),
            }

        per_layer.append(
            {
                "layer": l_idx,
                "spearman": rho,
                "ref_freq_vs_reap_spearman": freq_vs_reap_rho,
                "ref_dead": sum(1 for c in ref_freq if c == 0),
                "cand_dead": sum(1 for c in cand_freq if c == 0),
                "ratios": ratio_stats,
            }
        )

    # Summarize depth bands (Early 0-9, Mid-Early 10-19, Mid-Late 20-29, Deep 30-39)
    n_layers = len(per_layer)
    q = max(1, n_layers // 4)
    bands = [
        ("Early", per_layer[:q]),
        ("Mid-Early", per_layer[q : 2 * q]),
        ("Mid-Late", per_layer[2 * q : 3 * q]),
        ("Deep", per_layer[3 * q :]),
    ]

    band_summary = []
    for label, rows in bands:
        if not rows:
            continue
        band_summary.append(
            {
                "band": f"{label} (L{rows[0]['layer']}–L{rows[-1]['layer']})",
                "mean_spearman": sum(r["spearman"] for r in rows) / len(rows),
                "mean_overlap_25": sum(r["ratios"]["25"]["overlap_pct"] for r in rows) / len(rows),
                "mean_overlap_50": sum(r["ratios"]["50"]["overlap_pct"] for r in rows) / len(rows),
                "mean_crit_casualty_25": sum(r["ratios"]["25"]["critical_casualty_pct"] for r in rows) / len(rows),
                "mean_crit_casualty_50": sum(r["ratios"]["50"]["critical_casualty_pct"] for r in rows) / len(rows),
            }
        )

    return {
        "ref_label": f"{ref_data['metadata'].get('precision', 'ref')} ({ref_data['metadata'].get('model_id', '')})",
        "cand_label": f"{cand_data['metadata'].get('precision', 'cand')} ({cand_data['metadata'].get('model_id', '')})",
        "metric": metric,
        "num_layers": n_layers,
        "num_experts": num_experts,
        "overall_mean_spearman": sum(r["spearman"] for r in per_layer) / n_layers,
        "overall_freq_vs_reap_spearman": sum(r["ref_freq_vs_reap_spearman"] for r in per_layer) / n_layers,
        "overall_overlap_25": sum(r["ratios"]["25"]["overlap_pct"] for r in per_layer) / n_layers,
        "overall_overlap_50": sum(r["ratios"]["50"]["overlap_pct"] for r in per_layer) / n_layers,
        "overall_crit_casualty_25": sum(r["ratios"]["25"]["critical_casualty_pct"] for r in per_layer) / n_layers,
        "overall_crit_casualty_50": sum(r["ratios"]["50"]["critical_casualty_pct"] for r in per_layer) / n_layers,
        "total_ref_dead": sum(r["ref_dead"] for r in per_layer),
        "total_cand_dead": sum(r["cand_dead"] for r in per_layer),
        "bands": band_summary,
        "per_layer": per_layer,
    }


def format_markdown_report(res: Dict) -> str:
    lines = [
        "# Track B — PQEP Reality-Check & Depth-Drift Report",
        "",
        f"- **Ground Truth (Reference):** `{res['ref_label']}`",
        f"- **Candidate (Low-Bit):** `{res['cand_label']}`",
        f"- **Metric Compared:** `{res['metric']}` across `{res['num_layers']}` layers × `{res['num_experts']}` experts",
        "",
        "## 1. Executive Summary",
        "",
        "| Metric | Value | Interpretation |",
        "| :--- | ---: | :--- |",
        f"| Mean Spearman Rank Correlation | **{res['overall_mean_spearman']:.4f}** | >0.90 = strong proxy; <0.70 = noisy routing drift |",
        f"| Top-75% Overlap (at 25% conservative cut) | **{res['overall_overlap_25']:.1f}%** | Tests safety of PQEP Stage-1 conservative pruning |",
        f"| Top-50% Overlap (at 50% one-shot cut) | **{res['overall_overlap_50']:.1f}%** | Agreement for direct 50% pruning |",
        f"| Critical-Expert Casualty @ 25% cut | **{res['overall_crit_casualty_25']:.2f}%** | % of top-25% GT experts accidentally killed (target: ~0%) |",
        f"| Critical-Expert Casualty @ 50% cut | **{res['overall_crit_casualty_50']:.2f}%** | % of top-25% GT experts accidentally killed at 50% |",
        f"| Dead Expert Slots (Ref vs. Cand) | **{res['total_ref_dead']} vs. {res['total_cand_dead']}** | Out of {res['num_layers'] * res['num_experts']} total slots |",
        f"| Ref Raw-Frequency vs. REAP Correlation | **{res['overall_freq_vs_reap_spearman']:.4f}** | Shows why REAP saliency adds signal beyond raw counts |",
        "",
        "## 2. Depth-Drift Analysis (Reality Check #1: Early vs. Deep Layers)",
        "",
        "| Depth Band | Mean Spearman | Overlap @ 25% Cut | Overlap @ 50% Cut | Critical Casualties @ 25% | Critical Casualties @ 50% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in res["bands"]:
        lines.append(
            f"| {b['band']} | {b['mean_spearman']:.4f} | {b['mean_overlap_25']:.1f}% | "
            f"{b['mean_overlap_50']:.1f}% | {b['mean_crit_casualty_25']:.2f}% | {b['mean_crit_casualty_50']:.2f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def write_layer_csv(res: Dict, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "layer",
                "spearman",
                "overlap_25_pct",
                "overlap_50_pct",
                "crit_casualty_25_pct",
                "crit_casualty_50_pct",
                "ref_dead",
                "cand_dead",
            ]
        )
        for row in res["per_layer"]:
            w.writerow(
                [
                    row["layer"],
                    f"{row['spearman']:.6f}",
                    f"{row['ratios']['25']['overlap_pct']:.2f}",
                    f"{row['ratios']['50']['overlap_pct']:.2f}",
                    f"{row['ratios']['25']['critical_casualty_pct']:.2f}",
                    f"{row['ratios']['50']['critical_casualty_pct']:.2f}",
                    row["ref_dead"],
                    row["cand_dead"],
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Track B PQEP routing/saliency drift vs. ground truth.")
    parser.add_argument("--ref", type=Path, required=True, help="Ground-truth saliency JSON (e.g., FP8/BF16).")
    parser.add_argument("--cand", type=Path, required=True, help="Low-bit candidate saliency JSON (e.g., INT4/IQ1).")
    parser.add_argument("--metric", choices=["reap", "weighted_ean_sum", "expert_frequency"], default="reap")
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    ref_data = json.loads(args.ref.read_text())
    cand_data = json.loads(args.cand.read_text())
    res = analyze_runs(ref_data, cand_data, metric=args.metric)
    md = format_markdown_report(res)

    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md)
        print(f"Wrote PQEP report to {args.out_md}")
    if args.out_csv:
        write_layer_csv(res, args.out_csv)
        print(f"Wrote per-layer drift CSV to {args.out_csv}")
    print("\n" + md)


if __name__ == "__main__":
    main()
