#!/usr/bin/env python3
"""
Stage 3: Option A vs. Option B REAP Consensus Triangulation Analyzer.

Pure Python standard library (zero external dependencies) — exploits the per-domain
raw accumulators (`by_domain`) stored inside `saliency_qwen4_fp8.json` to triangulate
expert saliency across two independent live REAP calibration sources at zero extra GPU cost:

  - Source A (Option A — Cerebras-style curated coding/agentic/reasoning/SQL/anchor mix):
      Aggregated cleanly by summing `weighted_ean_sum` and `expert_frequency` across all
      non-`reap_calib_0xsero` domains, then computing exact REAP = sum(w) / sum(f).
  - Source B (Option B — `0xSero/reap-calibration-data-v1`):
      `by_domain["reap_calib_0xsero"]`.

Produces:
  1. Per-layer Spearman rank correlation & Top-K overlap between Option A and Option B.
  2. 3-Tier Consensus Classification at 25%, 40%, 50%, and 60% pruning:
       - Tier 1 (Core Consensus Keep): Ranked in Top-K by BOTH Option A and Option B
       - Tier 2A (Option A Specialist): Top-K in Option A only (e.g. SWE/reasoning/SQL)
       - Tier 2B (Option B Specialist): Top-K in Option B only (0xSero coding mix)
       - Tier 3 (Consensus Prune): Bottom-(N-K) in BOTH Option A and Option B
  3. Cross-domain pairwise Spearman correlation matrix across all individual domains.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def rank_average_ties(values: Sequence[float]) -> List[float]:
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


def aggregate_domains(
    by_domain: Dict[str, Dict[str, Dict[str, List[float]]]],
    domain_names: Sequence[str],
    layer_ids: Sequence[int],
    num_experts: int,
) -> Dict[int, Dict[str, List[float]]]:
    out: Dict[int, Dict[str, List[float]]] = {}
    for l_idx in layer_ids:
        l_str = str(l_idx)
        freq = [0.0] * num_experts
        wean = [0.0] * num_experts
        for dom in domain_names:
            d_layer = by_domain.get(dom, {}).get(l_str)
            if not d_layer:
                continue
            df = d_layer["expert_frequency"]
            dw = d_layer["weighted_ean_sum"]
            for i in range(num_experts):
                freq[i] += df[i]
                wean[i] += dw[i]
        reap = [wean[i] / freq[i] if freq[i] > 0.0 else 0.0 for i in range(num_experts)]
        out[l_idx] = {"expert_frequency": freq, "weighted_ean_sum": wean, "reap": reap}
    return out


def triangulate(
    data: Dict,
    option_b_domain: str = "reap_calib_0xsero",
    prune_ratios: Sequence[float] = (0.25, 0.40, 0.50, 0.60),
) -> Dict:
    meta = data["metadata"]
    num_experts = int(meta["num_experts"])
    layer_ids = sorted(int(k) for k in data["layers"].keys())
    by_domain = data.get("by_domain", {})
    all_domains = sorted(by_domain.keys())

    if option_b_domain not in by_domain:
        raise ValueError(
            f"Option B domain '{option_b_domain}' not found in by_domain keys: {all_domains}"
        )

    option_a_domains = [d for d in all_domains if d != option_b_domain]
    if not option_a_domains:
        raise ValueError("No Option A domains found alongside Option B domain.")

    agg_a = aggregate_domains(by_domain, option_a_domains, layer_ids, num_experts)
    agg_b = aggregate_domains(by_domain, [option_b_domain], layer_ids, num_experts)

    per_layer = []
    consensus_tiers_by_ratio: Dict[str, Dict[str, Dict[str, List[int]]]] = {
        f"{int(r * 100)}": {} for r in prune_ratios
    }

    for l_idx in layer_ids:
        l_str = str(l_idx)
        scores_blend = data["layers"][l_str]["reap"]
        scores_a = agg_a[l_idx]["reap"]
        scores_b = agg_b[l_idx]["reap"]

        rho_ab = spearman_corr(scores_a, scores_b)
        rho_a_blend = spearman_corr(scores_a, scores_blend)
        rho_b_blend = spearman_corr(scores_b, scores_blend)

        ratio_stats = {}
        for r in prune_ratios:
            r_key = f"{int(r * 100)}"
            keep_k = max(1, int(round(num_experts * (1.0 - r))))
            top_a = top_k_set(scores_a, keep_k)
            top_b = top_k_set(scores_b, keep_k)
            all_ids = set(range(num_experts))

            core_keep = sorted(top_a & top_b)
            spec_a = sorted(top_a - top_b)
            spec_b = sorted(top_b - top_a)
            consensus_prune = sorted(all_ids - (top_a | top_b))

            union_k = len(top_a | top_b)
            prune_k = num_experts - keep_k
            ratio_stats[r_key] = {
                "keep_k": keep_k,
                "core_keep_count": len(core_keep),
                "core_keep_pct": 100.0 * len(core_keep) / keep_k,
                "spec_a_count": len(spec_a),
                "spec_b_count": len(spec_b),
                "consensus_prune_count": len(consensus_prune),
                "consensus_prune_pct": 100.0 * len(consensus_prune) / max(1, prune_k),
                "jaccard_pct": 100.0 * len(core_keep) / max(1, union_k),
            }
            consensus_tiers_by_ratio[r_key][l_str] = {
                "core_consensus_keep": core_keep,
                "option_a_specialist": spec_a,
                "option_b_specialist": spec_b,
                "consensus_prune": consensus_prune,
            }

        per_layer.append(
            {
                "layer": l_idx,
                "spearman_a_vs_b": rho_ab,
                "spearman_a_vs_blend": rho_a_blend,
                "spearman_b_vs_blend": rho_b_blend,
                "dead_a": sum(1 for f in agg_a[l_idx]["expert_frequency"] if f == 0.0),
                "dead_b": sum(1 for f in agg_b[l_idx]["expert_frequency"] if f == 0.0),
                "ratios": ratio_stats,
            }
        )

    # Cross-domain pairwise mean Spearman across all 40 layers
    pairwise: Dict[str, Dict[str, float]] = {d: {} for d in all_domains}
    for i, d1 in enumerate(all_domains):
        for j, d2 in enumerate(all_domains):
            if i == j:
                pairwise[d1][d2] = 1.0
            elif j < i:
                pairwise[d1][d2] = pairwise[d2][d1]
            else:
                rhos = []
                for l_idx in layer_ids:
                    l_str = str(l_idx)
                    s1 = by_domain[d1].get(l_str, {}).get("reap")
                    s2 = by_domain[d2].get(l_str, {}).get("reap")
                    if s1 and s2:
                        rhos.append(spearman_corr(s1, s2))
                pairwise[d1][d2] = sum(rhos) / max(1, len(rhos))

    n_layers = len(per_layer)
    ratio_summary = {}
    for r in prune_ratios:
        r_key = f"{int(r * 100)}"
        ratio_summary[r_key] = {
            "keep_k": per_layer[0]["ratios"][r_key]["keep_k"],
            "mean_core_keep_count": sum(x["ratios"][r_key]["core_keep_count"] for x in per_layer) / n_layers,
            "mean_core_keep_pct": sum(x["ratios"][r_key]["core_keep_pct"] for x in per_layer) / n_layers,
            "mean_spec_each": sum(x["ratios"][r_key]["spec_a_count"] for x in per_layer) / n_layers,
            "mean_consensus_prune_count": sum(x["ratios"][r_key]["consensus_prune_count"] for x in per_layer) / n_layers,
            "mean_consensus_prune_pct": sum(x["ratios"][r_key]["consensus_prune_pct"] for x in per_layer) / n_layers,
            "mean_jaccard_pct": sum(x["ratios"][r_key]["jaccard_pct"] for x in per_layer) / n_layers,
        }

    # Depth bands (4 quartiles)
    q = max(1, n_layers // 4)
    band_defs = [
        ("Early", per_layer[:q]),
        ("Mid-Early", per_layer[q : 2 * q]),
        ("Mid-Late", per_layer[2 * q : 3 * q]),
        ("Deep", per_layer[3 * q :]),
    ]
    bands = []
    for name, rows in band_defs:
        if not rows:
            continue
        bands.append(
            {
                "band": f"{name} (L{rows[0]['layer']}–L{rows[-1]['layer']})",
                "mean_spearman_ab": sum(r["spearman_a_vs_b"] for r in rows) / len(rows),
                "core_keep_50_pct": sum(r["ratios"]["50"]["core_keep_pct"] for r in rows) / len(rows),
                "core_keep_25_pct": sum(r["ratios"]["25"]["core_keep_pct"] for r in rows) / len(rows),
                "consensus_prune_50_pct": sum(r["ratios"]["50"]["consensus_prune_pct"] for r in rows) / len(rows),
            }
        )

    return {
        "metadata": {
            "model_id": meta.get("model_id"),
            "precision": meta.get("precision"),
            "processed_samples": meta.get("processed_samples", meta.get("num_samples")),
            "num_layers": n_layers,
            "num_experts": num_experts,
            "option_a_domains": option_a_domains,
            "option_b_domain": option_b_domain,
        },
        "overall": {
            "mean_spearman_a_vs_b": sum(x["spearman_a_vs_b"] for x in per_layer) / n_layers,
            "mean_spearman_a_vs_blend": sum(x["spearman_a_vs_blend"] for x in per_layer) / n_layers,
            "mean_spearman_b_vs_blend": sum(x["spearman_b_vs_blend"] for x in per_layer) / n_layers,
            "total_dead_a": sum(x["dead_a"] for x in per_layer),
            "total_dead_b": sum(x["dead_b"] for x in per_layer),
        },
        "ratio_summary": ratio_summary,
        "bands": bands,
        "pairwise_domain_spearman": pairwise,
        "per_layer": per_layer,
        "consensus_tiers": consensus_tiers_by_ratio,
    }


def format_markdown(res: Dict) -> str:
    md = res["metadata"]
    ov = res["overall"]
    lines = [
        "# Stage 3 — Option A vs. Option B REAP Consensus Triangulation Report",
        "",
        f"- **Model:** `{md['model_id']}` (`{md['precision']}`)",
        f"- **Samples Analyzed:** `{md['processed_samples']}` blended samples across `{md['num_layers']}` layers × `{md['num_experts']}` experts",
        f"- **Source A (Option A Curated Coding/Agentic Mix):** `{', '.join(md['option_a_domains'])}`",
        f"- **Source B (Option B Live REAP Dataset):** `{md['option_b_domain']}`",
        "",
        "## 1. Cross-Source Agreement Summary",
        "",
        "| Metric | Value | Interpretation |",
        "| :--- | ---: | :--- |",
        f"| Mean Spearman ρ (**Option A vs. Option B**) | **{ov['mean_spearman_a_vs_b']:.4f}** | Independent agreement across two separate coding mixes |",
        f"| Mean Spearman ρ (Option A vs. Blended Final) | **{ov['mean_spearman_a_vs_blend']:.4f}** | Alignment of curated coding/SWE mix with final scores |",
        f"| Mean Spearman ρ (Option B vs. Blended Final) | **{ov['mean_spearman_b_vs_blend']:.4f}** | Alignment of `0xSero` mix with final scores |",
        f"| Dead Expert Slots (Option A vs. Option B) | **{ov['total_dead_a']} vs. {ov['total_dead_b']}** | Out of {md['num_layers'] * md['num_experts']} total slots |",
        "",
        "## 2. Three-Tier Consensus Classification by Pruning Ratio",
        "",
        "| Prune Target | Keep K | Tier 1: Core Consensus Keep (Both) | Tier 2: Specialist Split (Each) | Tier 3: Consensus Prune (Both) | Jaccard |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r_key in ("25", "40", "50", "60"):
        rs = res["ratio_summary"][r_key]
        lines.append(
            f"| **{r_key}% Prune** | {rs['keep_k']} | "
            f"**{rs['mean_core_keep_count']:.1f}** ({rs['mean_core_keep_pct']:.1f}%) | "
            f"{rs['mean_spec_each']:.1f} A / {rs['mean_spec_each']:.1f} B | "
            f"**{rs['mean_consensus_prune_count']:.1f}** ({rs['mean_consensus_prune_pct']:.1f}%) | "
            f"{rs['mean_jaccard_pct']:.1f}% |"
        )

    lines += [
        "",
        "## 3. Agreement by Model Depth (Early vs. Deep Layers)",
        "",
        "| Depth Band | Mean Spearman (A vs B) | Core Keep @ 25% Cut | Core Keep @ 50% Cut | Consensus Prune @ 50% |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for b in res["bands"]:
        lines.append(
            f"| {b['band']} | {b['mean_spearman_ab']:.4f} | {b['core_keep_25_pct']:.1f}% | "
            f"{b['core_keep_50_pct']:.1f}% | {b['consensus_prune_50_pct']:.1f}% |"
        )

    doms = sorted(res["pairwise_domain_spearman"].keys())
    lines += [
        "",
        "## 4. Pairwise Domain Spearman Correlation Matrix (Mean Across 40 Layers)",
        "",
        "| Domain | " + " | ".join(f"`{d}`" for d in doms) + " |",
        "| :--- | " + " | ".join("---:" for _ in doms) + " |",
    ]
    for d1 in doms:
        vals = " | ".join(f"{res['pairwise_domain_spearman'][d1][d2]:.3f}" for d2 in doms)
        lines.append(f"| `{d1}` | {vals} |")
    lines.append("")
    return "\n".join(lines)


def write_csv(res: Dict, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "layer",
                "spearman_a_vs_b",
                "spearman_a_vs_blend",
                "spearman_b_vs_blend",
                "core_keep_25_pct",
                "core_keep_50_pct",
                "consensus_prune_50_pct",
                "dead_a",
                "dead_b",
            ]
        )
        for row in res["per_layer"]:
            w.writerow(
                [
                    row["layer"],
                    f"{row['spearman_a_vs_b']:.6f}",
                    f"{row['spearman_a_vs_blend']:.6f}",
                    f"{row['spearman_b_vs_blend']:.6f}",
                    f"{row['ratios']['25']['core_keep_pct']:.2f}",
                    f"{row['ratios']['50']['core_keep_pct']:.2f}",
                    f"{row['ratios']['50']['consensus_prune_pct']:.2f}",
                    row["dead_a"],
                    row["dead_b"],
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Option A vs. Option B REAP Consensus Triangulation.")
    parser.add_argument("--saliency", type=Path, required=True, help="Path to saliency_qwen4_fp8.json")
    parser.add_argument("--option-b-domain", type=str, default="reap_calib_0xsero")
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    data = json.loads(args.saliency.read_text(encoding="utf-8"))
    res = triangulate(data, option_b_domain=args.option_b_domain)
    md = format_markdown(res)

    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
        print(f"Wrote triangulation Markdown report to {args.out_md}")
    if args.out_csv:
        write_csv(res, args.out_csv)
        print(f"Wrote per-layer triangulation CSV to {args.out_csv}")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Wrote full triangulation JSON to {args.out_json}")

    print("\n" + md)


if __name__ == "__main__":
    main()
