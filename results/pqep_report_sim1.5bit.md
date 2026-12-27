# Track B — PQEP Reality-Check & Depth-Drift Report (`sim1.5bit`)

- **Ground Truth (Reference):** `fp8 (Qwen/Qwen4-35B-A3B-FP8)` (`4,096` matched samples)
- **Candidate (Low-Bit):** `sim1.5bit (Qwen/Qwen4-35B-A3B-FP8)` (`4,096` matched samples, BitNet absmean ternary)
- **Metric Compared:** `reap` across `40` layers × `256` experts

## 1. Executive Summary

| Metric | Value | Interpretation |
| :--- | ---: | :--- |
| Mean Spearman Rank Correlation | **0.7811** | >0.90 = strong proxy; <0.70 = noisy routing drift |
| Top-75% Overlap (at 25% conservative cut) | **91.1%** | Tests safety of PQEP Stage-1 conservative pruning |
| Top-50% Overlap (at 50% one-shot cut) | **79.7%** | Agreement for direct 50% pruning |
| Critical-Expert Casualty @ 25% cut | **1.56%** | % of top-25% GT experts accidentally killed (target: ~0%) |
| Critical-Expert Casualty @ 50% cut | **9.34%** | % of top-25% GT experts accidentally killed at 50% |
| Dead Expert Slots (Ref vs. Cand) | **6 vs. 64** | Out of 10240 total slots |
| Ref Raw-Frequency vs. REAP Correlation | **0.3921** | Shows why REAP saliency adds signal beyond raw counts |

## 2. Depth-Drift Analysis (Reality Check #1: Early vs. Deep Layers)

| Depth Band | Mean Spearman | Overlap @ 25% Cut | Overlap @ 50% Cut | Critical Casualties @ 25% | Critical Casualties @ 50% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Early (L0–L9) | 0.8609 | 93.4% | 85.7% | 0.31% | 4.53% |
| Mid-Early (L10–L19) | 0.7847 | 90.9% | 79.1% | 2.03% | 9.06% |
| Mid-Late (L20–L29) | 0.7659 | 89.9% | 77.7% | 1.56% | 8.59% |
| Deep (L30–L39) | 0.7128 | 90.1% | 76.5% | 2.34% | 15.16% |
