# Track B — PQEP Reality-Check & Depth-Drift Report (Progressive `PQEP50`: `sim1.5bit` 25% → `sim4bit` 50%)

- **Ground Truth (Reference):** `fp8 (Qwen/Qwen4-35B-A3B-FP8)` (`4,096` matched samples)
- **Candidate (Progressive PQEP50):** `sim1.5bit` 25% conservative cut (`256 → 192` experts) → `sim4bit` 4,096-sample re-profile → final 50% cut (`192 → 128` experts)
- **Metric Compared:** `reap` across `40` layers × `256` experts

## 1. Executive Summary

| Metric | Value | Interpretation |
| :--- | ---: | :--- |
| Mean Spearman Rank Correlation | **0.9291** | >0.90 = strong proxy; <0.70 = noisy routing drift |
| Top-75% Overlap (at 25% conservative cut) | **91.1%** | Tests safety of PQEP Stage-1 conservative pruning |
| Top-50% Overlap (at 50% final cut) | **94.4%** | **Agreement with FP8 ground truth after 2-step loop!** |
| Critical-Expert Casualty @ 25% cut | **1.56%** | % of top-25% GT experts accidentally killed (target: ~0%) |
| Critical-Expert Casualty @ 50% cut | **1.76%** | **10.5× reduction vs. direct one-shot `sim2bit` (18.40%)!** |
| Dead Expert Slots (Ref vs. Cand) | **6 vs. 2560** | 2,560 = exact 64 × 40 Stage-1 pruned experts (0 dead among 7,680 Stage-2 active experts) |
| Ref Raw-Frequency vs. REAP Correlation | **0.3921** | Shows why REAP saliency adds signal beyond raw counts |

## 2. Depth-Drift Analysis (Reality Check #1: Early vs. Deep Layers)

| Depth Band | Mean Spearman | Overlap @ 25% Cut | Overlap @ 50% Cut | Critical Casualties @ 25% | Critical Casualties @ 50% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Early (L0–L9) | 0.9623 | 93.4% | 96.5% | 0.31% | 0.47% |
| Mid-Early (L10–L19) | 0.9279 | 90.9% | 94.5% | 2.03% | 2.34% |
| Mid-Late (L20–L29) | 0.9116 | 89.9% | 92.8% | 1.56% | 1.56% |
| Deep (L30–L39) | 0.9147 | 90.1% | 93.9% | 2.34% | **2.66%** *(10× better than `sim2bit`'s 26.56%!)* |
