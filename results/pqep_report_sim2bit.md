# Track B — PQEP Reality-Check & Depth-Drift Report (`sim2bit`)

- **Ground Truth (Reference):** `fp8 (Qwen/Qwen4-35B-A3B-FP8)` (`4,096` matched samples)
- **Candidate (Low-Bit):** `sim2bit (Qwen/Qwen4-35B-A3B-FP8)` (`4,096` matched samples)
- **Metric Compared:** `reap` across `40` layers × `256` experts

## 1. Executive Summary

| Metric | Value | Interpretation |
| :--- | ---: | :--- |
| Mean Spearman Rank Correlation | **0.6199** | >0.90 = strong proxy; <0.70 = noisy routing drift |
| Top-75% Overlap (at 25% conservative cut) | **86.9%** | Tests safety of PQEP Stage-1 conservative pruning |
| Top-50% Overlap (at 50% one-shot cut) | **71.9%** | Agreement for direct 50% pruning |
| Critical-Expert Casualty @ 25% cut | **6.21%** | % of top-25% GT experts accidentally killed (target: ~0%) |
| Critical-Expert Casualty @ 50% cut | **18.40%** | % of top-25% GT experts accidentally killed at 50% |
| Dead Expert Slots (Ref vs. Cand) | **6 vs. 77** | Out of 10240 total slots |
| Ref Raw-Frequency vs. REAP Correlation | **0.3921** | Shows why REAP saliency adds signal beyond raw counts |

## 2. Depth-Drift Analysis (Reality Check #1: Early vs. Deep Layers)

| Depth Band | Mean Spearman | Overlap @ 25% Cut | Overlap @ 50% Cut | Critical Casualties @ 25% | Critical Casualties @ 50% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Early (L0–L9) | 0.7316 | 89.9% | 76.7% | 2.97% | 14.69% |
| Mid-Early (L10–L19) | 0.6660 | 87.9% | 73.3% | 5.00% | 14.22% |
| Mid-Late (L20–L29) | 0.5779 | 84.3% | 69.5% | 6.09% | 18.12% |
| Deep (L30–L39) | 0.5042 | 85.5% | 68.0% | 10.78% | 26.56% |
