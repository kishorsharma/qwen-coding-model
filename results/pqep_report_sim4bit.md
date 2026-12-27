# Track B — PQEP Reality-Check & Depth-Drift Report (`sim4bit`)

- **Ground Truth (Reference):** `fp8 (Qwen/Qwen4-35B-A3B-FP8)` (`4,096` matched samples)
- **Candidate (Low-Bit):** `sim4bit (Qwen/Qwen4-35B-A3B-FP8)` (`4,096` matched samples)
- **Metric Compared:** `reap` across `40` layers × `256` experts

## 1. Executive Summary

| Metric | Value | Interpretation |
| :--- | ---: | :--- |
| Mean Spearman Rank Correlation | **0.9981** | >0.90 = strong proxy; <0.70 = noisy routing drift |
| Top-75% Overlap (at 25% conservative cut) | **99.4%** | Tests safety of PQEP Stage-1 conservative pruning |
| Top-50% Overlap (at 50% one-shot cut) | **98.9%** | Agreement for direct 50% pruning |
| Critical-Expert Casualty @ 25% cut | **0.00%** | % of top-25% GT experts accidentally killed (target: ~0%) |
| Critical-Expert Casualty @ 50% cut | **0.00%** | % of top-25% GT experts accidentally killed at 50% |
| Dead Expert Slots (Ref vs. Cand) | **6 vs. 4** | Out of 10240 total slots |
| Ref Raw-Frequency vs. REAP Correlation | **0.3921** | Shows why REAP saliency adds signal beyond raw counts |

## 2. Depth-Drift Analysis (Reality Check #1: Early vs. Deep Layers)

| Depth Band | Mean Spearman | Overlap @ 25% Cut | Overlap @ 50% Cut | Critical Casualties @ 25% | Critical Casualties @ 50% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Early (L0–L9) | 0.9993 | 99.6% | 99.2% | 0.00% | 0.00% |
| Mid-Early (L10–L19) | 0.9990 | 99.5% | 98.9% | 0.00% | 0.00% |
| Mid-Late (L20–L29) | 0.9984 | 99.3% | 98.7% | 0.00% | 0.00% |
| Deep (L30–L39) | 0.9956 | 99.4% | 98.8% | 0.00% | 0.00% |
