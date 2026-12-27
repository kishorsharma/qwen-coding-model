# Stage 3 — Option A vs. Option B REAP Consensus Triangulation Report

- **Model:** `Qwen/Qwen4-35B-A3B-FP8` (`fp8`)
- **Samples Analyzed:** `24576` blended samples across `40` layers × `256` experts
- **Source A (Option A Curated Coding/Agentic Mix):** `agentic_swe_trajectories, agentic_tool_use, code_instruct, code_reasoning, general_anchor, sql_shell_devops`
- **Source B (Option B Live REAP Dataset):** `reap_calib_0xsero`

## 1. Cross-Source Agreement Summary

| Metric | Value | Interpretation |
| :--- | ---: | :--- |
| Mean Spearman ρ (**Option A vs. Option B**) | **0.8794** | Independent agreement across two separate coding mixes |
| Mean Spearman ρ (Option A vs. Blended Final) | **0.9547** | Alignment of curated coding/SWE mix with final scores |
| Mean Spearman ρ (Option B vs. Blended Final) | **0.9684** | Alignment of `0xSero` mix with final scores |
| Dead Expert Slots (Option A vs. Option B) | **2 vs. 1** | Out of 10240 total slots |

## 2. Three-Tier Consensus Classification by Pruning Ratio

| Prune Target | Keep K | Tier 1: Core Consensus Keep (Both) | Tier 2: Specialist Split (Each) | Tier 3: Consensus Prune (Both) | Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **25% Prune** | 192 | **180.4** (93.9%) | 11.6 A / 11.6 B | **52.4** (81.8%) | 88.6% |
| **40% Prune** | 154 | **138.2** (89.8%) | 15.8 A / 15.8 B | **86.2** (84.5%) | 81.5% |
| **50% Prune** | 128 | **111.3** (86.9%) | 16.7 A / 16.7 B | **111.3** (86.9%) | 77.0% |
| **60% Prune** | 102 | **84.7** (83.0%) | 17.3 A / 17.3 B | **136.7** (88.8%) | 71.2% |

## 3. Agreement by Model Depth (Early vs. Deep Layers)

| Depth Band | Mean Spearman (A vs B) | Core Keep @ 25% Cut | Core Keep @ 50% Cut | Consensus Prune @ 50% |
| :--- | ---: | ---: | ---: | ---: |
| Early (L0–L9) | 0.8800 | 93.8% | 87.0% | 87.0% |
| Mid-Early (L10–L19) | 0.8736 | 93.9% | 87.1% | 87.1% |
| Mid-Late (L20–L29) | 0.8643 | 93.5% | 85.4% | 85.4% |
| Deep (L30–L39) | 0.8999 | 94.6% | 88.2% | 88.2% |

## 4. Pairwise Domain Spearman Correlation Matrix (Mean Across 40 Layers)

| Domain | `agentic_swe_trajectories` | `agentic_tool_use` | `code_instruct` | `code_reasoning` | `general_anchor` | `reap_calib_0xsero` | `sql_shell_devops` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agentic_swe_trajectories` | 1.000 | 0.746 | 0.831 | 0.752 | 0.634 | 0.814 | 0.558 |
| `agentic_tool_use` | 0.746 | 1.000 | 0.849 | 0.764 | 0.803 | 0.869 | 0.608 |
| `code_instruct` | 0.831 | 0.849 | 1.000 | 0.801 | 0.717 | 0.873 | 0.590 |
| `code_reasoning` | 0.752 | 0.764 | 0.801 | 1.000 | 0.709 | 0.812 | 0.584 |
| `general_anchor` | 0.634 | 0.803 | 0.717 | 0.709 | 1.000 | 0.755 | 0.594 |
| `reap_calib_0xsero` | 0.814 | 0.869 | 0.873 | 0.812 | 0.755 | 1.000 | 0.612 |
| `sql_shell_devops` | 0.558 | 0.608 | 0.590 | 0.584 | 0.594 | 0.612 | 1.000 |
