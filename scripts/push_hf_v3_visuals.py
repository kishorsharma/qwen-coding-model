#!/usr/bin/env python3
"""
Upload visual benchmark charts, NOTICE/LICENSE, and the streamlined visual-first
Model Card to Hugging Face Hub in a single atomic commit.

Usage:
  HF_TOKEN=hf_... uv run --with huggingface_hub python3 scripts/push_hf_v3_visuals.py
  # Or after `uv run --with huggingface_hub hf auth login`:
  uv run --with huggingface_hub python3 scripts/push_hf_v3_visuals.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"

MODEL_REPO = "brijksharma/Qwen4-35B-A3B-Coding-PQEP50-v3-GGUF"
DATASET_REPO = "brijksharma/Qwen4-Coding-Verified-Dataset"

FIGURES_TO_UPLOAD = [
    "01_pareto_frontier_256k.png",
    "01b_pareto_frontier_512k.png",
    "02_unsloth_style_6panel_benchmarks.png",
    "03_track_b_pqep_depth_drift.png",
    "04_architecture_vram_anatomy.png",
    "05_community_8gb_shootout.png",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Push visual charts, NOTICE/LICENSE, and updated README to Hugging Face.")
    parser.add_argument("--skip-dataset-notice", action="store_true", help="Skip uploading NOTICE/LICENSE to the dataset repo")
    parser.add_argument("--dry-run", action="store_true", help="Print planned operations without uploading")
    args = parser.parse_args()

    card_path = ROOT / "docs" / "hf_model_card_pqep50_v3.md"
    notice_path = ROOT / "NOTICE"
    license_path = ROOT / "LICENSE"

    missing = [p for p in [card_path, notice_path, license_path, *(FIG_DIR / f for f in FIGURES_TO_UPLOAD)] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")

    if args.dry_run:
        print(f"[DRY RUN] Would commit to {MODEL_REPO}:")
        print(f"  - README.md <- {card_path}")
        print(f"  - NOTICE    <- {notice_path}")
        print(f"  - LICENSE   <- {license_path}")
        for f in FIGURES_TO_UPLOAD:
            print(f"  - figures/{f} <- {FIG_DIR / f}")
        if not args.skip_dataset_notice:
            print(f"[DRY RUN] Would commit NOTICE + LICENSE to dataset {DATASET_REPO}")
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))

    ops = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card_path)),
        CommitOperationAdd(path_in_repo="NOTICE", path_or_fileobj=str(notice_path)),
        CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=str(license_path)),
    ]
    for f in FIGURES_TO_UPLOAD:
        ops.append(CommitOperationAdd(path_in_repo=f"figures/{f}", path_or_fileobj=str(FIG_DIR / f)))

    info = api.create_commit(
        repo_id=MODEL_REPO,
        repo_type="model",
        operations=ops,
        commit_message="Add visual benchmark charts, streamlined README, and Apache-2.0 NOTICE/LICENSE",
    )
    print(f"Updated model repo: https://huggingface.co/{MODEL_REPO} (commit: {info.commit_url})")

    if not args.skip_dataset_notice:
        ds_ops = [
            CommitOperationAdd(path_in_repo="NOTICE", path_or_fileobj=str(notice_path)),
            CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=str(license_path)),
        ]
        ds_info = api.create_commit(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            operations=ds_ops,
            commit_message="Add Apache-2.0 NOTICE and LICENSE attribution files",
        )
        print(f"Updated dataset repo: https://huggingface.co/datasets/{DATASET_REPO} (commit: {ds_info.commit_url})")


if __name__ == "__main__":
    main()
