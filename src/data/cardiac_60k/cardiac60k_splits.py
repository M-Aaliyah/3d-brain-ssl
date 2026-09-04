#!/usr/bin/env python
"""
Build cardiac60k_splits.json from the ID list produced by preprocess.py.
Output shape matches fomo60k_splits.json:
{"metadata": {...}, "train": [...], "val": [...]}

Usage example:
    python cardiac60k_splits.py \
        --ids_json artifacts/splits/cardiac60k_ids.json \
        --splits_out artifacts/splits/cardiac60k_splits.json
"""

import os
import json
import random
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--ids_json", required=True, help="output of preprocess.py --ids_out"
    )
    p.add_argument(
        "--splits_out",
        required=True,
        help="e.g. artifacts/splits/cardiac60k_splits.json",
    )
    p.add_argument("--val_ratio", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(args.ids_json) as f:
        data = json.load(f)
    ids = data["ids"]
    data_dir = data["out_dir"]

    random.seed(args.seed)
    shuffled = ids.copy()
    random.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * args.val_ratio))
    val_ids = shuffled[:n_val]
    train_ids = shuffled[n_val:]

    splits = {
        "metadata": {
            "data_dir": data_dir,
            "total_cases": len(ids),
            "num_train": len(train_ids),
            "num_val": len(val_ids),
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "description": "Cardiac60k (/vol/biodata/projects/aipod_October2025/studies_nifti_resampled) pretrain/val split.",
        },
        "train": train_ids,
        "val": val_ids,
    }

    os.makedirs(os.path.dirname(args.splits_out), exist_ok=True)
    with open(args.splits_out, "w") as f:
        json.dump(splits, f, indent=2)

    print(f"Splits written to {args.splits_out}")
    print(f"Train: {len(train_ids)} | Val: {len(val_ids)}")


if __name__ == "__main__":
    main()
