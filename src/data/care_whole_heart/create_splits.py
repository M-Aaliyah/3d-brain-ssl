#!/usr/bin/env python
"""
Create CARE-Whole Heart train/val/test splits, stratified by centre.

Each case is one patient with a single CT scan. Splitting within each centre ensures every
partition contains cases from all three centres.

Example usage:
python src/data/care_whole_heart/create_splits.py \
    --data_dir   /vol/biomedic2/bglocker_studproj/am525/data/CARE-Whole_Heart \
    --output_dir artifacts/splits \
    --seed 42
"""

import os
import json
import random
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import pandas as pd

CENTRE_DIRS = ["A_ct_train", "B_ct_train", "G_ct_train"]
LOG_DIR = "/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/preprocessing"


def setup_logging(log_dir: str) -> str:
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"care_splits_{stamp}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)],
    )
    return log_path


def collect_cases(data_dir: Path):
    """Return list of (case_id, centre) for every case with image and label."""
    cases = []
    for centre_dir in CENTRE_DIRS:
        d = data_dir / centre_dir
        if not d.is_dir():
            raise FileNotFoundError(f"Missing centre directory: {d}")
        centre = centre_dir.split("_")[0]
        for img in sorted(d.glob("*_image.nii.gz")):
            case_id = img.name.replace("_image.nii.gz", "")
            if not (d / f"{case_id}_label.nii.gz").exists():
                logging.warning(f"No label for {case_id}, skipping")
                continue
            cases.append((case_id, centre))
    return cases


def stratified_split(cases, train_ratio, val_ratio, seed):
    """Split within each centre so all centres appear in every partition."""
    by_centre = defaultdict(list)
    for case_id, centre in cases:
        by_centre[centre].append(case_id)

    train, val, test = [], [], []
    for centre in sorted(by_centre):
        ids = sorted(by_centre[centre])
        random.Random(seed).shuffle(ids)
        n = len(ids)
        n_train = int(train_ratio * n)
        n_val = int(val_ratio * n)
        train.extend(ids[:n_train])
        val.extend(ids[n_train : n_train + n_val])
        test.extend(ids[n_train + n_val :])
        logging.info(
            f"  centre {centre}: {n} cases -> {n_train} train, "
            f"{n_val} val, {n - n_train - n_val} test"
        )

    return sorted(train), sorted(val), sorted(test)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_ratio", type=float, default=0.7)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--test_ratio", type=float, default=0.2)
    p.add_argument("--log_dir", default=LOG_DIR)
    args = p.parse_args()

    total = args.train_ratio + args.val_ratio + args.test_ratio
    assert abs(total - 1.0) < 1e-6, "train/val/test ratios must sum to 1"

    log_path = setup_logging(args.log_dir)
    logging.info(f"Log file: {log_path}")

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Scanning CARE-Whole Heart")
    cases = collect_cases(data_dir)
    centre_of = dict(cases)
    logging.info(f"Total labelled cases: {len(cases)}")
    logging.info(
        f"Ratios: {args.train_ratio}/{args.val_ratio}/{args.test_ratio}, "
        f"seed {args.seed}"
    )

    logging.info("Stratified split by centre:")
    train, val, test = stratified_split(
        cases, args.train_ratio, args.val_ratio, args.seed
    )

    assert not (set(train) & set(val))
    assert not (set(train) & set(test))
    assert not (set(val) & set(test))
    assert len(train) + len(val) + len(test) == len(cases)
    logging.info("No case appears in more than one partition.")

    logging.info(f"Totals: {len(train)} train, {len(val)} val, {len(test)} test")

    split_json = {
        "seed": args.seed,
        "ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        "train": train,
        "val": val,
        "test": test,
        "centres": {cid: centre_of[cid] for cid in sorted(centre_of)},
    }
    out_path = output_dir / "care_splits.json"
    with open(out_path, "w") as f:
        json.dump(split_json, f, indent=4)
    logging.info(f"Saved: {out_path}")

    for name, ids in [("train", train), ("val", val), ("test", test)]:
        df = pd.DataFrame({"case_id": ids, "centre": [centre_of[c] for c in ids]})
        csv_path = output_dir / f"care_{name}.csv"
        df.to_csv(csv_path, index=False)
    logging.info("Saved per-split CSVs.")


if __name__ == "__main__":
    main()
