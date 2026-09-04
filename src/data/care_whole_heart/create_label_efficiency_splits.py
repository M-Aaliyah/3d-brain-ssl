#!/usr/bin/env python
"""
Generate fixed subsampled CARE-Whole Heart training splits for label
efficiency experiments.

Subsets are nested, and cases are drawn so that centre composition stays as
balanced as the subset size allows. Validation and test partitions are
identical in every output file.

Example usage:

python src/data/care_whole_heart/create_label_efficiency_splits.py \
  --splits_json artifacts/splits/care_splits.json \
  --fractions 0.5 0.126 0.012
"""

import os
import math
import json
import random
import argparse
import logging
import sys
from datetime import datetime
from collections import defaultdict, Counter

LOG_DIR = "/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/preprocessing"


def setup_logging(log_dir: str) -> str:
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"care_label_efficiency_{stamp}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)],
    )
    return log_path


def interleave_by_centre(train_ids, centres, seed):
    """Order the training cases so centres alternate. Taking a prefix of this
    ordering gives an approximately balanced subset at any size, and every
    subset is a prefix of the same list so subsets remain nested."""
    by_centre = defaultdict(list)
    for cid in sorted(train_ids):
        by_centre[centres.get(cid, "unknown")].append(cid)
    for centre in by_centre:
        random.Random(seed).shuffle(by_centre[centre])

    ordered = []
    centre_names = sorted(by_centre)
    i = 0
    while len(ordered) < len(train_ids):
        for centre in centre_names:
            if i < len(by_centre[centre]):
                ordered.append(by_centre[centre][i])
        i += 1
    return ordered


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits_json", required=True)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--n_cases",
        type=int,
        nargs="+",
        default=None,
        help="Number of training cases to keep, e.g. --n_cases 21 5",
    )
    p.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=None,
        help="Fraction of training cases to keep, e.g. --fractions 0.5 0.126",
    )
    p.add_argument("--log_dir", default=LOG_DIR)
    args = p.parse_args()

    if args.n_cases is None and args.fractions is None:
        p.error("Provide at least one of --n_cases or --fractions")

    log_path = setup_logging(args.log_dir)
    logging.info(f"Log file: {log_path}")

    with open(args.splits_json) as f:
        s = json.load(f)

    train_full = s["train"]
    val, test = s["val"], s["test"]
    centres = s.get("centres", {})
    n_full = len(train_full)

    out_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.splits_json)),
        "care_label_efficiency_splits",
    )
    os.makedirs(out_dir, exist_ok=True)

    full_composition = Counter(centres.get(c, "unknown") for c in train_full)
    logging.info(
        f"Full training set : {n_full} cases "
        f"[{', '.join(f'{k}:{v}' for k, v in sorted(full_composition.items()))}]"
    )
    logging.info(
        f"Val / test        : {len(val)} / {len(test)} (unchanged in all subsets)"
    )
    logging.info(f"Seed              : {args.seed}")
    logging.info(f"Output            : {out_dir}")

    targets = set()

    if args.n_cases:
        for n in args.n_cases:
            if n >= n_full:
                logging.warning(f"Skipping n={n}: not smaller than full set ({n_full})")
                continue
            targets.add(n)

    if args.fractions:
        for frac in args.fractions:
            n = max(1, math.ceil(n_full * frac))
            if n >= n_full:
                logging.warning(f"Skipping fraction {frac}: rounds to full set")
                continue
            targets.add(n)

    if not targets:
        logging.error("No valid targets after filtering.")
        return

    ordered = interleave_by_centre(train_full, centres, args.seed)

    for n in sorted(targets):
        subset = sorted(ordered[:n])
        composition = Counter(centres.get(c, "unknown") for c in subset)
        comp_str = ", ".join(f"{k}:{v}" for k, v in sorted(composition.items()))

        out = {
            "train": subset,
            "val": val,
            "test": test,
            "centres": centres,
            "metadata": {
                "n_train": n,
                "n_train_full": n_full,
                "fraction": round(n / n_full, 4),
                "centre_composition": dict(composition),
                "seed": args.seed,
                "source": os.path.basename(args.splits_json),
            },
        }
        out_path = os.path.join(out_dir, f"care_splits_{n}.json")
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        logging.info(f"  n={n} ({n / n_full * 100:.1f}%) [{comp_str}] -> {out_path}")

    logging.info("Subsets are nested: smaller sets are strict subsets of larger ones.")
    logging.info(
        "Pass to training scripts with "
        f"--splits_json {out_dir}/care_splits_{{n}}.json"
    )


if __name__ == "__main__":
    main()
