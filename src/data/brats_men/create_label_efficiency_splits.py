#!/usr/bin/env python
"""
Generate fixed subsampled BraTS-MEN training splits for label efficiency
experiments, subsampling at the patient level.

BraTS-MEN splits JSON has two representations:
  train_patients: unique patient IDs (e.g. "BraTS-MEN-00717")
  train: preprocessed file IDs (e.g. "BraTS-MEN-00717-003")
Some patients contribute multiple files (multi-session)

Usage example:
python src/data/brats_men/create_label_efficiency_splits.py
    --splits_json artifacts/splits/brats_men_splits.json
    --output_dir artifacts/splits/brats_men_label_efficiency_splits
    --n_cases 330 83 8
    --seed 42

Pass to your training scripts with:
  --splits_json artifacts/splits/brats_men_label_efficiency_splits/brats_men_splits_{n}.json
"""

import argparse
import json
import os
import random


def load_splits(path):
    with open(path) as f:
        s = json.load(f)

    train_patients = s.get("train_patients")
    train_files = s.get("train")
    val_files = s.get("val")
    test_files = s.get("test")

    if train_patients is None or train_files is None:
        raise ValueError(
            "Expected both 'train_patients' and 'train' keys in splits JSON. "
            f"Found keys: {list(s.keys())}"
        )

    return train_patients, train_files, val_files, test_files


def patient_id_from_file_id(file_id: str) -> str:
    """Strip the trailing session suffix: 'BraTS-MEN-00717-003' -> 'BraTS-MEN-00717'"""
    return file_id.rsplit("-", 1)[0]


def build_patient_to_files(train_files):
    """Map each patient ID to all their file IDs in the training set."""
    mapping = {}
    for fid in train_files:
        pid = patient_id_from_file_id(fid)
        mapping.setdefault(pid, []).append(fid)
    return mapping


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--splits_json",
        required=True,
        help="Path to the original brats_men_splits.json",
    )
    p.add_argument(
        "--output_dir",
        default=None,
        help="Directory to write subsampled splits into. "
        "Defaults to a 'label_efficiency' subfolder next to "
        "the input splits JSON.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--n_cases",
        type=int,
        nargs="+",
        default=None,
        help="Number of PATIENTS to keep (e.g. --n_cases 400 100 10)",
    )
    p.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=None,
        help="Fraction of PATIENTS to keep (e.g. --fractions 0.50)",
    )
    args = p.parse_args()

    if args.n_cases is None and args.fractions is None:
        p.error("Provide at least one of --n_cases or --fractions")

    train_patients, train_files, val_files, test_files = load_splits(args.splits_json)

    if args.output_dir:
        out_dir = args.output_dir
    else:
        out_dir = os.path.join(
            os.path.dirname(os.path.abspath(args.splits_json)),
            "label_efficiency",
        )
    os.makedirs(out_dir, exist_ok=True)

    n_patients_full = len(train_patients)
    n_files_full = len(train_files)

    print(f"Original splits:")
    print(f"  train patients: {n_patients_full}")
    print(
        f"  train files: {n_files_full} "
        f"(avg {n_files_full / n_patients_full:.2f} sessions/patient)"
    )
    print(f"  val files: {len(val_files)} (unchanged in all subsets)")
    print(f"  test files: {len(test_files)} (unchanged in all subsets)")
    print(f"  seed: {args.seed}")
    print(f"  output_dir: {out_dir}")
    print()

    patient_to_files = build_patient_to_files(train_files)

    missing = [p for p in train_patients if p not in patient_to_files]
    if missing:
        print(
            f"WARNING: {len(missing)} train_patients have no corresponding "
            f"train files: {missing[:5]}{'...' if len(missing) > 5 else ''}"
        )

    # Build target patient counts
    targets = set()
    if args.n_cases:
        for n in args.n_cases:
            if n >= n_patients_full:
                print(
                    f"  WARNING: --n_cases {n} >= full patient count "
                    f"({n_patients_full}), skipping"
                )
                continue
            targets.add(n)

    if args.fractions:
        for frac in args.fractions:
            n = max(1, round(n_patients_full * frac))
            targets.add(n)

    if not targets:
        print("No valid targets after filtering. Exiting.")
        return

    # Shuffle patients with fixed seed, sort first for determinism
    patients_sorted = sorted(train_patients)
    rng = random.Random(args.seed)
    shuffled = patients_sorted.copy()
    rng.shuffle(shuffled)

    for n in sorted(targets):
        patient_subset = shuffled[:n]
        frac = n / n_patients_full

        file_subset = []
        for pid in patient_subset:
            file_subset.extend(sorted(patient_to_files.get(pid, [])))

        out = {
            "train_patients": patient_subset,
            "train": file_subset,
            "val": val_files,
            "test": test_files,
            "metadata": {
                "n_train_patients": n,
                "n_train_files": len(file_subset),
                "n_train_patients_full": n_patients_full,
                "n_train_files_full": n_files_full,
                "fraction_patients": round(frac, 4),
                "seed": args.seed,
                "source": os.path.basename(args.splits_json),
            },
        }

        out_path = os.path.join(out_dir, f"brats_men_splits_{n}.json")
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

        print(
            f"  n={n} patients ({frac * 100:.1f}%) "
            f"-> {len(file_subset)} train files -> {out_path}"
        )

    print()
    print("Subsets are nested: smaller patient sets are strict subsets of larger ones.")
    print("Val and test file lists are identical in all output files.")
    print()
    print("Pass to your training scripts with:")
    print(f"  --splits_json {out_dir}/brats_men_splits_{n}.json")


if __name__ == "__main__":
    main()
