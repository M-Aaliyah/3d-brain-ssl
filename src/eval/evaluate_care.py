#!/usr/bin/env python
"""
Evaluate CARE-Whole Heart predictions with per-structure Dice and HD95.

This evaluator works directly in the downstream preprocessed space:
<data_dir>/<case_id>.npy : [CT, label], shape (2,D,H,W)
<pred_dir>/<case_id>.npy : predicted label map, shape (D,H,W)

CARE preprocessing resamples every case to 1 mm isotropic spacing, so HD95
is computed with spacing (1,1,1) mm by default. The evaluator can also read
target_spacing from each case .pkl when available.

Outputs:
    care_metrics.csv - per-case, per-structure Dice/HD95
    care_case_summary.csv - per-case macro-average across seven structures
    care_summary.csv - mean +- sample SD across test cases per structure plus a Macro row
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from batchgenerators.utilities.file_and_folder_operations import load_pickle

from care_metrics import CARE_LABELS, evaluate_case

LABEL_ORDER = list(CARE_LABELS.keys())


def load_spacing(data_dir: Path, case_id: str):
    pkl_path = data_dir / f"{case_id}.pkl"
    if not pkl_path.exists():
        return (1.0, 1.0, 1.0)

    props = load_pickle(str(pkl_path))
    spacing = props.get("target_spacing", [1.0, 1.0, 1.0])
    if len(spacing) != 3:
        raise ValueError(f"{case_id}: invalid target_spacing {spacing}")
    return tuple(float(x) for x in spacing)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument(
        "--data_dir",
        required=True,
        help="CARE preprocessed directory containing .npy + .pkl",
    )
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(pred_dir.glob("*.npy"))
    if not pred_files:
        raise FileNotFoundError(f"No .npy predictions found in {pred_dir}")

    all_rows = []

    print("=" * 80)
    print("CARE-Whole Heart evaluation: Dice + HD95")
    print("=" * 80)
    print(f"Predictions : {pred_dir}")
    print(f"GT/data     : {data_dir}")
    print(f"Cases       : {len(pred_files)}")

    for pred_file in tqdm(pred_files, desc="Evaluating"):
        case_id = pred_file.stem
        data_file = data_dir / f"{case_id}.npy"

        if not data_file.exists():
            raise FileNotFoundError(f"Missing CARE data/GT for {case_id}: {data_file}")

        pred = np.load(pred_file)
        data = np.load(data_file, mmap_mode="r")

        if data.ndim != 4 or data.shape[0] != 2:
            raise ValueError(
                f"{case_id}: expected CARE data shape (2,D,H,W), got {data.shape}"
            )

        gt = np.asarray(data[1])
        spacing = load_spacing(data_dir, case_id)

        for row in evaluate_case(pred, gt, spacing):
            row["Case"] = case_id
            row["Spacing_X"] = spacing[0]
            row["Spacing_Y"] = spacing[1]
            row["Spacing_Z"] = spacing[2]
            all_rows.append(row)

    results = pd.DataFrame(all_rows)
    first_cols = ["Case", "Label", "Structure", "LabelValue", "Dice", "HD95"]
    results = results[first_cols + [c for c in results.columns if c not in first_cols]]

    metrics_csv = output_dir / "care_metrics.csv"
    results.to_csv(metrics_csv, index=False)

    # Macro-average within each case first
    case_summary = results.groupby("Case", as_index=False).agg(
        Mean_Dice=("Dice", "mean"),
        Mean_HD95=("HD95", "mean"),
        Empty_GT=("Empty_GT", "sum"),
        Empty_Predictions=("Empty_Pred", "sum"),
        HD95_EmptyPenalties=("HD95_EmptyPenalty", "sum"),
    )
    case_summary_csv = output_dir / "care_case_summary.csv"
    case_summary.to_csv(case_summary_csv, index=False)

    # Mean +- sample SD across cases for each structure
    per_structure = (
        results.groupby(["Label", "Structure"], sort=False)
        .agg(
            Mean_Dice=("Dice", "mean"),
            SD_Dice=("Dice", "std"),
            Mean_HD95=("HD95", "mean"),
            SD_HD95=("HD95", "std"),
            Empty_GT=("Empty_GT", "sum"),
            Empty_Predictions=("Empty_Pred", "sum"),
            HD95_EmptyPenalties=("HD95_EmptyPenalty", "sum"),
        )
        .reset_index()
    )

    order = {label: i for i, label in enumerate(LABEL_ORDER)}
    per_structure["_order"] = per_structure["Label"].map(order)
    per_structure = per_structure.sort_values("_order").drop(columns="_order")

    macro_row = pd.DataFrame(
        [
            {
                "Label": "Macro",
                "Structure": "Macro mean across 7 structures",
                "Mean_Dice": case_summary["Mean_Dice"].mean(),
                "SD_Dice": case_summary["Mean_Dice"].std(),
                "Mean_HD95": case_summary["Mean_HD95"].mean(),
                "SD_HD95": case_summary["Mean_HD95"].std(),
                "Empty_GT": int(results["Empty_GT"].sum()),
                "Empty_Predictions": int(results["Empty_Pred"].sum()),
                "HD95_EmptyPenalties": int(results["HD95_EmptyPenalty"].sum()),
            }
        ]
    )

    summary = pd.concat([per_structure, macro_row], ignore_index=True)
    summary_csv = output_dir / "care_summary.csv"
    summary.to_csv(summary_csv, index=False)

    print("\n=== CARE mean +- SD across cases ===")
    for _, row in summary.iterrows():
        print(
            f"{row['Label']:5s} | "
            f"Dice {row['Mean_Dice']:.3f} +- {row['SD_Dice']:.3f} | "
            f"HD95 {row['Mean_HD95']:.3f} +- {row['SD_HD95']:.3f} mm"
        )

    n_penalties = int(results["HD95_EmptyPenalty"].sum())
    n_empty_gt = int(results["Empty_GT"].sum())

    if n_empty_gt:
        print(f"\nWARNING: {n_empty_gt} GT class-case masks are empty.")
    if n_penalties:
        print(
            f"WARNING: {n_penalties} class-case pairs used the finite "
            "empty-prediction HD95 penalty."
        )

    print(f"\nPer-case/per-structure metrics: {metrics_csv}")
    print(f"Per-case macro summary:         {case_summary_csv}")
    print(f"Aggregate summary:              {summary_csv}")


if __name__ == "__main__":
    main()
