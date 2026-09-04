#!/usr/bin/env python
"""
Compute mean +- sample SD for CARE Dice and HD95 from care_metrics.csv.
"""

import argparse
from datetime import datetime
from pathlib import Path
import pandas as pd

LABELS = ["MYO", "LA", "LV", "RA", "RV", "AO", "PA"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    required = {"Case", "Label", "Dice", "HD95"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    lines = [
        f"Model : {args.model}",
        f"CSV   : {args.csv}",
        f"Cases : {df['Case'].nunique()}",
        f"Date  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 68,
    ]

    for label in LABELS:
        sub = df[df["Label"] == label]
        if sub.empty:
            raise ValueError(f"No rows found for label {label}")

        lines.extend(
            [
                f"\n{label}",
                f"  {'Dice':20s}: {sub['Dice'].mean():.3f} +- {sub['Dice'].std():.3f}",
                f"  {'HD95 (mm)':20s}: {sub['HD95'].mean():.3f} +- {sub['HD95'].std():.3f}",
            ]
        )

    case_macro = df.groupby("Case").agg(
        Mean_Dice=("Dice", "mean"),
        Mean_HD95=("HD95", "mean"),
    )

    lines.extend(
        [
            "\nMacro mean across 7 structures",
            f"  {'Dice':20s}: "
            f"{case_macro['Mean_Dice'].mean():.3f} +- "
            f"{case_macro['Mean_Dice'].std():.3f}",
            f"  {'HD95 (mm)':20s}: "
            f"{case_macro['Mean_HD95'].mean():.3f} +- "
            f"{case_macro['Mean_HD95'].std():.3f}",
        ]
    )

    if "Empty_GT" in df.columns:
        lines.append(f"\nEmpty GT class-case pairs: {int(df['Empty_GT'].sum())}")
    if "Empty_Pred" in df.columns:
        lines.append(f"Empty predicted class-case pairs: {int(df['Empty_Pred'].sum())}")
    if "HD95_EmptyPenalty" in df.columns:
        lines.append(
            f"HD95 empty-mask penalties used:   "
            f"{int(df['HD95_EmptyPenalty'].sum())}"
        )

    output = "\n".join(lines)
    print(output)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output + "\n")

    print(f"\nLog written to: {out_path}")


if __name__ == "__main__":
    main()
