#!/usr/bin/env python
"""
Converts a predefined splits JSON into an nnU-Net splits_final.json so that
nnU-Net trains on exactly the same partition as the controlled experiments.

Works for any dataset whose splits JSON has plain train/val/test keys
(BraTS-MEN, CARE-Whole Heart).

Folds 1-4 are copies of fold 0 so nnUNet doesn't error if accidentally
called, but only fold 0 is trained.

Case IDs must match imagesTr filenames without modality suffix, e.g.
"BraTS-MEN-00008-000" (not "BraTS-MEN-00008-000_0001.nii.gz").

Usage example:
    python create_nnunet_full_splits.py \
        --splits_json artifacts/splits/brats_men_splits.json \
        --output     data/nnunet/nnUNet_preprocessed/Dataset001_BraTSMEN/splits_final.json

Then train:
    nnUNetv2_train 1 3d_fullres 0 -tr nnUNetTrainer_150epochs --npz
"""

import argparse
import json
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits_json", required=True, help="Path to splits.json")
    p.add_argument("--output", required=True, help="Path to write splits_final.json ")
    args = p.parse_args()

    with open(args.splits_json) as f:
        s = json.load(f)

    train_files = s["train"]
    val_files = s["val"]

    print(f"Train files : {len(train_files)}")
    print(f"Val files   : {len(val_files)}")

    fold0 = {"train": sorted(train_files), "val": sorted(val_files)}
    splits_final = [fold0] * 5
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    with open(args.output, "w") as f:
        json.dump(splits_final, f, indent=2)

    print(f"\nWrote splits_final.json -> {args.output}")
    print(f"  fold 0 train : {len(fold0['train'])} cases")
    print(f"  fold 0 val   : {len(fold0['val'])} cases")
    print(f"  folds 1-4    : copies of fold 0 (do not train these)")


if __name__ == "__main__":
    main()
