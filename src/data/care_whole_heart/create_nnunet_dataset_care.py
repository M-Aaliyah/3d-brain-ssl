#!/usr/bin/env python
"""
Convert CARE-Whole Heart into nnUNet format.

Creates:
    nnUNet_raw/Dataset002_CAREWholeHeart/
        imagesTr/  labelsTr/  dataset.json

Single CT channel. Label values are remapped from the dataset's encoding to contiguous indices.

Example usage:
python src/data/care_whole_heart/create_nnunet_dataset_care.py \
    --data_dir   /vol/biomedic2/bglocker_studproj/am525/data/CARE-Whole_Heart \
    --split_json artifacts/splits/care_splits.json \
    --nnunet_raw /vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/data/nnunet/nnUNet_raw
"""

import json
import shutil
import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
from tqdm import tqdm

CENTRE_DIRS = ["A_ct_train", "B_ct_train", "G_ct_train"]

LABEL_MAP = {0: 0, 205: 1, 420: 2, 500: 3, 550: 4, 600: 5, 820: 6, 850: 7}

LABEL_NAMES = {
    "background": 0,
    "LV_myocardium": 1,
    "left_atrium": 2,
    "left_ventricle": 3,
    "right_atrium": 4,
    "right_ventricle": 5,
    "ascending_aorta": 6,
    "pulmonary_artery": 7,
}


def find_case_dir(data_dir: Path, case_id: str) -> Path:
    for centre_dir in CENTRE_DIRS:
        if (data_dir / centre_dir / f"{case_id}_image.nii.gz").exists():
            return data_dir / centre_dir
    raise FileNotFoundError(f"No centre directory contains {case_id}")


def remap_label_file(src: Path, dst: Path):
    img = nib.load(str(src))
    seg = img.get_fdata()
    out = np.zeros_like(seg, dtype=np.uint8)
    for value in np.unique(seg):
        key = int(round(float(value)))
        if key not in LABEL_MAP:
            raise ValueError(f"Unexpected label {key} in {src}")
        out[seg == value] = LABEL_MAP[key]
    nib.save(nib.Nifti1Image(out, img.affine, img.header), str(dst))


def copy_case(case_id, data_dir, images_dir, labels_dir=None):
    case_dir = find_case_dir(data_dir, case_id)
    shutil.copy2(
        case_dir / f"{case_id}_image.nii.gz", images_dir / f"{case_id}_0000.nii.gz"
    )
    if labels_dir is not None:
        remap_label_file(
            case_dir / f"{case_id}_label.nii.gz", labels_dir / f"{case_id}.nii.gz"
        )


def main(args):
    data_dir = Path(args.data_dir)
    with open(args.split_json) as f:
        splits = json.load(f)

    dataset_dir = Path(args.nnunet_raw) / "Dataset002_CAREWholeHeart"
    imagesTr = dataset_dir / "imagesTr"
    labelsTr = dataset_dir / "labelsTr"
    imagesTs = dataset_dir / "imagesTs"
    labelsTs = dataset_dir / "labelsTs"
    for d in [imagesTr, labelsTr, imagesTs, labelsTs]:
        d.mkdir(parents=True, exist_ok=True)

    training_cases = splits["train"] + splits["val"]
    test_cases = splits["test"]

    print(f"Training (train+val): {len(training_cases)} cases")
    for case_id in tqdm(training_cases, desc="Train"):
        copy_case(case_id, data_dir, imagesTr, labelsTr)

    print(f"Test: {len(test_cases)} cases")
    for case_id in tqdm(test_cases, desc="Test"):
        copy_case(case_id, data_dir, imagesTs, labelsTs)

    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": LABEL_NAMES,
        "numTraining": len(training_cases),
        "file_ending": ".nii.gz",
    }
    with open(dataset_dir / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=4)

    print(f"\nDataset written to: {dataset_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split_json", required=True)
    p.add_argument("--nnunet_raw", required=True)
    main(p.parse_args())
