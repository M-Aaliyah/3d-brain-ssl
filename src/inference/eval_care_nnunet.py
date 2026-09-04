#!/usr/bin/env python
"""
CARE nnU-Net evaluation for:
  - full labelled training set
  - 21-case label-efficiency model
  - 6-case label-efficiency model
  - 1-case label-efficiency model

After training, the best checkpoint is used to predict the held-out test set using the slurm script.
This script is then run to evaluate the predictions. The predictions are converted to the cardiac
preprocessing space and evaluated with the existing CARE Dice/HD95 evaluator like the other CARE models.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from skimage.transform import resize

TRAINERS = {
    "full": "nnUNetTrainer_150epochs_SingleFold",
    "n21": "nnUNetTrainer_150epochs_CARE_LabelEff_21",
    "n6": "nnUNetTrainer_150epochs_CARE_LabelEff_6",
    "n1": "nnUNetTrainer_150epochs_CARE_LabelEff_1",
}

RAW_TO_CONTIG = {
    0: 0,
    205: 1,  # LV myocardium
    420: 2,  # left atrium
    500: 3,  # left ventricle
    550: 4,  # right atrium
    600: 5,  # right ventricle
    820: 6,  # ascending aorta
    850: 7,  # pulmonary artery
}


def load_pickle(path: Path):
    import pickle

    with open(path, "rb") as f:
        return pickle.load(f)


def load_test_cases(path: Path):
    with open(path) as f:
        split = json.load(f)
    cases = split["test"]
    if not cases:
        raise RuntimeError(f"No test cases found in {path}")
    return cases


def check_images_ts(images_ts: Path, cases):
    expected = set(cases)
    found = {
        f.name.replace("_0000.nii.gz", "") for f in images_ts.glob("*_0000.nii.gz")
    }

    missing = sorted(expected - found)
    unexpected = sorted(found - expected)

    print(f"Expected test cases: {len(expected)}")
    print(f"Found in imagesTs:  {len(found)}")

    if missing or unexpected:
        raise RuntimeError(
            "imagesTs does not exactly match care_splits.json test set.\n"
            f"Missing: {missing}\nUnexpected: {unexpected}"
        )

    print("imagesTs exactly matches the fixed CARE test split.")


def remap_if_needed(seg: np.ndarray, case_id: str):
    seg = np.rint(seg).astype(np.int32)
    values = set(np.unique(seg).tolist())

    if values.issubset(set(range(8))):
        return seg.astype(np.uint8)

    if values.issubset(set(RAW_TO_CONTIG)):
        out = np.zeros(seg.shape, dtype=np.uint8)
        for raw, new in RAW_TO_CONTIG.items():
            out[seg == raw] = new
        return out

    raise RuntimeError(f"{case_id}: unexpected prediction labels: {sorted(values)}")


def to_las(nii: nib.Nifti1Image):
    current = nib.orientations.io_orientation(nii.affine)
    target = nib.orientations.axcodes2ornt(("L", "A", "S"))
    transform = nib.orientations.ornt_transform(current, target)
    return nii.as_reoriented(transform)


def convert_to_project_space(
    pred_file: Path,
    case_id: str,
    care_data_dir: Path,
    out_file: Path,
):
    """
    nnU-Net predicts in the original CARE NIfTI geometry.

    Project preprocessing:
      original -> LAS -> crop -> resample to 1 mm isotropic.

    We reproduce the label-side spatial operations:
      LAS -> stored bbox crop -> nearest-neighbour resize to the exact
      preprocessed target shape.
    """
    project_file = care_data_dir / f"{case_id}.npy"
    props_file = care_data_dir / f"{case_id}.pkl"

    if not project_file.exists():
        raise FileNotFoundError(project_file)
    if not props_file.exists():
        raise FileNotFoundError(props_file)

    project = np.load(project_file, mmap_mode="r")
    if project.ndim != 4 or project.shape[0] != 2:
        raise RuntimeError(
            f"{case_id}: expected CARE array (2,D,H,W), got {project.shape}"
        )

    target_shape = tuple(int(v) for v in project.shape[1:])
    props = load_pickle(props_file)

    bbox = props["crop_to_nonzero"]
    original_shape = tuple(int(v) for v in props["original_shape"])

    pred_nii = to_las(nib.load(str(pred_file)))
    orientation = nib.aff2axcodes(pred_nii.affine)
    pred = np.rint(pred_nii.get_fdata()).astype(np.int32)

    if orientation != ("L", "A", "S"):
        raise RuntimeError(f"{case_id}: failed to reorient prediction to LAS")

    if pred.shape != original_shape:
        raise RuntimeError(
            f"{case_id}: prediction LAS shape {pred.shape} does not match "
            f"stored original_shape {original_shape}"
        )

    cropped = pred[
        int(bbox[0][0]) : int(bbox[0][1]),
        int(bbox[1][0]) : int(bbox[1][1]),
        int(bbox[2][0]) : int(bbox[2][1]),
    ]

    if cropped.shape != target_shape:
        cropped = resize(
            cropped,
            output_shape=target_shape,
            order=0,
            mode="edge",
            cval=0,
            clip=True,
            preserve_range=True,
            anti_aliasing=False,
        )

    converted = remap_if_needed(cropped, case_id)

    gt_shape = tuple(project[1].shape)
    if converted.shape != gt_shape:
        raise RuntimeError(
            f"{case_id}: converted prediction {converted.shape} != GT {gt_shape}"
        )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_file, converted)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--care_data_dir", required=True)
    p.add_argument("--splits_json", required=True)
    p.add_argument("--dataset_name", default="Dataset002_CAREWholeHeart")
    p.add_argument("--dataset_id", default="2")
    p.add_argument("--config", default="3d_fullres")
    p.add_argument("--plans", default="nnUNetPlans")
    p.add_argument("--checkpoint", default="checkpoint_best.pth")
    p.add_argument(
        "--runs",
        nargs="+",
        choices=list(TRAINERS),
        default=["full", "n21", "n6", "n1"],
    )
    p.add_argument(
        "--evaluate_script",
        default=None,
        help="Path to existing common evaluate_care.py. "
        "Defaults to <repo>/src/eval/evaluate_care.py",
    )
    args = p.parse_args()

    repo = Path(args.repo)
    care_data_dir = Path(args.care_data_dir)
    splits_json = Path(args.splits_json)

    nnunet_raw = Path(os.environ["nnUNet_raw"])
    nnunet_results = Path(os.environ["nnUNet_results"])

    dataset_root = nnunet_raw / args.dataset_name
    images_ts = dataset_root / "imagesTs"

    if not images_ts.exists():
        raise FileNotFoundError(images_ts)

    cases = load_test_cases(splits_json)
    check_images_ts(images_ts, cases)

    predictor = shutil.which("nnUNetv2_predict")
    if predictor is None:
        raise RuntimeError("nnUNetv2_predict not found in the active environment")

    evaluate_script = (
        Path(args.evaluate_script)
        if args.evaluate_script
        else repo / "src/eval/evaluate_care.py"
    )
    if not evaluate_script.exists():
        raise FileNotFoundError(f"Common CARE evaluator not found: {evaluate_script}")

    for tag in args.runs:
        trainer = TRAINERS[tag]

        model_dir = (
            nnunet_results
            / args.dataset_name
            / f"{trainer}__{args.plans}__{args.config}"
            / "fold_0"
        )
        checkpoint = model_dir / args.checkpoint
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)

        pred_nii_dir = (
            repo / "artifacts/predictions/nnunet/care" / f"{tag}_bestckpt_nifti"
        )
        pred_npy_dir = (
            repo / "artifacts/predictions/nnunet/care" / f"{tag}_bestckpt_npy"
        )
        results_dir = repo / "artifacts/results/nnunet/care" / f"{tag}_bestckpt"

        pred_nii_dir.mkdir(parents=True, exist_ok=True)
        pred_npy_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 72)
        print(f"CARE nnU-Net: {tag}")
        print(f"Trainer: {trainer}")
        print(f"Checkpoint: {args.checkpoint}")
        print("=" * 72)

        predict_cmd = [
            predictor,
            "-d",
            args.dataset_id,
            "-i",
            str(images_ts),
            "-o",
            str(pred_nii_dir),
            "-f",
            "0",
            "-tr",
            trainer,
            "-c",
            args.config,
            "-p",
            args.plans,
            "-chk",
            args.checkpoint,
        ]

        print("RUN:", " ".join(predict_cmd), flush=True)
        subprocess.run(predict_cmd, check=True)

        produced = list(pred_nii_dir.glob("*.nii.gz"))
        print(f"Predictions produced: {len(produced)}")
        if len(produced) != len(cases):
            raise RuntimeError(
                f"Expected {len(cases)} predictions, found {len(produced)}"
            )

        for case_id in cases:
            pred_file = pred_nii_dir / f"{case_id}.nii.gz"
            if not pred_file.exists():
                raise FileNotFoundError(pred_file)

            convert_to_project_space(
                pred_file=pred_file,
                case_id=case_id,
                care_data_dir=care_data_dir,
                out_file=pred_npy_dir / f"{case_id}.npy",
            )

        eval_cmd = [
            sys.executable,
            str(evaluate_script),
            "--pred_dir",
            str(pred_npy_dir),
            "--data_dir",
            str(care_data_dir),
            "--output_dir",
            str(results_dir),
        ]

        print("EVAL:", " ".join(eval_cmd), flush=True)
        subprocess.run(eval_cmd, check=True)

        print(f"Finished {tag}")
        print(f"Results: {results_dir / 'care_summary.csv'}")


if __name__ == "__main__":
    main()
