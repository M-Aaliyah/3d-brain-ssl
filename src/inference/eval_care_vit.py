#!/usr/bin/env python
"""
Inference + CARE-Whole Heart evaluation for ViT-Tiny downstream models.

Used for:
- VoCo ViT-Tiny
- Neuro-JEPA ViT-Tiny
- architecture-matched ViT-Tiny trained from scratch
- frozen/unfrozen variants using the same ViTSegLightning wrapper`

CARE preprocessed input:
.npy shape (2,D,H,W)
channel 0 = CT
channel 1 = segmentation label

Predictions are saved directly in the 1 mm isotropic preprocessed space and
then evaluated with evaluate_care.py.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(REPO_ROOT, "src")
for p in [SRC_ROOT, REPO_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from models.vit_segmentation_lightening import ViTSegLightning


def load_split_cases(splits_json: str, split: str):
    with open(splits_json) as f:
        splits = json.load(f)

    if split not in splits:
        raise ValueError(f"Split '{split}' not found in {splits_json}")
    return splits[split]


def run_case(model, case_id, data_dir, pred_dir, patch_size, overlap, device):
    data_path = os.path.join(data_dir, case_id + ".npy")
    data = np.load(data_path).astype(np.float32)

    if data.ndim != 4 or data.shape[0] != 2:
        raise ValueError(f"{case_id}: expected CARE shape (2,D,H,W), got {data.shape}")

    image = data[:1]
    x = torch.from_numpy(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = sliding_window_inference(
            inputs=x,
            roi_size=patch_size,
            sw_batch_size=1,
            predictor=model,
            overlap=overlap,
            mode="gaussian",
        )

    pred = torch.argmax(logits[0], dim=0).cpu().numpy().astype(np.uint8)

    if pred.shape != data.shape[1:]:
        raise ValueError(
            f"{case_id}: prediction shape {pred.shape} != GT shape {data.shape[1:]}"
        )

    np.save(os.path.join(pred_dir, case_id + ".npy"), pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--splits_json", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument(
        "--output_dir", required=True, help="Directory for .npy predictions"
    )
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--patch_size", type=int, default=96)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    pred_dir = Path(args.output_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    patch_size = (args.patch_size,) * 3

    print(f"Loading model from: {args.ckpt_path}")
    model = ViTSegLightning.load_from_checkpoint(
        args.ckpt_path,
        map_location=device,
    )
    model.eval().to(device)

    case_ids = load_split_cases(args.splits_json, args.split)
    if not case_ids:
        raise ValueError(f"No '{args.split}' cases found in {args.splits_json}")

    print(f"Running inference on {len(case_ids)} CARE '{args.split}' cases")

    for case_id in tqdm(case_ids, desc="CARE inference"):
        out_path = pred_dir / f"{case_id}.npy"
        if out_path.exists() and not args.overwrite:
            continue

        run_case(
            model=model,
            case_id=case_id,
            data_dir=args.data_dir,
            pred_dir=str(pred_dir),
            patch_size=patch_size,
            overlap=args.overlap,
            device=device,
        )

    print("\nRunning CARE Dice/HD95 evaluation ...")
    eval_script = os.path.join(SRC_ROOT, "eval", "evaluate_care.py")

    subprocess.run(
        [
            sys.executable,
            eval_script,
            "--pred_dir",
            str(pred_dir),
            "--data_dir",
            args.data_dir,
            "--output_dir",
            args.results_dir,
        ],
        check=True,
    )

    print(f"\nResults: {args.results_dir}/care_summary.csv")


if __name__ == "__main__":
    main()
