#!/usr/bin/env python
"""
Inference + BraTS-MEN evaluation for a finetuned ViTSegmentationModel (VoCo-ViT or NeuroJEPA-ViT).
"""

import os, sys, json, argparse, subprocess
from pathlib import Path
import cc3d
import torch
import numpy as np
import nibabel as nib
from tqdm import tqdm
from monai.inferers import sliding_window_inference
from batchgenerators.utilities.file_and_folder_operations import load_pickle

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(REPO_ROOT, "src")
for p in [SRC_ROOT, REPO_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from models.vit_segmentation_lightening import ViTSegLightning

BRATS_MEN_ORIGINAL_SIZE = (240, 240, 155)


def load_split_cases(splits_json, split):
    with open(splits_json) as f:
        s = json.load(f)
    if "train" in s and "val" in s:
        return s[split]
    if "splits" in s:
        return s.get("test", []) if split == "test" else s["splits"][0][split]
    raise ValueError("Unrecognised splits json")


def keep_largest_component(pred):
    out = np.zeros_like(pred)
    for cls in [1, 2, 3]:
        mask = (pred == cls).astype(np.uint8)
        if mask.sum() == 0:
            continue
        labels = cc3d.connected_components(mask, connectivity=26)
        if labels.max() == 0:
            continue
        largest = np.argmax(np.bincount(labels.flat)[1:]) + 1
        out[labels == largest] = cls
    return out


def unpad_to_original(pred, pkl_path):
    bbox = load_pickle(pkl_path)["crop_to_nonzero"]
    out = np.zeros(BRATS_MEN_ORIGINAL_SIZE, dtype=pred.dtype)
    out[bbox[0][0] : bbox[0][1], bbox[1][0] : bbox[1][1], bbox[2][0] : bbox[2][1]] = (
        pred
    )
    return out


def run_case(model, case_id, data_dir, pred_dir, gt_dir, patch_size, overlap, device):
    data = np.load(os.path.join(data_dir, case_id + ".npy")).astype(
        np.float32
    )  # (5,D,H,W)
    image, label = data[:4], data[4]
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
    pred = keep_largest_component(pred)
    pkl = os.path.join(data_dir, case_id + ".pkl")
    pred = unpad_to_original(pred, pkl)
    label = unpad_to_original(label.astype(np.uint8), pkl)
    affine = np.eye(4)
    nib.save(nib.Nifti1Image(pred, affine), os.path.join(pred_dir, case_id + ".nii.gz"))
    nib.save(nib.Nifti1Image(label, affine), os.path.join(gt_dir, case_id + ".nii.gz"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_path", required=True)
    ap.add_argument("--splits_json", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--patch_size", type=int, default=96)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()

    pred_dir = args.output_dir
    gt_dir = args.output_dir.rstrip("/") + "_gt"
    for d in [pred_dir, gt_dir, args.results_dir]:
        Path(d).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    patch_size = (args.patch_size,) * 3

    print(f"Loading model from: {args.ckpt_path}")
    model = ViTSegLightning.load_from_checkpoint(args.ckpt_path, map_location=device)
    model.eval().to(device)

    case_ids = load_split_cases(args.splits_json, args.split)
    print(f"Running inference on {len(case_ids)} '{args.split}' cases")
    for case_id in tqdm(case_ids, desc="Inference"):
        if os.path.exists(os.path.join(pred_dir, case_id + ".nii.gz")):
            continue
        run_case(
            model,
            case_id,
            args.data_dir,
            pred_dir,
            gt_dir,
            patch_size,
            args.overlap,
            device,
        )

    print(f"\nPredictions -> {pred_dir}\nRunning BraTS-MEN evaluation ...")
    eval_script = os.path.join(SRC_ROOT, "eval", "evaluate_brats_men.py")
    subprocess.run(
        [
            sys.executable,
            eval_script,
            "--pred_dir",
            pred_dir,
            "--gt_dir",
            gt_dir,
            "--output_dir",
            args.results_dir,
        ],
        check=True,
    )
    print(f"\nResults: {args.results_dir}/brats_men_summary.csv")


if __name__ == "__main__":
    main()
