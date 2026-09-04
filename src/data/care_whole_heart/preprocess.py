#!/usr/bin/env python
"""
Preprocess CARE-Whole Heart CT into the .npy + .pkl format used for downstream
finetuning, matching the layout of the preprocessed BraTS-MEN data but with CT
intensity handling identical to the cardiac SSL pretraining corpus.

Output per case:
<case_id>.npy - (2, D, H, W) float32: [image, label]
<case_id>.pkl - metadata including crop_to_nonzero, read by the evaluation
                scripts to place predictions back into original image space

Steps:
  1. Reorient image and label to LAS.
  2. Remap challenge label values (0, 205, 420, 500, 550, 600, 820, 850) to
     contiguous class indices 0-7.
  3. Crop to the bounding box of voxels above -450 HU, computed on raw HU
  4. Resample to 1mm isotropic
  5. Clip to [-450, 900] HU and scale to [0, 1]

Example:
python src/data/care_whole_heart/preprocess.py \
    --data_dir   /vol/biomedic2/bglocker_studproj/am525/data/CARE-Whole_Heart \
    --output_dir /vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE \
    --num_workers 8
"""

import os
import sys
import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import nibabel as nib
from tqdm import tqdm
from skimage.transform import resize
from batchgenerators.utilities.file_and_folder_operations import (
    save_pickle,
    maybe_mkdir_p as ensure_dir_exists,
)

CLIP_MIN, CLIP_MAX = -450.0, 900.0
CROP_THRESHOLD = CLIP_MIN

# Matches the orientation of the cardiac SSL pretraining dataset
TARGET_ORIENTATION = ("L", "A", "S")

# CARE-Whole Heart challenge label values
LABEL_MAP = {
    0: 0,  # background
    205: 1,  # left ventricular myocardium
    420: 2,  # left atrial blood cavity
    500: 3,  # left ventricular blood cavity
    550: 4,  # right atrial blood cavity
    600: 5,  # right ventricular blood cavity
    820: 6,  # ascending aorta
    850: 7,  # pulmonary artery
}
NUM_CLASSES = 8

CENTRE_DIRS = ["A_ct_train", "B_ct_train", "G_ct_train"]

LOG_DIR = "/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/preprocessing"


def setup_logging(log_dir: str) -> str:
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"preprocess_care_{stamp}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return log_path


def get_nib_spacing(nib_img):
    return np.abs(np.diag(nib_img.affine)[:3]).tolist()


def reorient(nib_img, axcodes=TARGET_ORIENTATION):
    target_ornt = nib.orientations.axcodes2ornt(axcodes)
    current_ornt = nib.orientations.io_orientation(nib_img.affine)
    transform = nib.orientations.ornt_transform(current_ornt, target_ornt)
    return nib_img.as_reoriented(transform)


def resample_volume(vol, original_spacing, target_spacing=(1.0, 1.0, 1.0), order=3):
    original_spacing = np.array(original_spacing)
    target_spacing = np.array(target_spacing)
    original_size = np.array(vol.shape)
    target_size = np.round(original_size * original_spacing / target_spacing).astype(
        int
    )
    target_size = np.maximum(target_size, 1)
    if np.all(original_size == target_size):
        return vol.astype(np.float32)
    return resize(
        vol.astype(np.float32),
        target_size,
        order=order,
        mode="edge",
        cval=0,
        anti_aliasing=False,
        preserve_range=True,
    ).astype(np.float32)


def get_bbox_above_threshold(vol, threshold=CROP_THRESHOLD):
    mask = vol > threshold
    if not mask.any():
        return [[0, vol.shape[i]] for i in range(3)]
    coords = np.array(np.nonzero(mask))
    mins = coords.min(axis=1)
    maxs = coords.max(axis=1) + 1
    return [[int(mins[i]), int(maxs[i])] for i in range(3)]


def crop_to_box(vol, bbox):
    return vol[
        bbox[0][0] : bbox[0][1], bbox[1][0] : bbox[1][1], bbox[2][0] : bbox[2][1]
    ]


def clip_and_scale(vol):
    vol = np.clip(vol, CLIP_MIN, CLIP_MAX)
    return ((vol - CLIP_MIN) / (CLIP_MAX - CLIP_MIN)).astype(np.float32)


def remap_labels(seg):
    """Map challenge label values to contiguous indices. Tolerates data that
    has already been remapped."""
    present = set(int(round(float(v))) for v in np.unique(seg))
    if present.issubset(set(range(NUM_CLASSES))):
        return seg.astype(np.float32)
    unknown = present - set(LABEL_MAP)
    if unknown:
        raise ValueError(
            f"Unexpected label values {sorted(unknown)}; "
            f"expected {sorted(LABEL_MAP)} or 0-{NUM_CLASSES - 1}"
        )
    out = np.zeros_like(seg, dtype=np.float32)
    for value in np.unique(seg):
        out[seg == value] = LABEL_MAP[int(round(float(value)))]
    return out


def get_foreground_locations(label, max_locs=100000):
    locs = np.array(np.nonzero(label)).T[::10].tolist()
    if len(locs) > max_locs:
        locs = locs[:: round(len(locs) / max_locs)]
    return {"1": locs} if locs else {}


def preprocess_case(
    image_path: Path,
    label_path: Path,
    case_id: str,
    centre: str,
    output_dir: Path,
    target_spacing=(1.0, 1.0, 1.0),
):
    img_raw = nib.load(str(image_path))
    seg_raw = nib.load(str(label_path))

    # A small number of cases have an all-zero affine in the image header while
    # the corresponding label file has a valid one
    affine_repaired = False
    if not np.any(img_raw.affine[:3, :3]):
        if img_raw.shape != seg_raw.shape:
            raise ValueError(
                f"Image affine is degenerate and shapes differ "
                f"({img_raw.shape} vs {seg_raw.shape}); cannot repair"
            )
        if not np.any(seg_raw.affine[:3, :3]):
            raise ValueError("Both image and label affines are degenerate")
        img_raw = nib.Nifti1Image(img_raw.get_fdata(dtype=np.float32), seg_raw.affine)
        affine_repaired = True
        logging.warning(
            f"{case_id}: image affine was degenerate; "
            f"substituted the affine from the label file"
        )

    original_orientation = nib.aff2axcodes(img_raw.affine)

    img_nib = reorient(img_raw)
    seg_nib = reorient(seg_raw)

    spacing = get_nib_spacing(img_nib)
    vol = img_nib.get_fdata(dtype=np.float32)
    seg = seg_nib.get_fdata(dtype=np.float32)

    if vol.shape != seg.shape:
        raise ValueError(f"Image {vol.shape} and label {seg.shape} shapes differ")

    original_shape = list(vol.shape)

    # Remap before resampling: interpolating between the sparse challenge
    # label values would produce values outside the label set
    seg = remap_labels(np.round(seg))

    # Crop on raw HU, before clipping
    bbox = get_bbox_above_threshold(vol)
    vol = crop_to_box(vol, bbox)
    seg = crop_to_box(seg, bbox)
    size_before = list(vol.shape)

    vol = resample_volume(vol, spacing, target_spacing, order=3)
    seg = resample_volume(seg, spacing, target_spacing, order=0)
    size_after = list(vol.shape)

    vol = clip_and_scale(vol)
    seg = np.round(seg).astype(np.float32)

    present = set(np.unique(seg).astype(int).tolist())
    if not present.issubset(set(range(NUM_CLASSES))):
        raise ValueError(f"Post-resample label values {sorted(present)} out of range")

    stacked = np.stack([vol, seg], axis=0).astype(np.float32)

    metadata = {
        "foreground_locations": get_foreground_locations(seg),
        "crop_to_nonzero": bbox,
        "size_before_transpose": size_before,
        "size_after_transpose": size_after,
        "original_spacing": spacing,
        "target_spacing": list(target_spacing),
        "original_shape": original_shape,
        "original_orientation": "".join(str(a) for a in original_orientation),
        "target_orientation": "".join(TARGET_ORIENTATION),
        "case_id": case_id,
        "centre": centre,
        "labels_present": sorted(present),
        "affine_repaired": affine_repaired,
        "has_label": True,
    }

    np.save(str(output_dir / (case_id + ".npy")), stacked)
    save_pickle(metadata, str(output_dir / (case_id + ".pkl")))


def _worker(task):
    image_path, label_path, case_id, centre, output_dir, target_spacing = task
    try:
        preprocess_case(
            image_path, label_path, case_id, centre, Path(output_dir), target_spacing
        )
        return case_id, None
    except Exception as e:
        return case_id, str(e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        required=True,
        help="CARE-Whole_Heart root containing A_ct_train etc.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--target_spacing", type=float, nargs=3, default=[1.0, 1.0, 1.0]
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Parallel workers; use 1 for sequential",
    )
    parser.add_argument("--log_dir", default=LOG_DIR)
    args = parser.parse_args()

    log_path = setup_logging(args.log_dir)
    logging.info(f"Log file: {log_path}")

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    ensure_dir_exists(str(output_dir))
    target_spacing = tuple(args.target_spacing)

    logging.info(f"Data dir    : {data_dir}")
    logging.info(f"Output dir  : {output_dir}")
    logging.info(f"Spacing     : {target_spacing}")
    logging.info(
        f"Orientation : {''.join(TARGET_ORIENTATION)} "
        f"(matches cardiac pretraining corpus)"
    )
    logging.info(f"Workers     : {args.num_workers}")

    cases = []
    for centre_dir in CENTRE_DIRS:
        d = data_dir / centre_dir
        if not d.is_dir():
            raise FileNotFoundError(f"Missing centre directory: {d}")
        centre = centre_dir.split("_")[0]
        n_centre = 0
        for img in sorted(d.glob("*_image.nii.gz")):
            case_id = img.name.replace("_image.nii.gz", "")
            lbl = d / f"{case_id}_label.nii.gz"
            if not lbl.exists():
                logging.warning(f"No label for {case_id}, skipping")
                continue
            cases.append((img, lbl, case_id, centre))
            n_centre += 1
        logging.info(f"Centre {centre}: {n_centre} labelled cases")

    pending = [c for c in cases if not (output_dir / (c[2] + ".npy")).exists()]
    logging.info(f"Total {len(cases)} cases, {len(pending)} to process")

    tasks = [
        (img, lbl, cid, centre, str(output_dir), target_spacing)
        for img, lbl, cid, centre in pending
    ]

    errors = []
    if args.num_workers <= 1:
        for task in tqdm(tasks, desc="Preprocessing"):
            cid, err = _worker(task)
            if err:
                logging.error(f"Failed {cid}: {err}")
                errors.append((cid, err))
    else:
        from multiprocessing import Pool

        with Pool(processes=args.num_workers) as pool:
            results = list(
                tqdm(
                    pool.imap_unordered(_worker, tasks),
                    total=len(tasks),
                    desc=f"Preprocessing ({args.num_workers} workers)",
                )
            )
        for cid, err in results:
            if err:
                logging.error(f"Failed {cid}: {err}")
                errors.append((cid, err))

    n_done = len(cases) - len(errors)
    logging.info(f"Done. {n_done}/{len(cases)} cases preprocessed.")
    if errors:
        logging.error(f"{len(errors)} failures:")
        for cid, err in errors:
            logging.error(f"  {cid}: {err}")


if __name__ == "__main__":
    main()
