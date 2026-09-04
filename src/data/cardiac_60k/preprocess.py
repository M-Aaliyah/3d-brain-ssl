#!/usr/bin/env python
"""
Convert aipod cardiac CT (studies_nifti_resampled/) into a flat .npy directory
matching FOMO60K's PretrainDataset layout:
<out_dir>/<short_id>.npy - plain 3D float32 array, no channel dim

Preprocessing applied to each volume:
- Crop to nonzero (threshold = -450 HU, applied on RAW HU values before clipping;
  set equal to CLIP_MIN so the cropped region is exactly the tissue that retains
  non-degenerate values after clipping)
- HU clip to [-450, 900] (derived from the 1st-99th percentile of tissue HU
  across 100 sampled volumes), then linear min-max scale to [0, 1]
"""

import os
import csv
import json
import argparse
import numpy as np
import nibabel as nib
from multiprocessing import Pool

AIPOD_ROOT = "/vol/biodata/projects/aipod_October2025/studies_nifti_resampled"
MANIFEST = os.path.join(AIPOD_ROOT, "standardization_stats_filenames.csv")

# Cardiac HU window, derived from the 1st-99th percentile of tissue HU across 100 sampled volumes
CLIP_MIN, CLIP_MAX = (
    -450.0,
    900.0,
)
CROP_THRESHOLD = CLIP_MIN # crop to nonzero tissue


def crop_to_nonzero(vol: np.ndarray, threshold: float = CROP_THRESHOLD) -> np.ndarray:
    """Crop to the bounding box of voxels above `threshold`, i.e. real tissue
    rather than air/padding. Applied on the RAW (pre-clip) HU volume so the
    crop reflects true anatomical extent, not an artefact of the clip window."""
    mask = vol > threshold
    if not mask.any():
        return vol
    coords = np.array(np.nonzero(mask))
    mins = coords.min(axis=1)
    maxs = coords.max(axis=1) + 1
    return vol[mins[0] : maxs[0], mins[1] : maxs[1], mins[2] : maxs[2]]


def clip_and_scale(vol: np.ndarray) -> np.ndarray:
    """HU clip then linear rescale to [0, 1]."""
    vol = np.clip(vol, CLIP_MIN, CLIP_MAX)
    vol = (vol - CLIP_MIN) / (CLIP_MAX - CLIP_MIN)
    return vol.astype(np.float32)


def process_one(args):
    idx, rel_path, out_dir = args
    short_id = f"cardiac_{idx:06d}"
    out_path = os.path.join(out_dir, short_id + ".npy")
    if os.path.exists(out_path):
        return short_id, "skip"
    try:
        full_path = os.path.join(AIPOD_ROOT, rel_path)
        img = nib.load(full_path)
        vol = img.get_fdata(dtype=np.float32)
        vol = crop_to_nonzero(vol)
        vol = clip_and_scale(vol)
        np.save(out_path, vol)
        return short_id, "ok"
    except Exception as e:
        return short_id, f"fail: {e}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out_dir",
        required=True,
        help="e.g. /vol/biomedic2/bglocker_studproj/am525/data/cardiac60k-preprocessed/Cardiac60k",
    )
    p.add_argument(
        "--ids_out",
        required=True,
        help="e.g. artifacts/splits/cardiac60k_ids.json -- consumed by cardiac60k_splits.py",
    )
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process only first N rows (for a quick test run)",
    )
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(MANIFEST) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row[0] for row in reader]

    if args.limit:
        rows = rows[: args.limit]

    print(f"Found {len(rows)} volumes in manifest")

    tasks = [(i, rel_path, args.out_dir) for i, rel_path in enumerate(rows)]

    results = []
    with Pool(args.num_workers) as pool:
        for i, res in enumerate(pool.imap_unordered(process_one, tasks, chunksize=8)):
            results.append(res)
            if i % 500 == 0:
                print(f"[{i}/{len(tasks)}] {res}")

    ok_ids = sorted([sid for sid, status in results if status in ("ok", "skip")])
    failed = [(sid, status) for sid, status in results if status.startswith("fail")]

    print(f"\nDone. {len(ok_ids)} succeeded, {len(failed)} failed.")
    if failed:
        print("First 10 failures:")
        for sid, status in failed[:10]:
            print(f"  {sid}: {status}")

    os.makedirs(os.path.dirname(args.ids_out), exist_ok=True)
    with open(args.ids_out, "w") as f:
        json.dump({"ids": ok_ids, "out_dir": args.out_dir}, f, indent=2)

    print(f"IDs written to {args.ids_out}")


if __name__ == "__main__":
    main()
