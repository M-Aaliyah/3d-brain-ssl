"""
VoCo pretraining dataset (numpy port of utils/data_utils.py VoCoAugmentation).
Returns (base_crops, labels, query_crops) per volume.

Two dataset classes are provided, differing only in how _load normalises the
input volume:
  - VoCoPretrainDataset: FOMO60K brain MRI, which is z-scored by the yucca
    preprocessing pipeline. Values are clipped to +/-5 sigma and mapped to [0,1].
  - VoCoPretrainDatasetCardiac: Cardiac60k CT, already mapped to [0,1] by the
    cardiac preprocessing pipeline (HU clip + min-max scale), so only a safety
    clip is applied. Selected via --cardiac_normalization in
    pretrain_fomo60k_voco.py.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset as _TorchDataset

class VoCoPretrainDataset(_TorchDataset):
    """
    base_crops : (grid*grid, C, roi_small, roi_small, roi_small)
    labels : (sw_batch_size, grid*grid)
    query_crops : (sw_batch_size, C, roi_small, roi_small, roi_small)
    """

    def __init__(self, data_dir, case_ids, roi=96, roi_small=64,
                 grid=4, sw_batch_size=4, aug=True, max_roi=None):
        self.data_dir = data_dir
        self.case_ids = case_ids
        self.roi = roi
        self.roi_small = roi_small
        self.grid = grid
        self.sw_batch_size = sw_batch_size
        self.aug = aug
        self.canvas = grid * roi
        self.max_roi = self.canvas
        if max_roi is not None and max_roi != self.canvas:
            print(f"[VoCo] ignoring passed max_roi={max_roi}; using grid*roi={self.canvas} (tiling rule).")

    def __len__(self):
        return len(self.case_ids)

    def _load(self, case_id):
        vol = np.load(
            os.path.join(self.data_dir, case_id + ".npy"), allow_pickle=False
        ).astype(np.float32)
        if vol.ndim == 3:
            vol = vol[np.newaxis]
        vol = np.nan_to_num(vol, nan=0.0, posinf=5.0, neginf=-5.0)
        vol = np.clip(vol, -5.0, 5.0)
        vol = (vol + 5.0) / 10.0
        vol = _resize_vol(vol, (self.roi_small, self.canvas, self.canvas))
        return vol
    


    def __getitem__(self, idx):
        vol = self._load(self.case_ids[idx])

        base_list = get_crop_transform(
            vol, grid=self.grid, roi=self.roi,
            roi_small=self.roi_small, aug=self.aug,
        )
        query_list, labels = get_vanilla_transform(
            vol, sw_batch_size=self.sw_batch_size,
            roi=self.roi, roi_small=self.roi_small,
            max_roi=self.max_roi, num_crops=self.grid, aug=self.aug,
        )

        return (
            torch.from_numpy(np.stack(base_list, axis=0)).float(),
            torch.from_numpy(labels).float(),
            torch.from_numpy(np.stack(query_list, axis=0)).float(),
        )

class VoCoPretrainDatasetCardiac(VoCoPretrainDataset):
    """Same as VoCoPretrainDataset, but skips the z-score-range renormalization
    since cardiac .npy volumes are already scaled to [0,1] by the cardiac
    preprocessing pipeline (HU clip + min-max scale), unlike FOMO60K's
    z-scored MRI convention."""
    def _load(self, case_id):
        vol = np.load(
            os.path.join(self.data_dir, case_id + ".npy"), allow_pickle=False
        ).astype(np.float32)
        if vol.ndim == 3:
            vol = vol[np.newaxis]
        vol = np.nan_to_num(vol, nan=0.0, posinf=1.0, neginf=0.0)
        vol = np.clip(vol, 0.0, 1.0)
        vol = _resize_vol(vol, (self.roi_small, self.canvas, self.canvas))
        return vol

# Source: utils/data_utils.py get_crop_transform / get_vanilla_transform /
# get_position_label ported to numpy (original used MONAI SpatialCropd + Resized + aug).
def get_crop_transform(vol, grid=4, roi=96, roi_small=64, aug=False):
    """grid*grid non-overlapping base crops on a regular XY grid; Z = centre slab."""
    C, D, H, W = vol.shape
    center_z = D // 2
    half = roi // 2
    crops = []
    for i in range(grid):
        for j in range(grid):
            cx = int((i + 0.5) * roi)
            cy = int((j + 0.5) * roi)
            cx = min(max(cx, half), H - half)
            cy = min(max(cy, half), W - half)
            crop = _spatial_crop(vol, cx, cy, center_z, roi, D, roi_z=roi_small)
            if roi_small != roi:
                crop = _resize(crop, roi_small)
            if aug:
                crop = _augment(crop)
            crops.append(crop)
    return crops

def get_vanilla_transform(vol, sw_batch_size=4, roi=96, roi_small=64,
                          max_roi=384, num_crops=4, aug=False):
    """sw_batch_size random query crops + their 2D position labels."""
    C, D, H, W = vol.shape
    center_z = D // 2
    half = roi // 2
    query_crops, all_labels = [], []
    for _ in range(sw_batch_size):
        cx = np.random.randint(half, max(half + 1, max_roi - half))
        cy = np.random.randint(half, max(half + 1, max_roi - half))
        cx = min(max(cx, half), H - half)
        cy = min(max(cy, half), W - half)
        crop = _spatial_crop(vol, cx, cy, center_z, roi, D, roi_z=roi_small)
        if roi_small != roi:
            crop = _resize(crop, roi_small)
        if aug:
            crop = _augment(crop)
        query_crops.append(crop)
        _, _, label = get_position_label(
            cx, cy, roi=roi, base_roi=roi, max_roi=max_roi, num_crops=num_crops
        )
        all_labels.append(label)
    labels = np.concatenate(all_labels, axis=0)
    return query_crops, labels

def get_position_label(center_x, center_y, roi=96, base_roi=96, max_roi=384, num_crops=4):
    half = roi // 2
    x_min, x_max = center_x - half, center_x + half
    y_min, y_max = center_y - half, center_y + half
    total_area = roi * roi
    labels = []
    for i in range(num_crops):
        for j in range(num_crops):
            crop_x_min, crop_x_max = i * base_roi, (i + 1) * base_roi
            crop_y_min, crop_y_max = j * base_roi, (j + 1) * base_roi
            dx = min(crop_x_max, x_max) - max(crop_x_min, x_min)
            dy = min(crop_y_max, y_max) - max(crop_y_min, y_min)
            area = 0 if (dx <= 0 or dy <= 0) else (dx * dy) / total_area
            labels.append(area)
    labels = np.asarray(labels).reshape(1, num_crops * num_crops)
    return center_x, center_y, labels

# numpy helpers (replace MONAI SpatialCropd / Resized / RandFlipd)
def _resize_vol(vol, target_dhw):
    """Resize a whole (C,D,H,W) volume to target (D,H,W)."""
    t = torch.from_numpy(vol).unsqueeze(0).float()
    t = F.interpolate(t, size=target_dhw, mode="trilinear", align_corners=False)
    return t.squeeze(0).numpy()

def _spatial_crop(vol, cx, cy, cz, roi, D, roi_z=None):
    roi_z = roi_z if roi_z is not None else roi
    half   = roi   // 2
    half_z = roi_z // 2
    x0, x1 = cx - half, cx + half
    y0, y1 = cy - half, cy + half
    z0 = max(0, cz - half_z)
    z1 = min(D, cz + half_z)
    crop = vol[:, z0:z1, x0:x1, y0:y1]
    pad = [(0, 0),
           (0, max(0, roi_z - crop.shape[1])),
           (0, max(0, roi   - crop.shape[2])),
           (0, max(0, roi   - crop.shape[3]))]
    crop = np.pad(crop, pad, mode="constant")
    return crop[:, :roi_z, :roi, :roi].astype(np.float32)

def _resize(crop, size):
    t = torch.from_numpy(crop).unsqueeze(0).float()  # (1, C, D, H, W)
    t = F.interpolate(t, size=(size, size, size), mode="trilinear", align_corners=False)
    return t.squeeze(0).numpy()

def _augment(crop):
    """VoCo crop aug (matches repo data_utils.py):
      RandFlipd prob=0.2 on each of the 3 spatial axes (D,H,W),
      RandRotate90d prob=0.2 in the in-plane (H,W) plane [repo default spatial_axes=(0,1)],
      RandShiftIntensityd offsets=0.1 prob=0.1.
      Assumes the input is already scaled to [0,1] by _load (true for both the
      brain and cardiac dataset classes); the intensity shift is clipped to that
      range."""
    for ax in [1, 2, 3]:
        if np.random.rand() < 0.2:
            crop = np.flip(crop, axis=ax).copy()
    if np.random.rand() < 0.2:
        k = np.random.randint(1, 4)
        crop = np.rot90(crop, k=k, axes=(2, 3)).copy()
    if np.random.rand() < 0.1:
        crop = np.clip(crop + np.random.uniform(-0.1, 0.1), 0.0, 1.0)
    return crop

if __name__ == "__main__":
    _, _, labels = get_position_label(192, 192, roi=96, base_roi=96, max_roi=384, num_crops=4)
    print(labels)