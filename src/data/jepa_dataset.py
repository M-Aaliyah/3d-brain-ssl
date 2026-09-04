"""
Dataset classes for JEPA pretraining. Two classes are provided, differing only in how _load normalises the volume:

  - JEPAPretrainDataset: FOMO60K brain MRI (z-scored by yucca preprocessing),
    clipped to +/-5 sigma and mapped to [0,1].
  - JEPAPretrainDatasetCardiac: Cardiac60k CT, already [0,1] from the cardiac
    preprocessing pipeline (HU clip + min-max scale)
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset as _TorchDataset


class JEPAPretrainDataset(_TorchDataset):
    """
    Returns one (C, crop_size, crop_size, crop_size) float32 tensor per volume.
    Normalisation matches VoCoPretrainDataset, so the same splits file and data
    directory can be used across VoCo and JEPA without modification.
    """

    def __init__(self, data_dir, case_ids, crop_size=96, aug=True):
        self.data_dir = data_dir
        self.case_ids = case_ids
        self.crop_size = crop_size
        self.aug = aug

    def __len__(self):
        return len(self.case_ids)

    def _load(self, case_id):
        vol = np.load(
            os.path.join(self.data_dir, case_id + ".npy"),
            allow_pickle=False,
        ).astype(np.float32)
        if vol.ndim == 3:
            vol = vol[np.newaxis]
        # np.clip bounds +/-inf but passes NaN through unchanged, so a NaN voxel
        vol = np.nan_to_num(vol, nan=0.0, posinf=5.0, neginf=-5.0)
        vol = np.clip(vol, -5.0, 5.0)
        vol = (vol + 5.0) / 10.0
        return vol

    def _random_crop(self, vol):
        C, D, H, W = vol.shape
        cs = self.crop_size
        d0 = np.random.randint(0, max(1, D - cs + 1))
        h0 = np.random.randint(0, max(1, H - cs + 1))
        w0 = np.random.randint(0, max(1, W - cs + 1))
        crop = vol[:, d0 : d0 + cs, h0 : h0 + cs, w0 : w0 + cs]
        pad = [(0, 0)] + [(0, max(0, cs - crop.shape[i + 1])) for i in range(3)]
        crop = np.pad(crop, pad, mode="constant")
        return crop[:, :cs, :cs, :cs].copy()

    def _augment(self, vol):
        """RandFlip prob 0.5 on all three axes (matches jepa3d_transforms), plus a
        small intensity shift. Assumes _load has already scaled the volume to [0,1],
        which holds for both the brain and cardiac classes."""
        for ax in [1, 2, 3]:
            if np.random.rand() < 0.5:
                vol = np.flip(vol, axis=ax).copy()
        if np.random.rand() < 0.1:
            vol = np.clip(vol + np.random.uniform(-0.1, 0.1), 0.0, 1.0)
        return vol

    def __getitem__(self, idx):
        vol = self._load(self.case_ids[idx])
        crop = self._random_crop(vol)
        if self.aug:
            crop = self._augment(crop)
        return torch.from_numpy(crop).float()


class JEPAPretrainDatasetCardiac(JEPAPretrainDataset):
    """Same as JEPAPretrainDataset, but skips the z-score-range renormalization
    since cardiac .npy volumes are already scaled to [0,1] by the cardiac
    preprocessing pipeline (HU clip + min-max scale), unlike FOMO60K's
    z-scored MRI convention."""

    def _load(self, case_id):
        vol = np.load(
            os.path.join(self.data_dir, case_id + ".npy"),
            allow_pickle=False,
        ).astype(np.float32)
        if vol.ndim == 3:
            vol = vol[np.newaxis]
        vol = np.nan_to_num(vol, nan=0.0, posinf=1.0, neginf=0.0)
        vol = np.clip(vol, 0.0, 1.0)
        return vol
