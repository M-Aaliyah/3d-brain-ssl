"""
Adapted from https://github.com/jbanusco/fomo25/blob/master/src/data/datamodule.py

Changes made: Added subject_oversample argument to PretrainDataModule and 
pretrain_fomo60k_fomo2jomo.py to allow for repeated sampling of subjects per epoch. This is useful 
for ensuring that the number of steps per epoch matches volume-sampled methods, while still allowing 
for different scan pairs to be drawn due to re-randomisation of session and scan selection in the 
dataset's __getitem__ method.
"""
import lightning as pl
from torchvision.transforms import Compose
import logging
import torch
from typing import Literal, Optional, Tuple
from torch.utils.data import DataLoader, Sampler
from yucca.pipeline.configuration.split_data import SplitConfig
from yucca.functional.array_operations.matrix_ops import get_max_rotated_size
from yucca.modules.data.augmentation.transforms.Spatial import Spatial

from data.fomo2jomo_dataset import PretrainDataset


class PretrainDataModule(pl.LightningDataModule):
    def __init__(
        self,
        patch_size: Tuple[int, int, int],
        batch_size: int,
        num_workers: int,
        splits_config: SplitConfig,
        split_idx: int,
        train_data_dir: str,
        per_subject = False,
        data_dict = None,
        subject_oversample: int = 1,
        train_sampler: Optional[Sampler] = None,
        val_sampler: Optional[Sampler] = None,
        composed_train_transforms: Optional[Compose] = None,
        composed_val_transforms: Optional[Compose] = None,
    ):
        super().__init__()

        # extract parameters
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.per_subject = per_subject
        self.data_dict = data_dict  # Dataset of the dicionary with the dataset paths

        self.split_idx = split_idx
        self.splits_config = splits_config
        self.train_data_dir = train_data_dir
        self.subject_oversample = subject_oversample

        self.composed_train_transforms = composed_train_transforms
        self.composed_val_transforms = composed_val_transforms
        self.pre_aug_patch_size = (
            get_max_rotated_size(patch_size)
            if augmentations_include_spatial(composed_train_transforms)
            else None
        )
        assert self.pre_aug_patch_size is None or isinstance(
            self.pre_aug_patch_size, tuple
        )

        self.num_workers = (
            max(0, int(torch.get_num_threads() - 1))
            if num_workers is None
            else num_workers
        )
        self.train_sampler = train_sampler
        self.val_sampler = val_sampler

        logging.info(f"Using {self.num_workers} workers")

    def setup(self, stage: Literal["fit", "test", "predict"]):
        assert stage == "fit"

        # Assign train/val datasets for use in dataloaders
        assert self.train_data_dir is not None
        assert self.split_idx is not None
        assert self.splits_config is not None

        self.train_samples = self.splits_config.train(self.split_idx)
        if self.subject_oversample > 1:
            # Repeat the subject index list so that one epoch performs
            # subject_oversample draws per subject. Session and scan
            # selection are re-randomised inside PretrainDataset.__getitem__,
            # so repeated visits yield different scan pairs rather than
            # duplicated items. Validation is left unrepeated.
            n_before = len(self.train_samples)
            self.train_samples = self.train_samples * self.subject_oversample
            logging.info(
                f"subject_oversample={self.subject_oversample}: "
                f"{n_before} subjects -> {len(self.train_samples)} draws/epoch"
            )
        self.val_samples = self.splits_config.val(self.split_idx)

        self.train_dataset = PretrainDataset(
            self.train_samples,
            data_dir=self.train_data_dir,
            composed_transforms=self.composed_train_transforms,
            pre_aug_patch_size=self.pre_aug_patch_size,  # type: ignore
            patch_size=self.patch_size,
            per_subject = self.per_subject,
            dataset_dict = self.data_dict,
        )

        self.val_dataset = PretrainDataset(
            self.val_samples,
            data_dir=self.train_data_dir,
            composed_transforms=self.composed_val_transforms,
            patch_size=self.patch_size,
            per_subject = self.per_subject,
            dataset_dict = self.data_dict,
        )

    def train_dataloader(self):
        logging.info(f"Starting training with data from: {self.train_data_dir}")
        sampler = (
            self.train_sampler(self.train_dataset)
            if self.train_sampler is not None
            else None
        )

        return DataLoader(
            self.train_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            pin_memory=True,
            persistent_workers=True,
            sampler=sampler,
            prefetch_factor=2,
            shuffle=sampler is None,
        )

    def val_dataloader(self):
        sampler = (
            self.val_sampler(self.val_dataset) if self.val_sampler is not None else None
        )

        return DataLoader(
            self.val_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            persistent_workers=True,
            pin_memory=True,
            prefetch_factor=2,
            sampler=sampler,
        )


def augmentations_include_spatial(augmentations):
    if augmentations is None:
        return False

    for augmentation in augmentations.transforms:
        if isinstance(augmentation, Spatial):
            return True

    return False