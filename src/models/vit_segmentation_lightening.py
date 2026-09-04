#!/usr/bin/env python
"""
Lightning wrapper around ViTSegmentationModel (src/models/vit_segmentation.py)
for BraTS-MEN finetuning of the ViT SSL methods (VoCo-ViT, NeuroJEPA-ViT).
"""

import copy
import logging
from typing import Literal

import torch
import lightning as L
from torchmetrics import MetricCollection
from torchmetrics.classification import Dice
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CyclicLR,
    SequentialLR,
    LinearLR,
)

from yucca.modules.metrics.training_metrics import F1

from src.models.vit_segmentation import ViTSegmentationModel
from src.models.seg_losses import build_loss


def transfer_encoder_weights(inner_model: torch.nn.Module, state_dict: dict) -> int:
    """
    Load remapped pretrained ViT encoder weights ("encoder.vit.*") into the
    inner ViTSegmentationModel, filtering by name+shape. Returns the number of
    tensors whose values changed. Mirrors BaseSupervisedModel.load_state_dict
    logging so ViT finetune logs look like the AMAES ones.
    """
    old = copy.deepcopy(inner_model.state_dict())
    filtered = {
        k: v for k, v in state_dict.items() if k in old and old[k].shape == v.shape
    }
    rejected_shape = [
        k for k in state_dict if k in old and old[k].shape != state_dict[k].shape
    ]
    rejected_new = [k for k in state_dict if k not in old]
    inner_model.load_state_dict(filtered, strict=False)
    new = inner_model.state_dict()
    changed = sum(1 for k in old if old[k].data.ne(new[k].data).sum() > 0)
    logging.warning(
        f"[ViT transfer] loaded {len(filtered)} tensors; {changed} changed value."
    )
    logging.warning(
        f"[ViT transfer] rejected wrong-shape (e.g. patch_embed 1->4ch): {rejected_shape}"
    )
    logging.warning(f"[ViT transfer] rejected not-in-model: {rejected_new}")
    return changed


class ViTSegLightning(L.LightningModule):
    def __init__(
        self,
        config: dict = {},
        learning_rate: float = 1e-3,
        weight_decay: float = 3e-5,
        loss_fn: Literal["dicece", "ce", "dice", "tversky_ce", "dice_focal"] = "dicece",
        lr_scheduler: Literal["cosine", "warmup_cosine", "cyclic"] = "cosine",
        model_size: str = "vit_tiny",
        vit_patch_size: int = 16,
        amsgrad: bool = False,
        eps: float = 1e-8,
        betas: tuple = (0.9, 0.999),
    ):
        super().__init__()
        self.num_classes = config["num_classes"]
        self.num_modalities = config["num_modalities"]
        self.patch_size = config["patch_size"]  # tuple, e.g. (96,96,96)
        self.version_dir = config["version_dir"]
        self.task_type = config["task_type"]
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self._loss_fn_name = loss_fn
        self._lr_scheduler_name = lr_scheduler
        self.amsgrad = amsgrad
        self.eps = eps
        self.betas = betas

        crop_size = self.patch_size[0]
        self.model = ViTSegmentationModel(
            model_size=model_size,
            crop_size=crop_size,
            patch_size=vit_patch_size,
            in_chans=self.num_modalities,
            num_classes=self.num_classes,
        )
        self.train_metrics = self._configure_metrics("train")
        self.val_metrics = self._configure_metrics("val")
        self.save_hyperparameters()

    def _configure_metrics(self, prefix: str):
        return MetricCollection(
            {
                f"{prefix}/dice": Dice(
                    num_classes=self.num_classes,
                    ignore_index=0 if self.num_classes > 1 else None,
                ),
                f"{prefix}/F1": F1(
                    num_classes=self.num_classes,
                    ignore_index=0 if self.num_classes > 1 else None,
                    average=None,
                ),
            }
        )

    def _configure_losses(self):
        return build_loss(self._loss_fn_name), build_loss(self._loss_fn_name)

    def forward(self, x):
        return self.model(x)

    def _process_batch(self, batch):
        return batch["image"], batch["label"], batch["file_path"]

    def training_step(self, batch, _idx):
        c = batch["image"].shape[1]
        assert (
            c == self.num_modalities
        ), f"Expected {self.num_modalities} channels, got {c}"
        inputs, target, _ = self._process_batch(batch)
        output = self(inputs)
        loss = self.loss_fn_train(output, target)
        metrics = self.compute_metrics(self.train_metrics, output, target)
        self.log_dict(
            {"train/loss": loss} | metrics,
            prog_bar=True,
            logger=True,
            sync_dist=True,
            on_step=True,
            on_epoch=True,
        )
        return loss

    def validation_step(self, batch, _idx):
        c = batch["image"].shape[1]
        assert c == self.num_modalities
        inputs, target, _ = self._process_batch(batch)
        output = self(inputs)
        loss = self.loss_fn_val(output, target)
        metrics = self.compute_metrics(self.val_metrics, output, target)
        self.log_dict(
            {"val/loss": loss} | metrics,
            prog_bar=True,
            logger=True,
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )

    def compute_metrics(self, metrics, output, target, ignore_index: int = 0):
        metrics = metrics(output, target)
        tmp, to_drop = {}, []
        for key in metrics.keys():
            if metrics[key].numel() > 1:
                to_drop.append(key)
                for i, val in enumerate(metrics[key]):
                    if i != ignore_index:
                        tmp[key + "_" + str(i)] = val
        for k in to_drop:
            metrics.pop(k)
        metrics.update(tmp)
        return metrics

    def configure_optimizers(self):
        self.loss_fn_train, self.loss_fn_val = self._configure_losses()
        self.optim = AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            amsgrad=self.amsgrad,
            eps=self.eps,
            betas=self.betas,
        )
        max_epochs = self.trainer.max_epochs
        steps_per_ep = self.trainer.limit_train_batches or 100

        if self._lr_scheduler_name == "cosine":
            sched = CosineAnnealingLR(
                self.optim, T_max=int(max_epochs * 1.15), eta_min=1e-9
            )
            sched_cfg = {"scheduler": sched, "interval": "epoch", "frequency": 1}
        elif self._lr_scheduler_name == "warmup_cosine":
            warmup_epochs = max(1, int(max_epochs * 0.1))
            warmup = LinearLR(
                self.optim, start_factor=1e-3, end_factor=1.0, total_iters=warmup_epochs
            )
            cosine = CosineAnnealingLR(
                self.optim, T_max=max(1, max_epochs - warmup_epochs), eta_min=1e-9
            )
            sched = SequentialLR(
                self.optim, schedulers=[warmup, cosine], milestones=[warmup_epochs]
            )
            sched_cfg = {"scheduler": sched, "interval": "epoch", "frequency": 1}
        elif self._lr_scheduler_name == "cyclic":
            step_size_up = max(1, int(steps_per_ep * max_epochs * 0.1))
            sched = CyclicLR(
                self.optim,
                base_lr=self.learning_rate / 100,
                max_lr=self.learning_rate,
                step_size_up=step_size_up,
                mode="triangular2",
                cycle_momentum=False,
            )
            sched_cfg = {"scheduler": sched, "interval": "step", "frequency": 1}
        else:
            raise ValueError(f"Unknown lr_scheduler '{self._lr_scheduler_name}'")

        self.lr_scheduler = sched
        return {"optimizer": self.optim, "lr_scheduler": sched_cfg}
