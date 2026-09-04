"""
From the fomo25 baseline codebase: https://github.com/fomo25/baseline-codebase/tree/main

SupervisedSegModel for AMAES (unet_b) finetuning.

Extends the existing supervised_seg.py with:
  - configurable loss_fn via build_loss()
  - overrides configure_optimizers() to support other schedulers for HP search
  - encoder-only weight transfer (decoder_init="random" by default):
    overrides load_state_dict() to discard any pretrained decoder tensor
    before the parent's key+shape filter runs. The decoder stays fully trainable.
"""

import logging
from typing import Optional, Literal

import torch
from torchmetrics import MetricCollection
from torchmetrics.classification import Dice
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, CyclicLR, SequentialLR, LinearLR

from yucca.modules.optimization.loss_functions.deep_supervision import (
    DeepSupervisionLoss,
)
from yucca.modules.metrics.training_metrics import F1

from models.supervised_base import BaseSupervisedModel
from models.seg_losses import build_loss


class SupervisedSegModel(BaseSupervisedModel):
    """
    Supervised segmentation model for AMAES (unet_b).

    Adds configurable loss_fn, lr_scheduler, and decoder_init on top of
    BaseSupervisedModel. All other behaviour (metrics, compute_metrics) is
    identical to the original.
    """

    def __init__(
        self,
        config: dict = {},
        learning_rate: float = 1e-3,
        do_compile: Optional[bool] = False,
        compile_mode: Optional[str] = "default",
        weight_decay: float = 3e-5,
        amsgrad: bool = False,
        eps: float = 1e-8,
        betas: tuple = (0.9, 0.999),
        deep_supervision: bool = False,
        loss_fn: Literal["dicece", "ce", "dice", "tversky_ce", "dice_focal"] = "dicece",
        lr_scheduler: Literal["cosine", "warmup_cosine", "cyclic"] = "cosine",
        decoder_init: Literal["random", "pretrained"] = "random",
    ):
        self._loss_fn_name = loss_fn
        self._lr_scheduler_name = lr_scheduler
        self._decoder_init = decoder_init
        super().__init__(
            config=config,
            learning_rate=learning_rate,
            do_compile=do_compile,
            compile_mode=compile_mode,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            eps=eps,
            betas=betas,
            deep_supervision=deep_supervision,
        )

    def load_state_dict(self, state_dict, *args, **kwargs):
        """
        Encoder-only transfer by default.

        Loads finetuned checkpoints normally, but for SSL checkpoints discards
        pretrained decoder weights so the decoder is randomly initialised.
        """
        if self._decoder_init == "random":
            # Check whether this is a finetuned checkpoint (has all decoder
            # keys matching the current model) or a pretrained SSL checkpoint
            # (missing some or all of the current model's decoder keys).
            my_decoder_keys = {
                k for k in self.state_dict().keys() if "decoder" in k.split(".")
            }
            incoming_keys = set(state_dict.keys())
            is_finetuned_checkpoint = my_decoder_keys.issubset(incoming_keys)

            if not is_finetuned_checkpoint:
                filtered = {
                    k: v for k, v in state_dict.items() if "decoder" not in k.split(".")
                }
                dropped = len(state_dict) - len(filtered)
                if dropped:
                    logging.warning(
                        f"[decoder_init=random] Discarding {dropped} pretrained "
                        f"decoder tensors before loading -- decoder will be "
                        f"randomly initialised and trained from scratch."
                    )
                state_dict = filtered
            else:
                logging.info(
                    "[decoder_init=random] Finetuned checkpoint detected "
                    "(all decoder keys present) -- loading decoder weights intact."
                )
        return super().load_state_dict(state_dict, *args, **kwargs)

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
        loss_fn_train = build_loss(self._loss_fn_name)
        loss_fn_val = build_loss(self._loss_fn_name)
        if self.deep_supervision:
            loss_fn_train = DeepSupervisionLoss(loss_fn_train, weights=None)
        return loss_fn_train, loss_fn_val

    def configure_optimizers(self):
        """Configure optimiser and LR scheduler."""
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
                self.optim,
                T_max=int(max_epochs * 1.15),
                eta_min=1e-9,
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
            raise ValueError(
                f"Unknown lr_scheduler '{self._lr_scheduler_name}'. "
                f"Choose from: cosine, warmup_cosine, cyclic"
            )

        self.lr_scheduler = sched
        return {"optimizer": self.optim, "lr_scheduler": sched_cfg}

    def compute_metrics(self, metrics, output, target, ignore_index: int = 0):
        metrics = metrics(output, target)
        tmp = {}
        to_drop = []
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
