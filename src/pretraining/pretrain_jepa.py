#!/usr/bin/env python
"""
Neuro-JEPA pretraining on FOMO60K using ViT-Tiny.

Adapted from https://github.com/NYUMedML/Neuro-JEPA/blob/main/scripts/pretrain.py.
Uses the released Neuro-JEPA masking, optimisation and EMA settings where
applicable, with project-specific adaptations for ViT-Tiny, 96^3 crops,
FOMO60K preprocessing, no MoE/registration, and a 100-epoch unified budget.

Checkpointing: save every N epochs (default 10) + last.ckpt. Use last.ckpt for finetuning.
Multi-GPU training (DDP) is supported.
"""

import os
import sys
import json
import argparse
import warnings
import logging

import torch
import lightning as L
import wandb
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from batchgenerators.utilities.file_and_folder_operations import (
    maybe_mkdir_p as ensure_dir_exists,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(REPO_ROOT, "src")
for p in [SRC_ROOT, REPO_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from yucca.pipeline.configuration.configure_paths import detect_version
from src.models.jepa_model import JEPAModel
from src.data.jepa_dataset import JEPAPretrainDataset, JEPAPretrainDatasetCardiac
from src.data.jepa_mask_collator import MaskCollator

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

DEFAULT_CFGS_MASK = [
    {
        "aspect_ratio": (0.75, 1.5),
        "num_blocks": 32,
        "total_mask_ratio": 0.75,
        "spatial_scale": (0.0, 0.2),
        "depth_scale": (0.0, 1.0),
    },
    {
        "aspect_ratio": (0.75, 1.5),
        "num_blocks": 16,
        "total_mask_ratio": 0.75,
        "spatial_scale": (0.2, 0.5),
        "depth_scale": (0.0, 1.0),
    },
    {
        "aspect_ratio": (0.75, 1.5),
        "num_blocks": 4,
        "total_mask_ratio": 0.75,
        "spatial_scale": (0.5, 0.7),
        "depth_scale": (0.0, 1.0),
    },
]


class JEPALightning(L.LightningModule):
    def __init__(
        self,
        model_size="vit_tiny",
        crop_size=96,
        patch_size=16,
        in_chans=1,
        pred_depth=4,
        pred_num_heads=6,
        num_mask_scales=3,
        ema_m=0.99925,
        loss_exp=1.0,
        bg_weight=0.1,
        weight_decay=0.04,
        start_lr=1e-4,
        ref_lr=5.25e-4,
        final_lr=1e-6,
        warmup_steps=1000,
        stable_steps=1000,
        anneal_steps=1000,
        steps_per_epoch=1000,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.ema_m = ema_m
        self.loss_exp = loss_exp
        self.bg_weight = bg_weight
        self.weight_decay = weight_decay
        self.start_lr = start_lr
        self.ref_lr = ref_lr
        self.final_lr = final_lr
        self.warmup_steps = warmup_steps
        self.stable_steps = stable_steps
        self.anneal_steps = anneal_steps
        self.model = JEPAModel(
            model_size=model_size,
            img_size=(crop_size,) * 3,
            patch_size=(patch_size,) * 3,
            in_chans=in_chans,
            pred_depth=pred_depth,
            pred_num_heads=pred_num_heads,
            num_mask_scales=num_mask_scales,
            use_rope=True,
            uniform_power=True,
        )

    def _step(self, batch):
        # MaskCollator returns (collated_batch, masks_enc, masks_pred, fg_flat).
        # JEPAPretrainDataset returns a bare tensor, so collated_batch is the
        # (B, C, D, H, W) volume rather than a list.
        img, masks_enc, masks_pred, fg_map = batch
        return self.model(
            img,
            masks_enc,
            masks_pred,
            fg_map=fg_map,
            loss_exp=self.loss_exp,
            bg_weight=self.bg_weight,
        )

    def training_step(self, batch, _idx):
        loss = self._step(batch)
        self.log_dict(
            {"train/loss": loss},
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch, _idx):
        loss = self._step(batch)
        self.log_dict(
            {"val/loss": loss},
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def on_train_batch_end(self, *args, **kwargs):
        self.model.ema_update(self.ema_m)

    def configure_optimizers(self):
        """Optimizer and LR schedule.

        WD grouping copies utils/init_utils.py::init_opt: params with "bias" in
        the name, or 1-D params (norms), are excluded from weight decay.
        Upstream's wd_scheduler runs 0.04 -> 0.04 (config final_weight_decay ==
        weight_decay), i.e. constant, so no WD schedule is needed here.

        lr_lambda composes the repo's two pretrain stages into one schedule:
        WarmupCosineSchedule with final_lr == ref_lr (constant after warmup) then
        LinearDecaySchedule. Base LR is ref_lr, so the lambda scales
        start_lr/ref_lr -> 1.0 -> final_lr/ref_lr.
        """
        decay, no_decay = [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if ("bias" in n) or (p.ndim == 1):
                no_decay.append(p)
            else:
                decay.append(p)
        optimizer = AdamW(
            [
                {"params": decay, "weight_decay": self.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.ref_lr,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        floor = self.start_lr / self.ref_lr
        final = self.final_lr / self.ref_lr

        def lr_lambda(step):
            if step < self.warmup_steps:
                return floor + (1.0 - floor) * (step / max(1, self.warmup_steps))
            if step < self.warmup_steps + self.stable_steps:
                return 1.0
            progress = (step - self.warmup_steps - self.stable_steps) / max(
                1, self.anneal_steps
            )
            progress = min(1.0, progress)
            return 1.0 + progress * (final - 1.0)

        scheduler = LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def main():
    logging.getLogger().setLevel(logging.INFO)
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--pretrain_data_dir", required=True)
    p.add_argument("--splits_json", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--model_size", default="vit_tiny")
    p.add_argument("--vit_patch_size", type=int, default=16)
    p.add_argument("--crop_size", type=int, default=96)
    p.add_argument("--in_chans", type=int, default=1)
    p.add_argument(
        "--pred_depth",
        type=int,
        default=4,
        help='paper Table 7 "Decoder depth"=4 (config pred_depth=12)',
    )
    p.add_argument(
        "--pred_num_heads",
        type=int,
        default=6,
        help="config uses 12 for vit_base; 6 keeps head_dim=16 for vit_tiny",
    )
    p.add_argument(
        "--ema_m",
        type=float,
        default=0.99925,
        help="config ema: [0.99925, 0.99925], constant",
    )
    p.add_argument("--bg_weight", type=float, default=0.1, help="config loss.bg_weight")
    p.add_argument("--loss_exp", type=float, default=1.0, help="config loss L1")
    p.add_argument(
        "--epochs", type=int, default=100, help="unified cross-method budget"
    )
    p.add_argument(
        "--warmup_epochs",
        type=int,
        default=17,
        help="40/240 of the released two-stage recipe, scaled to --epochs",
    )
    p.add_argument(
        "--anneal_epochs",
        type=int,
        default=17,
        help="cooldown phase; 40/240 of the released recipe, scaled to --epochs",
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="per GPU; x4 GPUs = effective 8, matching AMAES/VoCo",
    )
    p.add_argument("--start_lr", type=float, default=1e-4, help="config start_lr")
    p.add_argument("--ref_lr", type=float, default=5.25e-4, help="config lr")
    p.add_argument(
        "--final_lr", type=float, default=1e-6, help="cooldown config final_lr"
    )
    p.add_argument("--weight_decay", type=float, default=0.04, help="config, constant")
    p.add_argument(
        "--grad_clip",
        type=float,
        default=3.0,
        help='paper Table 7 "Gradient Clip"=3.0 (config grad_clip=1.0)',
    )
    p.add_argument("--foreground_threshold", type=float, default=0.0)
    p.add_argument("--min_foreground_fraction", type=float, default=0.1)
    p.add_argument("--precision", default="bf16-mixed", help="config dtype bfloat16")
    p.add_argument("--num_devices", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--checkpoint_every_n_epochs", type=int, default=10)
    p.add_argument("--experiment", default="jepa_fomo60k")
    p.add_argument("--wandb_project", default="3d-brain-ssl")
    p.add_argument("--new_version", action="store_true")
    p.add_argument("--fast_dev_run", action="store_true")
    p.add_argument(
        "--dataset_name",
        default="FOMO60k",
        help="Used only for the save_dir path, e.g. FOMO60k or Cardiac60k",
    )
    p.add_argument(
        "--cardiac_normalization",
        action="store_true",
        help="Use cardiac-appropriate data loading (skips z-score-range "
        "renormalization, since cardiac .npy volumes are already "
        "[0,1]-scaled by HU-clip preprocessing, unlike FOMO60K's z-scored MRI).",
    )
    args = p.parse_args()

    assert args.warmup_epochs + args.anneal_epochs <= args.epochs, (
        f"warmup ({args.warmup_epochs}) + anneal ({args.anneal_epochs}) "
        f"exceeds epochs ({args.epochs})"
    )
    assert args.crop_size % args.vit_patch_size == 0, (
        "crop_size must be divisible by vit_patch_size; MaskCollator's "
        "compute_foreground_patches asserts this too."
    )

    continue_from = not args.new_version
    save_dir = os.path.join(
        args.save_dir,
        "models",
        "pretraining",
        "jepa",
        args.dataset_name,
        args.model_size,
    )
    versions_dir = os.path.join(save_dir, "versions")
    version = detect_version(versions_dir, continue_from)
    version_dir = os.path.join(versions_dir, f"version_{version}")
    ensure_dir_exists(version_dir)
    ckpt_path = os.path.join(version_dir, "last.ckpt")
    ckpt_path = ckpt_path if (continue_from and os.path.exists(ckpt_path)) else None

    with open(args.splits_json) as f:
        splits = json.load(f)
    train_ids = splits["train"]
    val_ids = splits.get("val", train_ids[: max(1, len(train_ids) // 100)])

    dataset_cls = (
        JEPAPretrainDatasetCardiac
        if args.cardiac_normalization
        else JEPAPretrainDataset
    )
    train_ds = dataset_cls(
        args.pretrain_data_dir, train_ids, crop_size=args.crop_size, aug=True
    )
    val_ds = dataset_cls(
        args.pretrain_data_dir, val_ids, crop_size=args.crop_size, aug=False
    )

    crop = (args.crop_size,) * 3
    patch = (args.vit_patch_size,) * 3
    train_collator = MaskCollator(
        cfgs_mask=DEFAULT_CFGS_MASK,
        crop_size=crop,
        patch_size=patch,
        foreground_aware=True,
        foreground_threshold=args.foreground_threshold,
        min_foreground_fraction=args.min_foreground_fraction,
    )
    val_collator = MaskCollator(
        cfgs_mask=DEFAULT_CFGS_MASK,
        crop_size=crop,
        patch_size=patch,
        foreground_aware=True,
        foreground_threshold=args.foreground_threshold,
        min_foreground_fraction=args.min_foreground_fraction,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=train_collator,
        worker_init_fn=train_collator.worker_init_fn,
        persistent_workers=True,
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=val_collator,
        worker_init_fn=val_collator.worker_init_fn,
        persistent_workers=True,
        prefetch_factor=2,
    )

    steps_per_epoch = max(1, len(train_loader) // args.num_devices)
    warmup_steps = args.warmup_epochs * steps_per_epoch
    anneal_steps = args.anneal_epochs * steps_per_epoch
    stable_epochs = args.epochs - args.warmup_epochs - args.anneal_epochs
    stable_steps = max(0, stable_epochs) * steps_per_epoch

    print(
        f"JEPA pretraining\n"
        f" GPUs: {args.num_devices}\n"
        f" Batch size per GPU: {args.batch_size}\n"
        f" Effective batch: {args.num_devices * args.batch_size}\n"
        f" Steps/epoch: {steps_per_epoch}\n"
        f" Total steps: {args.epochs * steps_per_epoch}\n"
        f" LR schedule: warmup {args.warmup_epochs}, stable {stable_epochs}, "
        f"linear decay {args.anneal_epochs} epochs\n"
        f" LR: {args.start_lr} -> {args.ref_lr} -> {args.final_lr}\n"
        f" Train cases: {len(train_ids)}\n"
        f" Val cases: {len(val_ids)}"
    )

    model = JEPALightning(
        model_size=args.model_size,
        crop_size=args.crop_size,
        patch_size=args.vit_patch_size,
        in_chans=args.in_chans,
        pred_depth=args.pred_depth,
        pred_num_heads=args.pred_num_heads,
        num_mask_scales=len(DEFAULT_CFGS_MASK),
        ema_m=args.ema_m,
        loss_exp=args.loss_exp,
        bg_weight=args.bg_weight,
        weight_decay=args.weight_decay,
        start_lr=args.start_lr,
        ref_lr=args.ref_lr,
        final_lr=args.final_lr,
        warmup_steps=warmup_steps,
        stable_steps=stable_steps,
        anneal_steps=anneal_steps,
        steps_per_epoch=steps_per_epoch,
    )

    wandb_logger = L.pytorch.loggers.WandbLogger(
        project=args.wandb_project,
        name=f"{args.experiment}_v{version}",
        save_dir=os.path.join(REPO_ROOT, "wandb"),
        log_model=False,
        tags=["pretraining", "jepa", args.dataset_name.lower(), args.model_size],
    )
    trainer = L.Trainer(
        callbacks=[
            ModelCheckpoint(
                dirpath=version_dir,
                every_n_epochs=args.checkpoint_every_n_epochs,
                save_top_k=-1,
                filename="epoch={epoch:03d}",
                enable_version_counter=False,
            ),
            ModelCheckpoint(
                dirpath=version_dir,
                every_n_epochs=1,
                save_top_k=1,
                filename="last",
                enable_version_counter=False,
            ),
            LearningRateMonitor("step"),
        ],
        logger=wandb_logger,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        strategy="ddp_find_unused_parameters_true" if args.num_devices > 1 else "auto",
        num_nodes=1,
        devices=args.num_devices,
        default_root_dir=save_dir,
        max_epochs=args.epochs,
        precision=args.precision,
        gradient_clip_val=args.grad_clip,
        gradient_clip_algorithm="norm",
        fast_dev_run=args.fast_dev_run,
        log_every_n_steps=10,
    )
    trainer.fit(
        model=model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=ckpt_path,
    )

    if trainer.global_rank == 0:
        if torch.cuda.is_available():
            wandb.summary["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
        wandb.finish()
    print(f"Done. Checkpoint: {version_dir}/last.ckpt")


if __name__ == "__main__":
    main()
