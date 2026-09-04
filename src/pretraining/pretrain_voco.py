"""
Adapted from https://github.com/Luffy03/VoCo/blob/main/voco_train.py

- VoCo training objective / EMA / crop scheme originate from Luffy03/VoCo. 
- PyTorch training loop + MONAI PersistentDataset replaced with a Lightning module (VoCoLightning)
written for this project.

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
from torch.optim import AdamW, SGD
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
from src.models.voco_head_unetb import VoCoHead as VoCoHeadUNetB
from src.models.voco_head_vit import VoCoHeadViT
from src.data.voco_dataset import VoCoPretrainDataset, VoCoPretrainDatasetCardiac


class VoCoLightning(L.LightningModule):
    """Lightning wrapper around VoCoHead (UNetB) or VoCoHeadViT."""

    def __init__(
        self,
        backbone="unetb",
        model_name="unet_b",
        vit_patch_size=16,
        input_channels=1,
        crop_size=64,
        proj_hidden_dim=2048,
        proj_out_dim=2048,
        learning_rate=1e-4,
        weight_decay=0.1,
        optimizer_name="adamw",
        total_steps=100000,
        warmup_steps=5000,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.optimizer_name = optimizer_name
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps

        if backbone in ("vit_tiny", "vit_small"):
            self.model = VoCoHeadViT(
                model_size=backbone,
                crop_size=crop_size,
                patch_size=vit_patch_size,
                in_chans=input_channels,
                proj_hidden_dim=proj_hidden_dim,
                proj_out_dim=proj_out_dim,
            )
        else:
            self.model = VoCoHeadUNetB(
                model_name,
                input_channels,
                crop_size,
                proj_hidden_dim,
                proj_out_dim,
            )

    def _step(self, batch):
        base_crops, labels, query_crops = batch
        B, n_base, C, cs = base_crops.shape[:4]
        sw = query_crops.shape[1]
        img = query_crops.view(B * sw, C, cs, cs, cs)
        crops = base_crops.view(B * n_base, C, cs, cs, cs)
        pos, neg, b_loss = self.model(img, crops, labels)
        return pos + neg + b_loss, pos, neg, b_loss

    def training_step(self, batch, batch_idx):
        loss, pos, neg, b = self._step(batch)
        self.log_dict(
            {"train/loss": loss, "train/pos": pos, "train/neg": neg, "train/b_loss": b},
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        loss, pos, neg, b = self._step(batch)
        self.log_dict(
            {"val/loss": loss, "val/pos": pos, "val/neg": neg, "val/b_loss": b},
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def configure_optimizers(self):
        params = list(self.model.student.parameters())

        if self.optimizer_name == "sgd":
            optimizer = SGD(
                params,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                momentum=0.9,
                nesterov=True,
            )
        else:
            optimizer = AdamW(
                params,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                amsgrad=True,
            )

        import math

        def lr_lambda(step):
            if step < self.warmup_steps:
                return float(step) / float(max(1, self.warmup_steps))
            progress = float(step - self.warmup_steps) / float(
                max(1, self.total_steps - self.warmup_steps)
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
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
    p.add_argument("--model_name", default="unet_b")
    p.add_argument("--input_channels", type=int, default=1)
    p.add_argument("--roi", type=int, default=96)
    p.add_argument("--roi_small", type=int, default=64)
    p.add_argument("--grid", type=int, default=4)
    p.add_argument("--sw_batch_size", type=int, default=2)
    p.add_argument("--max_roi", type=int, default=256)
    p.add_argument("--proj_hidden_dim", type=int, default=2048)
    p.add_argument("--proj_out_dim", type=int, default=2048)
    p.add_argument(
        "--vit_patch_size",
        type=int,
        default=16,
        help="ViT token patch size (only used when backbone is vit_tiny/vit_small)",
    )
    p.add_argument("--precision", default="16-mixed")
    p.add_argument("--num_devices", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--checkpoint_every_n_epochs", type=int, default=10)
    p.add_argument("--experiment", default="voco_fomo60k")
    p.add_argument("--wandb_project", default="3d-brain-ssl")
    p.add_argument("--new_version", action="store_true")
    p.add_argument("--fast_dev_run", action="store_true")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument(
        "--max_steps",
        type=int,
        default=-1,
        help="Cap total steps. -1 = epochs only (use -1 for the "
        "unified 100-epoch budget).",
    )
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd"])
    p.add_argument(
        "--backbone", default="unetb", choices=["unetb", "vit_tiny", "vit_small"]
    )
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

    continue_from = not args.new_version
    save_dir = os.path.join(
        args.save_dir,
        "models",
        "pretraining",
        "voco",
        args.dataset_name,
        args.model_name,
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

    ds_kwargs = dict(
        roi=args.roi,
        roi_small=args.roi_small,
        grid=args.grid,
        sw_batch_size=args.sw_batch_size,
        max_roi=args.max_roi,
    )

    dataset_cls = (
        VoCoPretrainDatasetCardiac
        if args.cardiac_normalization
        else VoCoPretrainDataset
    )

    train_ds = dataset_cls(args.pretrain_data_dir, train_ids, aug=True, **ds_kwargs)
    val_ds = dataset_cls(args.pretrain_data_dir, val_ids, aug=False, **ds_kwargs)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    steps_per_epoch = max(1, len(train_loader) // args.num_devices)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    schedule_total = args.max_steps if args.max_steps > 0 else total_steps

    model = VoCoLightning(
        backbone=args.backbone,
        model_name=args.model_name,
        vit_patch_size=args.vit_patch_size,
        input_channels=args.input_channels,
        crop_size=args.roi_small,
        proj_hidden_dim=args.proj_hidden_dim,
        proj_out_dim=args.proj_out_dim,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        optimizer_name=args.optimizer,
        total_steps=schedule_total,
        warmup_steps=warmup_steps,
    )

    wandb_logger = L.pytorch.loggers.WandbLogger(
        project=args.wandb_project,
        name=f"{args.experiment}_v{version}",
        save_dir=os.path.join(REPO_ROOT, "wandb"),
        log_model=False,
        tags=["pretraining", "voco", args.dataset_name.lower(), args.backbone],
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
        strategy="ddp" if args.num_devices > 1 else "auto",
        num_nodes=1,
        devices=args.num_devices,
        default_root_dir=save_dir,
        max_epochs=args.epochs,
        max_steps=args.max_steps,
        precision=args.precision,
        gradient_clip_val=1.0,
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

    # Guard wandb calls behind rank 0 (DDP-safe).
    if trainer.global_rank == 0:
        if torch.cuda.is_available():
            wandb.summary["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
        wandb.finish()
    print(f"Done. Checkpoint: {version_dir}/last.ckpt")


if __name__ == "__main__":
    main()
