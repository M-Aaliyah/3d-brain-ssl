#!/usr/bin/env python
"""
FOMO2JOMO pretraining on FOMO60K (FOMO25 Methods Track winner).

Architecture: MultiModalUNetVAE (mmunetvae)
Pretext task: MAE + VAE (KL) + cross-patch reconstruction + cosine contrastive

Val split: 10% per-subject (splits subjects, not scans).
Subject-level dict built once from flat .npy filenames, saved as
subject_level_dict.pkl in the parent dir of FOMO60K.

Checkpointing: save every N epochs (default 25) + last.ckpt. Use last.ckpt for finetuning.
Multi-GPU training (DDP) is supported.
"""

import os
import sys
import warnings
import argparse

import torch
import lightning as L
import wandb
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from batchgenerators.utilities.file_and_folder_operations import (
    maybe_mkdir_p as ensure_dir_exists,
    isfile,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(REPO_ROOT, "src")
for p in [SRC_ROOT, REPO_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from models.self_supervised_crosspatch import SelfSupervisedModelCrossPatch
from augmentations.augmentation_composer import (
    get_pretrain_augmentations,
    get_val_augmentations,
)
from data.fomo2jomo_datamodule import PretrainDataModule
from data.fomo2jomo_pretrain_split import get_pretrain_split_config
from utils.fomo2jomo_utils import (
    SimplePathConfig,
    setup_seed,
    parse_dataset_preprocessed,
    save_data_pickle,
    load_data_pickle,
)
from yucca.pipeline.configuration.configure_paths import detect_version


class WandbFomo2JomoCallback(L.Callback):
    """Logs all FOMO2JOMO loss components and GPU memory each epoch."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

    def on_train_start(self, trainer, pl_module):
        if trainer.global_rank != 0:
            return
        wandb.config.update(self.config, allow_val_change=True)

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.global_rank != 0:
            return
        logs = {
            "trainer/epoch": trainer.current_epoch,
            "trainer/global_step": trainer.global_step,
        }
        if torch.cuda.is_available():
            logs["gpu/memory_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
            logs["gpu/memory_reserved_gb"] = torch.cuda.memory_reserved() / 1e9
        wandb.log(logs)

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.global_rank != 0:
            return
        metrics = trainer.callback_metrics
        logs = {}
        for key in [
            "val/loss",
            "val/rec_a",
            "val/rec_b",
            "val/cross_ab",
            "val/cross_ba",
            "val/kl_s_a",
            "val/kl_m_a",
            "val/contrast",
            "val/contrast_mod",
        ]:
            if key in metrics:
                logs[key] = metrics[key].item()
        if logs:
            wandb.log(logs)


def main():
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision("high")

    parser = argparse.ArgumentParser(description="FOMO2JOMO SSL pretraining on FOMO60K")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--pretrain_data_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="mmunetvae")
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--mask_patch_size", type=int, default=4)
    parser.add_argument("--mask_ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--precision", type=str, default="bf16-mixed")
    parser.add_argument(
        "--augmentation_preset",
        type=str,
        choices=["all", "basic", "none"],
        default="none",
    )
    parser.add_argument("--loss_masked_tokens_only", action="store_true", default=False)
    parser.add_argument("--accumulate_grad_batches", type=int, default=1)
    parser.add_argument("--num_devices", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile_mode", type=str, default=None)
    parser.add_argument("--experiment", type=str, default="pretrain_fomo60k_fomo2jomo")
    parser.add_argument("--wandb_project", type=str, default="3d-brain-ssl")
    parser.add_argument("--new_version", action="store_true")
    parser.add_argument("--checkpoint_every_n_epochs", type=int, default=25)
    parser.add_argument("--fast_dev_run", action="store_true")
    parser.add_argument("--limit_val_batches", type=int, default=None)
    parser.add_argument("--limit_train_batches", type=int, default=None)
    parser.add_argument("--overfit_batches", type=int, default=0)
    parser.add_argument("--check_val_every_n_epoch", type=int, default=None)
    parser.add_argument(
        "--subject_oversample",
        type=int,
        default=1,
        help="Repeat the subject list N times per epoch so steps/epoch "
        "matches the volume-sampled methods. Session and scan "
        "choice are re-randomised per draw, so repeats give "
        "different scan pairs.",
    )

    args = parser.parse_args()
    assert args.patch_size % 8 == 0
    assert args.mask_patch_size < args.patch_size

    train_data_dir = args.pretrain_data_dir
    save_dir = os.path.join(
        args.save_dir,
        "models",
        "pretraining",
        "fomo2jomo",
        os.path.basename(train_data_dir),
        args.model_name,
    )
    versions_dir = os.path.join(save_dir, "versions")
    continue_from_most_recent = not args.new_version
    version = detect_version(versions_dir, continue_from_most_recent)
    version_dir = os.path.join(versions_dir, f"version_{version}")
    ensure_dir_exists(version_dir)
    seed = setup_seed(continue_from_most_recent)

    # Build or load subject-level dict from flat .npy filenames.
    # Saved in parent dir of FOMO60K so it persists across runs.
    parent_dir = os.path.dirname(train_data_dir)
    path_dict = os.path.join(parent_dir, "subject_level_dict.pkl")
    if isfile(path_dict):
        print(f"Loading subject-level dict from {path_dict}")
        data_dict = load_data_pickle(path_dict)
    else:
        print(f"Building subject-level dict from {train_data_dir} ...")
        data_dict = parse_dataset_preprocessed(train_data_dir)
        save_data_pickle(data_dict, path_dict)
        print(f"Saved to {path_dict}")

    # Per-subject 10% val split — same as FOMO2JOMO reference
    path_config = SimplePathConfig(train_data_dir=train_data_dir)
    path_config.__class__ = type(
        "PatchedPathConfig",
        (SimplePathConfig,),
        {
            "task_dir": property(
                lambda self: os.path.join(REPO_ROOT, "artifacts", "splits")
            )
        },
    )
    splits_config, _ = get_pretrain_split_config(
        method="simple_train_val_split",
        idx=0,
        split_ratio=0.1,
        path_config=path_config,
        per_subject=True,
        path_dict_structure=path_dict,
    )

    effective_batch_size = (
        args.accumulate_grad_batches * args.num_devices * args.batch_size
    )
    config = {
        "experiment": args.experiment,
        "model_name": args.model_name,
        "model_dimensions": "3D",
        "task_type": "self-supervised",
        "version": version,
        "save_dir": save_dir,
        "train_data_dir": train_data_dir,
        "version_dir": version_dir,
        "seed": seed,
        "patch_size": (args.patch_size,) * 3,
        "mask_patch_size": args.mask_patch_size,
        "mask_ratio": args.mask_ratio,
        "input_channels": 1,
        "num_classes": 1,
        "should_compile": args.compile,
        "compile_mode": args.compile_mode,
        "rec_loss_masked_only": args.loss_masked_tokens_only,
        "batch_size": args.batch_size,
        "effective_batch_size": effective_batch_size,
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "learning_rate": args.learning_rate,
        "optimizer": args.optimizer,
        "precision": args.precision,
        "augmentation_preset": args.augmentation_preset,
        "num_devices": args.num_devices,
        "num_workers": args.num_workers,
        "train_dataset_size": len(splits_config.train(0)) * args.subject_oversample,
        "num_train_subjects": len(splits_config.train(0)),
        "subject_oversample": args.subject_oversample,
        "val_dataset_size": len(splits_config.val(0)),
        "val_split": "10% per-subject",
        "fast_dev_run": args.fast_dev_run,
        "limit_val_batches": args.limit_val_batches,
        "limit_train_batches": args.limit_train_batches,
        "overfit_batches": args.overfit_batches,
        "check_val_every_n_epoch": args.check_val_every_n_epoch,
        "accumulate_grad_batches": args.accumulate_grad_batches,
        "gradient_clip_val": 1.0,
        "lambda_rec": 3.0,
        "lambda_cross": 1.0,
        "lambda_kl": 0.001,
        "lambda_contrast": 0.5,
        "kl_anneal_epochs": 10,
    }

    steps_per_epoch = (
        int(config["train_dataset_size"] / config["effective_batch_size"])
        if config["overfit_batches"] == 0
        else config["overfit_batches"]
    )
    config["steps_per_epoch"] = steps_per_epoch
    config["max_iterations"] = config["epochs"] * steps_per_epoch

    print(
        f"FOMO2JOMO pretraining\n"
        f"  Model             : {args.model_name}\n"
        f"  GPUs              : {args.num_devices}\n"
        f"  Batch size per GPU: {args.batch_size}\n"
        f"  Effective batch   : {effective_batch_size}\n"
        f"  Steps/epoch       : {steps_per_epoch}\n"
        f"  Train subjects    : {config['train_dataset_size']}\n"
        f"  Val subjects      : {config['val_dataset_size']}\n"
        f"  Val split         : 10% per-subject\n"
        f"  Mask ratio        : {args.mask_ratio} (vs AMAES 0.6)\n"
        f"  Augmentations     : {args.augmentation_preset}"
        f"  Subjects          : {config['num_train_subjects']}\n"
        f"  Oversample        : {args.subject_oversample}x\n"
        f"  Draws/epoch       : {config['train_dataset_size']}\n"
        f"  Steps/epoch       : {steps_per_epoch}\n"
        f"  Total steps       : {config['max_iterations']}\n"
    )

    data = PretrainDataModule(
        patch_size=config["patch_size"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        splits_config=splits_config,
        split_idx=0,
        train_data_dir=train_data_dir,
        per_subject=True,
        data_dict=data_dict,
        subject_oversample=args.subject_oversample,
        composed_train_transforms=get_pretrain_augmentations(
            config["patch_size"], args.augmentation_preset
        ),
        composed_val_transforms=get_val_augmentations(),
    )

    model = SelfSupervisedModelCrossPatch(
        model_name=config["model_name"],
        config=config,
        epochs=config["epochs"],
        warmup_epochs=config["warmup_epochs"],
        learning_rate=config["learning_rate"],
        optimizer=config["optimizer"],
        steps_per_epoch=config["steps_per_epoch"],
        num_classes=config["num_classes"],
        input_channels=config["input_channels"],
        patch_size=config["patch_size"],
        mask_patch_size=config["mask_patch_size"],
        mask_ratio=config["mask_ratio"],
        should_compile=config["should_compile"],
        compile_mode=config["compile_mode"],
        rec_loss_masked_only=config["rec_loss_masked_only"],
    )

    run_name = f"{args.experiment}_v{version}"
    wandb_logger = L.pytorch.loggers.WandbLogger(
        project=args.wandb_project,
        name=run_name,
        save_dir=os.path.join(REPO_ROOT, "wandb"),
        log_model=False,
        tags=["pretraining", "fomo2jomo", "ssl", "fomo60k", f"{args.num_devices}gpu"],
        notes=(
            f"FOMO2JOMO SSL pretraining on FOMO60K — FOMO25 winner. "
            f"model={args.model_name}, patch={args.patch_size}^3, "
            f"mask_ratio={args.mask_ratio}, epochs={args.epochs}, "
            f"gpus={args.num_devices}, eff_bs={effective_batch_size}"
        ),
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=version_dir,
        filename="{epoch:02d}",
        every_n_epochs=args.checkpoint_every_n_epochs,
        save_last=True,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")
    wandb_extra = WandbFomo2JomoCallback(config=config)

    strategy = "ddp_find_unused_parameters_false" if args.num_devices > 1 else "auto"

    trainer = L.Trainer(
        logger=wandb_logger,
        callbacks=[checkpoint_callback, lr_monitor, wandb_extra],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        strategy=strategy,
        num_nodes=1,
        devices=config["num_devices"],
        default_root_dir=config["save_dir"],
        max_epochs=config["epochs"],
        precision=config["precision"],
        fast_dev_run=config["fast_dev_run"],
        limit_val_batches=config["limit_val_batches"],
        limit_train_batches=config["limit_train_batches"],
        overfit_batches=config["overfit_batches"],
        check_val_every_n_epoch=config["check_val_every_n_epoch"],
        num_sanity_val_steps=0 if config["overfit_batches"] > 0 else 2,
        accumulate_grad_batches=config["accumulate_grad_batches"],
        gradient_clip_val=config["gradient_clip_val"],
        log_every_n_steps=1,
        sync_batchnorm=args.num_devices > 1,
    )

    trainer.fit(model=model, datamodule=data, ckpt_path="last")

    if trainer.global_rank == 0:
        if torch.cuda.is_available():
            peak_mem = torch.cuda.max_memory_allocated() / 1e9
            trainer.print(f"Peak GPU memory: {peak_mem:.2f} GB")
            wandb.summary["peak_gpu_memory_gb"] = peak_mem
    wandb.finish()

    print(f"\nPretraining complete. Use for finetuning:\n  {version_dir}/last.ckpt")


if __name__ == "__main__":
    main()
