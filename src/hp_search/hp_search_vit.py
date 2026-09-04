#!/usr/bin/env python
"""
HP search for ViT finetuning (VoCo-ViT or NeuroJEPA-ViT) on BraTS-MEN.

Modes:
- Sequential (1 GPU)
- Array (multiple GPUs, one config per GPU)

Writes:
- artifacts/hp_search/$METHOD/results.json
- artifacts/hp_search/$METHOD/best_config.json
"""

import os, sys, json, itertools, argparse, warnings, logging

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(REPO_ROOT, "src")
for p in [SRC_ROOT, REPO_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import lightning as L
import wandb
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from batchgenerators.utilities.file_and_folder_operations import (
    maybe_mkdir_p as ensure_dir_exists,
)
from models.vit_segmentation_lightening import ViTSegLightning, transfer_encoder_weights
from augmentations.finetune_augmentation_presets import get_finetune_augmentation_params
from utils.utils import setup_seed, load_pretrained_weights
from yucca.modules.data.augmentation.YuccaAugmentationComposer import (
    YuccaAugmentationComposer,
)
from yucca.modules.data.data_modules.YuccaDataModule import YuccaDataModule
from yucca.modules.data.datasets.YuccaDataset import YuccaTrainDataset
from data.brats_men.brats_men_config import bratsmen_config
from data.care_whole_heart.care_whole_heart_config import care_config
from hp_search.callbacks import ValDiceTracker
from data.splits_config import SplitsConfig

DATASET_CONFIGS = {"brats_men": bratsmen_config, "care": care_config}


def run_config(
    run_tag,
    lr,
    wd,
    loss_fn,
    lr_scheduler,
    args,
    splits,
    task_type,
    num_classes,
    num_mod,
    search_dir,
):
    run_dir = os.path.join(search_dir, run_tag)
    ensure_dir_exists(run_dir)
    config = {
        "experiment": f"{args.method}_hp_{run_tag}",
        "run_type": "finetune" if args.pretrained_ckpt else "scratch",
        "task_type": task_type,
        "model_name": args.model_size,
        "model_dimensions": "3D",
        "version": 0,
        "save_dir": run_dir,
        "train_data_dir": args.data_dir,
        "version_dir": run_dir,
        "pretrained_ckpt": args.pretrained_ckpt,
        "seed": setup_seed(False),
        "num_classes": num_classes,
        "num_modalities": num_mod,
        "image_extension": ".npy",
        "allow_missing_modalities": False,
        "labels": list(DATASET_CONFIGS[args.dataset]["labels"].keys()),
        "batch_size": args.batch_size,
        "learning_rate": lr,
        "weight_decay": wd,
        "patch_size": (args.patch_size,) * 3,
        "precision": args.precision,
        "augmentation_preset": args.augmentation_preset,
        "epochs": args.search_epochs,
        "train_batches_per_epoch": args.train_batches_per_epoch,
        "effective_batch_size": args.num_devices * args.batch_size,
        "train_dataset_size": len(splits.train(0)),
        "val_dataset_size": len(splits.val(0)),
        "num_devices": args.num_devices,
        "num_workers": args.num_workers,
        "loss_fn": loss_fn,
        "lr_scheduler": lr_scheduler,
    }
    aug_params = get_finetune_augmentation_params(args.augmentation_preset)
    augmenter = YuccaAugmentationComposer(
        patch_size=config["patch_size"],
        task_type_preset="segmentation",
        parameter_dict=aug_params,
        deep_supervision=False,
    )
    data_module = YuccaDataModule(
        train_dataset_class=YuccaTrainDataset,
        composed_train_transforms=augmenter.train_transforms,
        composed_val_transforms=augmenter.val_transforms,
        patch_size=config["patch_size"],
        batch_size=config["batch_size"],
        train_data_dir=config["train_data_dir"],
        image_extension=config["image_extension"],
        task_type=config["task_type"],
        splits_config=splits,
        split_idx=0,
        num_workers=args.num_workers,
        val_sampler=None,
    )

    model = ViTSegLightning(
        config=config,
        learning_rate=lr,
        weight_decay=wd,
        loss_fn=loss_fn,
        lr_scheduler=lr_scheduler,
        model_size=args.model_size,
        vit_patch_size=args.vit_patch_size,
    )

    if args.pretrained_ckpt:
        sd = load_pretrained_weights(args.pretrained_ckpt, compile_flag=False)
        n = transfer_encoder_weights(model.model, sd)
        assert n > 0, "No encoder weights transferred! Check utils.py remap (v2)."
        print(f"[finetune] transferred {n} encoder tensors from {args.pretrained_ckpt}")
    else:
        print("[scratch] random init — no pretrained weights loaded")

    wandb_logger = L.pytorch.loggers.WandbLogger(
        project=args.wandb_project,
        name=f"{args.method}_hp_{run_tag}",
        save_dir=os.path.join(REPO_ROOT, "wandb"),
        log_model=False,
        tags=["hp_search", args.method, args.dataset],
        config={
            "lr": lr,
            "weight_decay": wd,
            "loss_fn": loss_fn,
            "lr_scheduler": lr_scheduler,
        },
    )
    dice_tracker = ValDiceTracker()
    ckpt = ModelCheckpoint(
        dirpath=run_dir,
        every_n_epochs=10,
        save_top_k=1,
        filename="best",
        enable_version_counter=False,
        monitor="val/dice",
        mode="max",
    )
    trainer = L.Trainer(
        callbacks=[ckpt, LearningRateMonitor("step"), dice_tracker],
        logger=wandb_logger,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=args.num_devices,
        max_epochs=args.search_epochs,
        limit_train_batches=args.train_batches_per_epoch,
        precision=args.precision,
        log_every_n_steps=1,
    )
    trainer.fit(model=model, datamodule=data_module)
    best = dice_tracker.best_val_dice()
    wandb.summary["best_val_dice"] = best
    wandb.finish()
    result = {
        "run_tag": run_tag,
        "lr": lr,
        "weight_decay": wd,
        "loss_fn": loss_fn,
        "lr_scheduler": lr_scheduler,
        "best_val_dice": best,
        "checkpoint": os.path.join(run_dir, "best.ckpt"),
    }
    print(f"  [{run_tag}] val_dice={best:.4f}")
    return result


def main():
    logging.getLogger().setLevel(logging.INFO)
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--splits_json", required=True)
    ap.add_argument("--pretrained_ckpt", default=None)
    ap.add_argument("--method", default="voco_vit", help="voco_vit | jepa")
    ap.add_argument("--model_size", default="vit_tiny")
    ap.add_argument("--vit_patch_size", type=int, default=16)
    ap.add_argument("--patch_size", type=int, default=96)
    ap.add_argument("--search_epochs", type=int, default=75)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--train_batches_per_epoch", type=int, default=250)
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--augmentation_preset", default="basic")
    ap.add_argument("--num_devices", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--wandb_project", default="3d-brain-ssl")
    ap.add_argument("--lr_values", type=float, nargs="+", default=[2e-4, 1e-4])
    ap.add_argument("--wd_values", type=float, nargs="+", default=[1e-5, 3e-5])
    ap.add_argument(
        "--loss_fns",
        type=str,
        nargs="+",
        default=["dicece", "ce", "dice", "tversky_ce", "dice_focal"],
    )
    ap.add_argument(
        "--schedulers",
        type=str,
        nargs="+",
        default=["cosine", "warmup_cosine", "cyclic"],
    )
    ap.add_argument("--configs_json", default=None)
    ap.add_argument("--config_idx", type=int, default=None)
    ap.add_argument("--dataset", default="brats_men", choices=["brats_men", "care"])
    args = ap.parse_args()

    search_dir = args.save_dir
    ensure_dir_exists(search_dir)
    splits = SplitsConfig(args.splits_json)
    ds_config = DATASET_CONFIGS[args.dataset]
    task_type = ds_config["task_type"]
    num_classes = ds_config["num_classes"]
    num_modalities = len(ds_config["modalities"])

    if args.config_idx is not None: # SLURM array mode
        assert args.configs_json is not None
        with open(args.configs_json) as f:
            cfg = json.load(f)[args.config_idx]
        result = run_config(
            cfg["run_tag"],
            cfg["lr"],
            cfg["wd"],
            cfg["loss_fn"],
            cfg.get("lr_scheduler", "cosine"),
            args,
            splits,
            task_type,
            num_classes,
            num_modalities,
            search_dir,
        )
        with open(os.path.join(search_dir, cfg["run_tag"], "result.json"), "w") as f:
            json.dump(result, f, indent=2)
        return

    configs = list(
        itertools.product(
            args.lr_values, args.wd_values, args.loss_fns, args.schedulers
        )
    )
    all_results = []
    for lr, wd, loss_fn, sched in configs:
        lr_tag = f"lr_{lr:.0e}".replace("-", "m")
        wd_tag = f"wd_{wd:.0e}".replace("-", "m")
        run_tag = f"{lr_tag}_{wd_tag}_{loss_fn}_{sched}"
        all_results.append(
            run_config(
                run_tag,
                lr,
                wd,
                loss_fn,
                sched,
                args,
                splits,
                task_type,
                num_classes,
                num_modalities,
                search_dir,
            )
        )
        with open(os.path.join(search_dir, "results.json"), "w") as f:
            json.dump({"method": args.method, "all_results": all_results}, f, indent=2)
    best = max(all_results, key=lambda r: r["best_val_dice"])
    with open(os.path.join(search_dir, "best_config.json"), "w") as f:
        json.dump(best, f, indent=2)
    print(f"Best: {best}")


if __name__ == "__main__":
    main()
