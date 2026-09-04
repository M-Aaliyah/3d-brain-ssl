#!/usr/bin/env python
"""
Finetune a UNet-b encoder pretrained by AMAES or VoCo on segmentation.
All HP (lr, wd, loss_fn, lr_scheduler) set from HP search results.
"""

import os, sys, argparse, warnings, logging
import torch
import lightning as L
import wandb
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from batchgenerators.utilities.file_and_folder_operations import (
    maybe_mkdir_p as ensure_dir_exists,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(REPO_ROOT, "src")
for p in [SRC_ROOT, REPO_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from models.supervised_base import BaseSupervisedModel
from augmentations.finetune_augmentation_presets import get_finetune_augmentation_params
from utils.utils import setup_seed, find_checkpoint, load_pretrained_weights
from yucca.modules.data.augmentation.YuccaAugmentationComposer import (
    YuccaAugmentationComposer,
)
from yucca.modules.data.data_modules.YuccaDataModule import YuccaDataModule
from yucca.modules.callbacks.loggers import YuccaLogger
from yucca.modules.data.datasets.YuccaDataset import YuccaTrainDataset
from yucca.pipeline.configuration.configure_paths import detect_version
from data.brats_men.brats_men_config import bratsmen_config
from data.care_whole_heart.care_whole_heart_config import care_config
from data.splits_config import SplitsConfig

DATASET_CONFIGS = {"brats_men": bratsmen_config, "care": care_config}


def _remap_voco_encoder(raw_sd, model):
    """Map a VoCo student encoder ('...student.encoder.<suffix>') onto the
    finetuning model's encoder keys (matched by suffix after 'encoder.').
    Only the encoder is kept; proj head and EMA teacher are dropped. The model's
    own load_state_dict then filters by name+shape (so the 1->4ch first conv is
    rejected and stays fresh, exactly like the AMAES path)."""
    enc_by_suffix = {}
    for mk in model.state_dict().keys():
        if "encoder." in mk:
            enc_by_suffix[mk.split("encoder.", 1)[1]] = mk
    out = {}
    for k, v in raw_sd.items():
        if "student.encoder." not in k:
            continue
        suffix = k.split("student.encoder.", 1)[1]
        target = enc_by_suffix.get(suffix)
        if target is not None:
            out[target] = v
    return out


def main():
    logging.getLogger().setLevel(logging.INFO)
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--splits_json", required=True)
    p.add_argument("--pretrained_ckpt", default=None)
    p.add_argument(
        "--method",
        default="amaes",
        help="Naming/tags only (amaes|voco|scratch). AMAES path is unchanged.",
    )
    p.add_argument("--model_name", default="unet_b")
    p.add_argument("--patch_size", type=int, default=96)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--train_batches_per_epoch", type=int, default=100)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=3e-5)
    p.add_argument(
        "--loss_fn",
        default="dicece",
        choices=["dicece", "ce", "dice", "tversky_ce", "dice_focal"],
    )
    p.add_argument(
        "--lr_scheduler",
        default="cosine",
        choices=["cosine", "warmup_cosine", "cyclic"],
    )
    p.add_argument("--precision", default="bf16-mixed")
    p.add_argument("--augmentation_preset", default="basic")
    p.add_argument("--num_devices", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile_mode", default=None)
    p.add_argument("--experiment", default="amaes_finetune_bratsmen")
    p.add_argument("--wandb_project", default="3d-brain-ssl")
    p.add_argument("--new_version", action="store_true")
    p.add_argument("--fast_dev_run", action="store_true")
    p.add_argument("--freeze_encoder", action="store_true", default=False)
    p.add_argument("--dataset", default="brats_men", choices=["brats_men", "care"])

    args = p.parse_args()
    run_type = "finetune" if args.pretrained_ckpt else "scratch"
    experiment_name = f"{args.method}_{run_type}_{args.model_name}"
    save_dir = os.path.join(args.save_dir, args.model_name)
    continue_from = not args.new_version
    version = detect_version(save_dir, continue_from)
    version_dir = os.path.join(save_dir, f"version_{version}")
    ensure_dir_exists(version_dir)
    ckpt_path = find_checkpoint(version_dir, continue_from)

    splits = SplitsConfig(args.splits_json)
    ds_config = DATASET_CONFIGS[args.dataset]
    task_type = ds_config["task_type"]
    num_classes = ds_config["num_classes"]
    num_mod = len(ds_config["modalities"])

    config = {
        "experiment": experiment_name,
        "run_type": run_type,
        "task_type": task_type,
        "model_name": args.model_name,
        "model_dimensions": "3D",
        "version": version,
        "save_dir": save_dir,
        "train_data_dir": args.data_dir,
        "version_dir": version_dir,
        "pretrained_ckpt": args.pretrained_ckpt,
        "seed": setup_seed(continue_from),
        "num_classes": num_classes,
        "num_modalities": num_mod,
        "image_extension": ".npy",
        "allow_missing_modalities": False,
        "labels": list(ds_config["labels"].keys()),
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "loss_fn": args.loss_fn,
        "lr_scheduler": args.lr_scheduler,
        "patch_size": (args.patch_size,) * 3,
        "precision": args.precision,
        "augmentation_preset": args.augmentation_preset,
        "epochs": args.epochs,
        "train_batches_per_epoch": args.train_batches_per_epoch,
        "effective_batch_size": args.num_devices * args.batch_size,
        "train_dataset_size": len(splits.train(0)),
        "val_dataset_size": len(splits.val(0)),
        "num_devices": args.num_devices,
        "num_workers": args.num_workers,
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
    model = BaseSupervisedModel.create(
        task_type=task_type,
        config=config,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        loss_fn=args.loss_fn,
        lr_scheduler=args.lr_scheduler,
        do_compile=args.compile,
        compile_mode="default" if not args.compile_mode else args.compile_mode,
    )
    if run_type == "finetune":
        assert ckpt_path is None
        raw = torch.load(args.pretrained_ckpt, map_location="cpu")
        raw_sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
        if any("student.encoder." in k for k in raw_sd):
            # VoCo checkpoint: remap student encoder onto the model's encoder keys.
            sd = _remap_voco_encoder(raw_sd, model)
        else:
            # AMAES (or any other) checkpoint: original path, unchanged.
            sd = load_pretrained_weights(args.pretrained_ckpt, args.compile)
        n = model.load_state_dict(state_dict=sd, strict=False)
        assert n > 0
        print(f"Transferred {n} tensors from {args.pretrained_ckpt}")

    if args.freeze_encoder:
        for name, param in model.named_parameters():
            if "encoder" in name:
                param.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Encoder frozen. trainable: {trainable:,} / {total:,} params")
    wandb_logger = L.pytorch.loggers.WandbLogger(
        project=args.wandb_project,
        name=f"{experiment_name}_v{version}",
        save_dir=os.path.join(REPO_ROOT, "wandb"),
        log_model=False,
        tags=["finetuning", args.method, args.dataset, run_type],
    )
    yucca_logger = YuccaLogger(
        save_dir=save_dir,
        version=version,
        steps_per_epoch=args.train_batches_per_epoch,
    )
    ckpt_cb = ModelCheckpoint(
        dirpath=version_dir,
        every_n_epochs=10,
        save_top_k=1,
        filename="last",
        enable_version_counter=False,
        monitor="val/dice",
        mode="max",
    )
    trainer = L.Trainer(
        callbacks=[ckpt_cb, LearningRateMonitor("step")],
        logger=[yucca_logger, wandb_logger],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        strategy="auto",
        num_nodes=1,
        devices=args.num_devices,
        default_root_dir=save_dir,
        max_epochs=args.epochs,
        limit_train_batches=args.train_batches_per_epoch,
        precision=args.precision,
        fast_dev_run=args.fast_dev_run,
        log_every_n_steps=1,
    )
    trainer.fit(model=model, datamodule=data_module, ckpt_path=ckpt_path)
    if torch.cuda.is_available():
        wandb.summary["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    if ckpt_cb.best_model_score is not None:
        wandb.summary["best_val_dice"] = ckpt_cb.best_model_score.item()
    wandb.finish()
    print(f"Done. Checkpoint: {version_dir}/last.ckpt")


if __name__ == "__main__":
    main()
