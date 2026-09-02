#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=luna,lora
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/vit_tiny/from_scratch_care/train_scratch_vit.%N.%j.log
#SBATCH --time=5-00:00:00
#SBATCH --job-name=scratch_care_vit

# vit_tiny trained directly on CARE-Whole Heart — NO cardiac pretraining, NO
# --pretrained_ckpt passed. Shared from-scratch baseline for the vit_tiny
# architecture, serving both the VoCo-ViT and Neuro-JEPA cardiac comparisons.
#
# HP from the vit_tiny/from_scratch_care search (ViT grid, 60 configs,
# 75 epochs): lr 1e-4 / wd 1e-5 / ce / warmup_cosine -> val_dice 0.9396

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
RUN_TAG="from_scratch_care"
CARE_DATA=/vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE

# ===================== scratch vit_tiny best config (CARE) =====================
BEST_LR="1e-4"
BEST_WD="1e-5"
BEST_LOSS_FN="ce"
BEST_SCHEDULER="warmup_cosine"
# ==============================================================================

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"

mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/vit_tiny/from_scratch_care"

echo "=== vit_tiny trained FROM SCRATCH on CARE-Whole Heart ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi

python "$REPO/src/finetuning/finetune_vit.py" \
  --dataset         care \
  --data_dir        "$CARE_DATA" \
  --save_dir        "$REPO/artifacts/models/finetuning/vit_tiny/$RUN_TAG" \
  --splits_json     "$REPO/artifacts/splits/care_splits.json" \
  --method          scratch_vit \
  --model_size      vit_tiny \
  --vit_patch_size  16 \
  --patch_size      96 \
  --epochs          150 \
  --batch_size      2 \
  --train_batches_per_epoch 250 \
  --learning_rate   "$BEST_LR" \
  --weight_decay    "$BEST_WD" \
  --loss_fn         "$BEST_LOSS_FN" \
  --lr_scheduler    "$BEST_SCHEDULER" \
  --precision       bf16-mixed \
  --augmentation_preset basic \
  --num_devices     1 \
  --num_workers     8 \
  --experiment      from_scratch_vit_care \
  --wandb_project   3d-brain-ssl \
  --new_version

echo "=== Scratch training complete ===" && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
echo "Checkpoint: $REPO/artifacts/models/finetuning/vit_tiny/$RUN_TAG/vit_tiny/version_0/last.ckpt"