#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=lora
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/unet_b/from_scratch_care/train_scratch_unetb_care.%N.%j.log
#SBATCH --time=30-00:00:00
#SBATCH --job-name=scratch_care_unetb

# unet_b trained directly on CARE-Whole Heart — NO cardiac pretraining, NO
# --pretrained_ckpt passed. This is the shared from-scratch baseline for the
# unet_b architecture, serving both the AMAES and VoCo-UNetB cardiac
# comparisons.
#
# HP from the unet_b/from_scratch_care HP search (random-init sweep,
# 60 configs, 75 epochs): lr 2e-4 / wd 1e-5 / ce / warmup_cosine
#   -> val_dice 0.9628

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
RUN_TAG="from_scratch_care"
CARE_DATA=/vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE

# ===================== scratch unet_b CARE best config =====================
BEST_LR="2e-4"
BEST_WD="1e-5"
BEST_LOSS_FN="ce"
BEST_SCHEDULER="warmup_cosine"
# ==========================================================================

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"

mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/unet_b/from_scratch_care"

echo "=== unet_b trained FROM SCRATCH on CARE-Whole Heart ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi

python "$REPO/src/finetuning/finetune_unetb.py" \
  --dataset         care \
  --data_dir        "$CARE_DATA" \
  --save_dir        "$REPO/artifacts/models/finetuning/unet_b/$RUN_TAG" \
  --splits_json     "$REPO/artifacts/splits/care_splits.json" \
  --method          scratch \
  --model_name      unet_b \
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
  --experiment      from_scratch_unetb_care \
  --wandb_project   3d-brain-ssl \
  --new_version

echo "=== Scratch training complete ===" && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
echo "Checkpoint: $REPO/artifacts/models/finetuning/unet_b/$RUN_TAG/unet_b/version_0/last.ckpt"