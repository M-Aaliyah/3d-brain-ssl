#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=lora
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/unet_b/voco_unetb/finetune_care.%N.%j.log
#SBATCH --time=30-00:00:00
#SBATCH --job-name=voco_finetune_care_unetb

# VoCo-UNetB: Cardiac60k-pretrained unet_b encoder, finetuned on CARE-Whole
# Heart. Encoder transferred (VoCo student.encoder.* remapped), decoder and
# output head randomly initialised, encoder UNFROZEN. Unlike the brain
# experiments both pretraining and downstream data are single-channel, so the
# input convolution transfers directly.

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
CARE_DATA=/vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE
PRETRAINED_CKPT="$REPO/artifacts/models/pretraining/voco/Cardiac60k/unet_b/versions/version_0/last.ckpt"

# ===================== VoCo-UNetB best config (CARE) =====================
BEST_LR="2e-4"
BEST_WD="1e-5"
BEST_LOSS_FN="dicece"
BEST_SCHEDULER="warmup_cosine"
# =========================================================================

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"

mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/unet_b/voco_unetb"

echo "=== VoCo-UNetB finetuning on CARE-Whole Heart (Cardiac60k-pretrained) ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi

ls -lh "$PRETRAINED_CKPT" || { echo "ERROR: pretrained ckpt not found"; exit 1; }

python "$REPO/src/finetuning/finetune_unetb.py" \
    --dataset         care \
    --data_dir        "$CARE_DATA" \
    --save_dir        "$REPO/artifacts/models/finetuning/unet_b/voco/encoder_only_unfrozen" \
    --splits_json     "$REPO/artifacts/splits/care_splits.json" \
    --pretrained_ckpt "$PRETRAINED_CKPT" \
    --method          voco \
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
    --experiment      voco_finetune_care_unetb \
    --wandb_project   3d-brain-ssl \
    --new_version

echo "=== Finetuning complete ===" && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
echo "Checkpoint: $REPO/artifacts/models/finetuning/unet_b/$RUN_TAG/unet_b/version_0/last.ckpt"