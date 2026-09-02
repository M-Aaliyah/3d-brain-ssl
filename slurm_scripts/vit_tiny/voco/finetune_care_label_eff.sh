#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=luna,lora
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/vit_tiny/voco_vit/voco_vit_label_eff_care/finetune_%a.%N.%j.log
#SBATCH --time=5-00:00:00
#SBATCH --job-name=voco_vit_care_labeleff
#SBATCH --array=0-2

# VoCo-ViT label-efficiency finetuning on CARE-Whole Heart over reduced
# labelled training subsets of 1, 6 and 21 cases, initialised from the
# Cardiac60k-pretrained checkpoint. Validation and test partitions are
# unchanged, and the configuration selected on the full 42-case training split
# is reused at every subset size.

set -eo pipefail

N_VALUES=(1 6 21)
N=${N_VALUES[$SLURM_ARRAY_TASK_ID]}

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
RUN_TAG="voco_vit_care_label_eff_${N}cases"
CARE_DATA=/vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE
PRETRAINED_CKPT="$REPO/artifacts/models/pretraining/voco/Cardiac60k/vit_tiny/versions/version_0/last.ckpt"
SPLITS="$REPO/artifacts/splits/care_label_efficiency_splits/care_splits_${N}.json"

# ===================== VoCo-ViT best config (CARE) =====================
BEST_LR="1e-4"
BEST_WD="3e-5"
BEST_LOSS_FN="dicece"
BEST_SCHEDULER="cosine"
# =======================================================================

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"

mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/vit_tiny/voco_vit/voco_vit_label_eff_care"

echo "=== VoCo-ViT finetuning on CARE-Whole Heart | ${N} cases ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi

ls -lh "$PRETRAINED_CKPT" || { echo "ERROR: pretrained ckpt not found"; exit 1; }
ls -lh "$SPLITS"          || { echo "ERROR: splits not found: $SPLITS"; exit 1; }

python "$REPO/src/finetuning/finetune_vit.py" \
  --dataset         care \
  --data_dir        "$CARE_DATA" \
  --save_dir        "$REPO/artifacts/models/finetuning/vit_tiny/voco/encoder_only_unfrozen_label_eff_care/${N}cases" \
  --splits_json     "$SPLITS" \
  --pretrained_ckpt "$PRETRAINED_CKPT" \
  --method          voco_vit \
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
  --experiment      "voco_vit_care_label_eff_${N}cases" \
  --wandb_project   3d-brain-ssl \
  --new_version

echo "=== Finetuning complete | ${N} cases ===" && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
echo "Checkpoint: $REPO/artifacts/models/finetuning/vit_tiny/$RUN_TAG/vit_tiny/version_0/last.ckpt"