#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/amaes/encoder_only_frozen/finetune_bratsmen_amaes.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=finetune_brats_men_amaes_frozen_encoder
# Full AMAES finetuning (150 epochs) with best LR, WD, loss_fn, and scheduler from HP search.

# original amaes code where both encoder and decoder are kept

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
PRETRAINED_CKPT="$REPO/artifacts/models/pretraining/amaes/FOMO60k/unet_b_lw_dec/versions/version_0/last.ckpt"
RUN_TAG="encoder_only_frozen" # update to store a new run in a subfolder of artifacts/finetuning/amaes/

# =====================================================================
# From the HP search results, the best config is:
BEST_LR="2e-4"
BEST_WD="3e-5"
BEST_LOSS_FN="dicece"
BEST_SCHEDULER="cosine"
# =====================================================================

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4
if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"
mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/amaes/$RUN_TAG"

echo "=== AMAES full finetuning (150 epochs, best config) on BraTS-MEN ==="
hostname && date
nvidia-smi

python "$REPO/src/finetuning/finetune_amaes.py" \
    --data_dir        "$REPO/data/brats_men_yucca_preprocessed" \
    --save_dir        "$REPO/artifacts/models/finetuning/amaes/$RUN_TAG" \
    --splits_json     "$REPO/artifacts/splits/brats_men_splits.json" \
    --pretrained_ckpt "$PRETRAINED_CKPT" \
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
    --experiment      amaes_finetune_bratsmen \
    --wandb_project   3d-brain-ssl \
    --new_version
    # --freeze_encoder

echo "=== Finetuning complete ==="
echo "Checkpoint: $REPO/artifacts/models/finetuning/amaes/$RUN_TAG/unet_b/version_0/last.ckpt"
date