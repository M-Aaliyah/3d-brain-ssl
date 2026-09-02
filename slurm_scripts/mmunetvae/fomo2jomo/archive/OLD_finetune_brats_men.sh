#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/fomo2jomo/encoder_only_frozen/finetune_bratsmen.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=finetune_brats_men_fomo2jomo
# FOMO2JOMO standalone finetuning (if you want to run a single config
# without the HP search). Uses the same defaults as the shell script.
# For HP search results, use the winning checkpoint from hp_search_fomo2jomo directly.

# original fomo2jomo code where both only the encoder is kept and the decoder is discarded

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
PRETRAINED_CKPT="$REPO/artifacts/models/pretraining/fomo2jomo/FOMO60k/mmunetvae/versions/version_0/last.ckpt"
RUN_TAG="encoder_only_frozen"

# =====================================================================
# From the HP search results, the best config is:
BEST_LR="1e-4"
BEST_WD="1e-5"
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
mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/fomo2jomo/$RUN_TAG"

echo "=== FOMO2JOMO finetuning on BraTS-MEN ==="
hostname && date
nvidia-smi

python "$REPO/src/finetuning/finetune_fomo2jomo.py" \
    --data_dir        "$REPO/data/brats_men_yucca_preprocessed" \
    --save_dir        "$REPO/artifacts/models/finetuning/fomo2jomo/$RUN_TAG" \
    --splits_json     "$REPO/artifacts/splits/brats_men_splits.json" \
    --pretrained_ckpt "$PRETRAINED_CKPT" \
    --model_name      mmunetvae \
    --patch_size      64 \
    --epochs          150 \
    --batch_size      2 \
    --train_batches_per_epoch 250 \
    --learning_rate   "$BEST_LR" \
    --weight_decay    "$BEST_WD" \
    --loss_fn         "$BEST_LOSS_FN" \
    --lr_scheduler    "$BEST_SCHEDULER" \
    --precision       bf16-mixed \
    --augmentation_preset none \
    --num_devices     1 \
    --num_workers     8 \
    --experiment      fomo2jomo_finetune_bratsmen \
    --wandb_project   3d-brain-ssl \
    --new_version \
    --freeze_encoder

echo "=== Finetuning complete ==="
echo "Checkpoint: $REPO/artifacts/models/finetuning/fomo2jomo/$RUN_TAG/mmunetvae/version_0/last.ckpt"
date