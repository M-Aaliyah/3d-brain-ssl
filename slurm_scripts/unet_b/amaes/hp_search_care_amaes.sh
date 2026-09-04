#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=lora
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/unet_b/amaes/hp_search_care/hp_search_amaes_%A_%a.log
#SBATCH --time=20-00:00:00
#SBATCH --job-name=hp_amaes_care
#SBATCH --array=0-59%4

# ─────────────────────────────────────────────────────────────────────
# AMAES HP search on CARE-Whole Heart — SLURM job array.
# 60 configs (LR x WD x loss x scheduler), each task runs 1 config on 1 GPU,
# using the Cardiac60k-pretrained unet_b_lw_dec encoder. Same grid and budget
# as the cardiac VoCo-UNetB and from-scratch sweeps. Unlike the brain
# experiments both pretraining and downstream data are single-channel, so the
# input convolution transfers directly rather than being reinitialised.
#
# Submit:  sbatch hp_search_amaes_care.sh
# Monitor: squeue -u $USER
#
# After ALL tasks finish:
#   python src/hp_search/collect_hp_results.py \
#       --search_dir artifacts/hp_search/amaes/care \
#       --output     artifacts/hp_search/amaes/care/best_config.json \
#       --method     amaes_care
# ─────────────────────────────────────────────────────────────────────

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
PRETRAINED_CKPT="$REPO/artifacts/models/pretraining/amaes/Cardiac60k/unet_b_lw_dec/versions/version_0/last.ckpt"
CONFIGS_JSON="$REPO/artifacts/hp_search/hp_configs.json"
CARE_DATA=/vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE
RUN_TAG="hp_search_care"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"

mkdir -p "$WANDB_DIR" \
         "$REPO/slurm_logs/unet_b/amaes/hp_search_care" \
         "$REPO/artifacts/hp_search/amaes/encoder_only_care"

echo "=== AMAES CARE HP | array task ${SLURM_ARRAY_TASK_ID}/59 ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi

ls -lh "$PRETRAINED_CKPT" || { echo "ERROR: ckpt not found"; exit 1; }

python "$REPO/src/hp_search/hp_search_unetb.py" \
    --dataset         care \
    --data_dir        "$CARE_DATA" \
    --save_dir        "$REPO/artifacts/hp_search/amaes/encoder_only_care" \
    --splits_json     "$REPO/artifacts/splits/care_splits.json" \
    --pretrained_ckpt "$PRETRAINED_CKPT" \
    --configs_json    "$CONFIGS_JSON" \
    --config_idx      "$SLURM_ARRAY_TASK_ID" \
    --model_name      unet_b \
    --patch_size      96 \
    --search_epochs   75 \
    --batch_size      2 \
    --train_batches_per_epoch 250 \
    --precision       bf16-mixed \
    --augmentation_preset basic \
    --num_devices     1 \
    --num_workers     8 \
    --wandb_project   3d-brain-ssl

echo "=== Task ${SLURM_ARRAY_TASK_ID} complete ===" && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1