#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/amaes/encoder_only/hp_search_amaes_%A_%a.log
#SBATCH --time=20-00:00:00
#SBATCH --job-name=hp_amaes
#SBATCH --array=0-59%10
# ─────────────────────────────────────────────────────────────────────
# AMAES HP search — SLURM job array.
# 60 configs (LR×WD×loss×scheduler), each task runs 1 config on 1 GPU.
# 50% of the full epochs for finetuning
#
# Submit:  sbatch hp_search_amaes.sh
# Monitor: squeue -u $USER
#
# After ALL tasks finish (check: squeue -u $USER shows nothing):
#   python src/hp_search/collect_hp_results.py \
#       --search_dir artifacts/hp_search/amaes/$RUN_TAG \
#       --output     artifacts/hp_search/amaes/$RUN_TAG/best_config.json
# ─────────────────────────────────────────────────────────────────────

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
PRETRAINED_CKPT="$REPO/artifacts/models/pretraining/amaes/FOMO60k/unet_b_lw_dec/versions/version_0/last.ckpt"
CONFIGS_JSON="$REPO/artifacts/hp_search/hp_configs.json"
RUN_TAG="encoder_only"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4
if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"
mkdir -p "$WANDB_DIR" \
         "$REPO/slurm_logs/amaes/$RUN_TAG" \
         "$REPO/artifacts/hp_search/amaes/$RUN_TAG"


echo "=== AMAES HP | array task ${SLURM_ARRAY_TASK_ID}/59 ==="
hostname && date
nvidia-smi
ls -lh "$PRETRAINED_CKPT" || { echo "ERROR: ckpt not found"; exit 1; }

python "$REPO/src/hp_search/hp_search_amaes.py" \
    --data_dir        "$REPO/data/brats_men_yucca_preprocessed" \
    --save_dir        "$REPO/artifacts/hp_search/amaes/$RUN_TAG" \
    --splits_json     "$REPO/artifacts/splits/brats_men_splits.json" \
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

echo "=== Task ${SLURM_ARRAY_TASK_ID} complete ===" && date