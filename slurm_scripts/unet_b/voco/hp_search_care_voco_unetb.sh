#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=lora
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/unet_b/voco_unetb/hp_search_care/hp_search_%A_%a.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=hp_voco_unetb_care
#SBATCH --array=0-59%4

# VoCo-UNetB HP search on CARE-Whole Heart, using the Cardiac60k-pretrained
# checkpoint. Same grid and protocol as the cardiac AMAES and from-scratch
# sweeps. Uses hp_search_amaes.py, which detects the VoCo checkpoint structure
# and remaps student.encoder.* -> model.encoder.*. Unlike the brain
# experiments, both pretraining and downstream data are single-channel, so the
# input convolution transfers directly rather than being reinitialised.
#
# After all tasks finish:
#   python src/hp_search/collect_hp_results.py \
#     --search_dir artifacts/hp_search/unet_b/voco_unetb/care \
#     --output     artifacts/hp_search/unet_b/voco_unetb/care/best_config.json \
#     --method     voco_unetb_care

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
PRETRAINED_CKPT="$REPO/artifacts/models/pretraining/voco/Cardiac60k/unet_b/versions/version_0/last.ckpt"
CONFIGS_JSON="$REPO/artifacts/hp_search/hp_configs.json"
CARE_DATA=/vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE
RUN_TAG="care"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"

mkdir -p "$WANDB_DIR" \
  "$REPO/slurm_logs/unet_b/voco_unetb/hp_search_care" \
  "$REPO/artifacts/hp_search/voco_unetb/$RUN_TAG"

echo "=== VoCo-UNetB CARE HP | array task ${SLURM_ARRAY_TASK_ID}/59 ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi

ls -lh "$PRETRAINED_CKPT" || { echo "ERROR: ckpt not found"; exit 1; }

python "$REPO/src/hp_search/hp_search_amaes.py" \
  --dataset         care \
  --data_dir        "$CARE_DATA" \
  --save_dir        "$REPO/artifacts/hp_search/voco_unetb/$RUN_TAG" \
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