#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=luna,lora
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/unet_b/from_scratch_care/hp_%A_%a.log
#SBATCH --time=30-00:00:00
#SBATCH --job-name=hp_scratch_unetb_care
#SBATCH --array=0-59%4

# From-scratch (random init) HP search on CARE-Whole Heart — unet_b.
# NO --pretrained_ckpt. One sweep per architecture; the winner is the single
# from-scratch cardiac baseline shared by AMAES and VoCo-UNetB. Same grid and
# protocol as the pretrained unet_b sweeps so pretrained-vs-scratch is not
# confounded by a different search space.
#
# After all tasks finish:
#   python src/finetuning/collect_hp_results.py \
#     --search_dir artifacts/hp_search/unet_b/from_scratch_care \
#     --output     artifacts/hp_search/unet_b/from_scratch_care/best_config.json \
#     --method     scratch_unet_b_care

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
CONFIGS_JSON="$REPO/artifacts/hp_search/hp_configs.json"
CARE_DATA=/vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"

mkdir -p "$WANDB_DIR" \
  "$REPO/slurm_logs/unet_b/from_scratch_care" \
  "$REPO/artifacts/hp_search/unet_b/from_scratch_care"

echo "=== scratch unet_b CARE HP | array task ${SLURM_ARRAY_TASK_ID}/59 ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi

python "$REPO/src/hp_search/hp_search_unetb.py" \
  --dataset         care \
  --data_dir        "$CARE_DATA" \
  --save_dir        "$REPO/artifacts/hp_search/unet_b/from_scratch_care" \
  --splits_json     "$REPO/artifacts/splits/care_splits.json" \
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