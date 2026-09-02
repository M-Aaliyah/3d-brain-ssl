#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=lora,luna
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/vit_tiny/from_scratch_care/hp_%A_%a.log
#SBATCH --time=30-00:00:00
#SBATCH --job-name=hp_scratch_vit_care
#SBATCH --array=0-59%4

# From-scratch (random init) HP search on CARE-Whole Heart — vit_tiny.
# NO --pretrained_ckpt. Winner is the single from-scratch cardiac baseline
# shared by Neuro-JEPA and VoCo-ViT. Uses the ViT grid (hp_configs_vit.json,
# LR {1e-4, 3e-5}), matching the pretrained ViT arms.
#
# After all tasks finish:
#   python src/hp_search/collect_hp_results.py \
#     --search_dir artifacts/hp_search/vit_tiny/from_scratch_care \
#     --output     artifacts/hp_search/vit_tiny/from_scratch_care/best_config.json \
#     --method     scratch_vit_tiny_care

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
CONFIGS_JSON="$REPO/artifacts/hp_search/hp_configs_vit.json"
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
  "$REPO/slurm_logs/vit_tiny/from_scratch_care" \
  "$REPO/artifacts/hp_search/vit_tiny/from_scratch_care"

echo "=== scratch vit_tiny CARE HP | array task ${SLURM_ARRAY_TASK_ID}/59 ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi

python "$REPO/src/hp_search/hp_search_vit.py" \
  --dataset         care \
  --data_dir        "$CARE_DATA" \
  --save_dir        "$REPO/artifacts/hp_search/vit_tiny/from_scratch_care" \
  --splits_json     "$REPO/artifacts/splits/care_splits.json" \
  --configs_json    "$CONFIGS_JSON" \
  --config_idx      "$SLURM_ARRAY_TASK_ID" \
  --method          scratch_vit \
  --model_size      vit_tiny \
  --vit_patch_size  16 \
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