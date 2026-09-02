#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/mmunetvae/fomo2jomo/encoder_only_unfrozen_v1/hp_search_fomo2jomo_%A_%a.log
#SBATCH --time=20-00:00:00
#SBATCH --job-name=hp_fomo2jomo_v1
#SBATCH --array=0-59%10
# ─────────────────────────────────────────────────────────────────────
# FOMO2JOMO HP search — SLURM job array.
# 60 configs (LR×WD×loss), each task runs 1 config on 1 GPU.
# 50% of the full epochs for finetuning
#
# Submit:  sbatch hp_search_array_fomo2jomo.sh
# Monitor: squeue -u $USER
#
# After ALL tasks finish:
#   python src/hp_search/collect_hp_results.py \
#       --search_dir artifacts/hp_search/fomo2jomo/$RUN_TAG \
#       --output     artifacts/hp_search/fomo2jomo/$RUN_TAG/best_config.json
# ─────────────────────────────────────────────────────────────────────

# original fomo2jomo code where both only the encoder is kept and the decoder is discarded


set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
PRETRAINED_CKPT="$REPO/artifacts/models/pretraining/fomo2jomo/FOMO60k/mmunetvae/versions/version_1/last.ckpt"
CONFIGS_JSON="$REPO/artifacts/hp_search/hp_configs.json"
RUN_TAG="encoder_only_unfrozen_v1"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4
if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"
mkdir -p "$WANDB_DIR" \
         "$REPO/slurm_logs/mmunetvae/fomo2jomo/$RUN_TAG" \
         "$REPO/artifacts/hp_search/fomo2jomo/$RUN_TAG"


echo "=== FOMO2JOMO HP | array task ${SLURM_ARRAY_TASK_ID}/59 ==="
hostname && date
nvidia-smi
ls -lh "$PRETRAINED_CKPT" || { echo "ERROR: ckpt not found"; exit 1; }

python "$REPO/src/hp_search/hp_search_fomo2jomo.py" \
    --data_dir        "/vol/biomedic2/bglocker_studproj/am525/data/brats_men_yucca_preprocessed" \
    --save_dir        "$REPO/artifacts/hp_search/fomo2jomo/$RUN_TAG" \
    --splits_json     "$REPO/artifacts/splits/brats_men_splits.json" \
    --pretrained_ckpt "$PRETRAINED_CKPT" \
    --configs_json    "$CONFIGS_JSON" \
    --config_idx      "$SLURM_ARRAY_TASK_ID" \
    --model_name      mmunetvae \
    --patch_size      64 \
    --search_epochs   75 \
    --batch_size      2 \
    --train_batches_per_epoch 250 \
    --precision       bf16-mixed \
    --augmentation_preset none \
    --num_devices     1 \
    --num_workers     8 \
    --wandb_project   3d-brain-ssl

echo "=== Task ${SLURM_ARRAY_TASK_ID} complete ===" && date