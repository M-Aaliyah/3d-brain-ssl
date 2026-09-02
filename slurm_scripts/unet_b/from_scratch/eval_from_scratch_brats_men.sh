#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=luna
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/unet_b/from_scratch_brats_men/eval_scratch_unetb.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=eval_scratch_brats_men_unetb
# Evaluate the unet_b from-scratch (no FOMO60k pretraining) baseline on the
# BraTS-MEN TEST split. Shared baseline for AMAES and VoCo-UNetB comparisons.
set -eo pipefail
REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
RUN_TAG="from_scratch_brats_men"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$REPO/slurm_logs/unet_b/$RUN_TAG"
FINETUNE_CKPT="$REPO/artifacts/models/finetuning/unet_b/$RUN_TAG/unet_b/version_0/last.ckpt"
DATA_DIR="$REPO/data/brats_men_yucca_preprocessed"
PRED_DIR="$REPO/artifacts/predictions/unet_b/$RUN_TAG"
RESULTS_DIR="$REPO/artifacts/results/unet_b/$RUN_TAG"
mkdir -p "$PRED_DIR" "$RESULTS_DIR"
echo "=== unet_b from-scratch baseline evaluation (TEST split) ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi
ls -lh "$FINETUNE_CKPT" || { echo "ERROR: checkpoint not found at $FINETUNE_CKPT"; exit 1; }
python "$REPO/src/inference/eval_brats_men_amaes.py" \
    --ckpt_path    "$FINETUNE_CKPT" \
    --splits_json  "$REPO/artifacts/splits/brats_men_splits.json" \
    --data_dir     "$DATA_DIR" \
    --output_dir   "$PRED_DIR" \
    --results_dir  "$RESULTS_DIR" \
    --patch_size   96 \
    --overlap      0.5 \
    --split        test
echo "=== Evaluation complete ===" && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
echo "Results: $RESULTS_DIR/brats_men_summary.csv"