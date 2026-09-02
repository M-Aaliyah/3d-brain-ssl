#!/bin/bash
#SBATCH --partition=gpus
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/amaes/encoder_only_frozen/eval_bratsmen_amaes.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=eval_bratsmen_amaes

# AMAES inference + BraTS-MEN evaluation — single GPU on gpus.
#
# Loads last.ckpt = best val/loss epoch weights.
# Evaluates on test split with same lesion-wise Dice/HD95 as nnUNet.
#
# UPDATE FINETUNE_CKPT before submitting.

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
RUN_TAG="encoder_only_frozen"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

mkdir -p "$REPO/slurm_logs/amaes/$RUN_TAG"

FINETUNE_CKPT="/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/artifacts/models/finetuning/amaes/encoder_only_frozen/unet_b/version_0/last.ckpt"

# eval_brats_men_amaes.py needs yucca-preprocessed data (.npy + .pkl),
# NOT the raw NIfTI data. Same directory as used for finetuning.
DATA_DIR="$REPO/data/brats_men_yucca_preprocessed"

PRED_DIR="$REPO/artifacts/predictions/amaes/$RUN_TAG"
RESULTS_DIR="$REPO/artifacts/results/amaes/$RUN_TAG"
mkdir -p "$PRED_DIR" "$RESULTS_DIR"

echo "=== AMAES evaluation ==="
hostname && date
nvidia-smi
ls -lh "$FINETUNE_CKPT" || { echo "ERROR: finetuning checkpoint not found at $FINETUNE_CKPT"; exit 1; }

python "$REPO/src/inference/eval_brats_men_amaes.py" \
    --ckpt_path    "$FINETUNE_CKPT" \
    --splits_json  "$REPO/artifacts/splits/brats_men_splits.json" \
    --data_dir     "$DATA_DIR" \
    --output_dir   "$PRED_DIR" \
    --results_dir  "$RESULTS_DIR" \
    --patch_size   96 \
    --split        test

echo "=== Evaluation complete ==="
date
echo "Results: $RESULTS_DIR/brats_men_summary.csv"