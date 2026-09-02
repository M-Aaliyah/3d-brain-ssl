#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --time=10-00:00:00
#SBATCH --job-name=brats_metrics_nnunet
#SBATCH --array=0-3
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/supervised/bratsmen/nnunet150epochs_1fold/brats_metrics_%a.%N.%j.log

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export nnUNet_raw="$REPO/data/nnunet/nnUNet_raw"

TAGS=(full 330 83 8)
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}

PRED_DIR="$REPO/data/nnunet/nnunet_predictions_150ep_bestckpt_${TAG}"
GT_DIR="$nnUNet_raw/Dataset001_BraTSMEN/labelsTs"
OUT_DIR="$REPO/artifacts/results/nnunet/brats_bestckpt_${TAG}"

mkdir -p "$OUT_DIR" "$REPO/slurm_logs/supervised"

echo "=== BraTS metrics: $TAG ==="
hostname
date

python "$REPO/src/eval/evaluate_brats_men.py" \
    --pred_dir "$PRED_DIR" \
    --gt_dir "$GT_DIR" \
    --output_dir "$OUT_DIR"

python "$REPO/src/inference/calculate_std_cases.py" \
    --csv "$OUT_DIR/brats_men_metrics.csv" \
    --model "nnunet_${TAG}_bestckpt" \
    --output "$OUT_DIR/nnunet_${TAG}_bratsmen_std_cases.log"

echo "=== Finished $TAG ==="
date