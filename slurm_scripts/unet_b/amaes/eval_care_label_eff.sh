#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=luna
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/unet_b/amaes/care_label_eff/eval_%a.%N.%j.log
#SBATCH --time=5-00:00:00
#SBATCH --job-name=eval_care_amaes_le
#SBATCH --array=0-2

set -eo pipefail

N_VALUES=(1 6 21)
N=${N_VALUES[$SLURM_ARRAY_TASK_ID]}

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env

RUN_TAG="encoder_only_unfrozen_care_label_eff_${N}cases"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

mkdir -p "$REPO/slurm_logs/unet_b/amaes/care_label_eff"

FINETUNE_CKPT="$REPO/artifacts/models/finetuning/unet_b/amaes/$RUN_TAG/unet_b/version_0/last.ckpt"
DATA_DIR="/vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE"

# Evaluation always uses the same held-out 12-case test set.
SPLITS="$REPO/artifacts/splits/care_splits.json"

PRED_DIR="$REPO/artifacts/predictions/unet_b/amaes/$RUN_TAG"
RESULTS_DIR="$REPO/artifacts/results/unet_b/amaes/$RUN_TAG"

mkdir -p "$PRED_DIR" "$RESULTS_DIR"

echo "=== AMAES-UNetB CARE evaluation | ${N} labelled training cases ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi

ls -lh "$FINETUNE_CKPT" || {
    echo "ERROR: checkpoint not found at $FINETUNE_CKPT"
    exit 1
}

python "$REPO/src/inference/eval_care_unetb.py" \
    --ckpt_path    "$FINETUNE_CKPT" \
    --splits_json  "$SPLITS" \
    --data_dir     "$DATA_DIR" \
    --output_dir   "$PRED_DIR" \
    --results_dir  "$RESULTS_DIR" \
    --patch_size   96 \
    --overlap      0.5 \
    --split        test

echo "=== Evaluation complete | ${N} cases ==="
printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
echo "Results: $RESULTS_DIR/care_summary.csv"