#!/bin/bash
#SBATCH --partition=gpus
#SBATCH --gres=gpu:1
#SBATCH --exclude=lora
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/supervised/nnunet_preprocess_care.%N.%j.log
#SBATCH --time=10-06:00:00
#SBATCH --job-name=nnunet_care_preprocess

set -euo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env

export MKL_INTERFACE_LAYER=GNU

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export MKL_INTERFACE_LAYER=GNU
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export nnUNet_raw="$REPO/data/nnunet/nnUNet_raw"
export nnUNet_preprocessed="$REPO/data/nnunet/nnUNet_preprocessed"
export nnUNet_results="$REPO/data/nnunet/nnUNet_results"
export PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=1

mkdir -p "$nnUNet_preprocessed" "$nnUNet_results" \
         "$REPO/slurm_logs/supervised/care"

echo "=== nnUNet preprocessing | CARE-Whole Heart ===" && hostname && date

nnUNetv2_plan_and_preprocess -d 2 --verify_dataset_integrity

echo "=== Done ===" && date