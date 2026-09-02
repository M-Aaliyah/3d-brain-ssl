#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/supervised/care/nnunet150epochs_fold0/eval_bestckpt.%N.%j.log
#SBATCH --time=1-00:00:00
#SBATCH --job-name=nnunet_care_eval

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export nnUNet_compile=false
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export nnUNet_raw="$REPO/data/nnunet/nnUNet_raw"
export nnUNet_preprocessed="$REPO/data/nnunet/nnUNet_preprocessed"
export nnUNet_results="$REPO/data/nnunet/nnUNet_results"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONFAULTHANDLER=1

mkdir -p "$REPO/slurm_logs/nnunet/care"

echo "=== CARE nnU-Net best-checkpoint inference + common evaluation ==="
hostname
date
nvidia-smi

python "$REPO/src/inference/eval_care_nnunet.py" \
    --repo "$REPO" \
    --care_data_dir /vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE \
    --splits_json "$REPO/artifacts/splits/care_splits.json" \
    --dataset_name Dataset002_CAREWholeHeart \
    --dataset_id 2 \
    --config 3d_fullres \
    --plans nnUNetPlans \
    --checkpoint checkpoint_best.pth \
    --runs full n21 n6 n1

echo "=== Done ==="
date
