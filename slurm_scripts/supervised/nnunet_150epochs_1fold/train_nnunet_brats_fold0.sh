#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/supervised/nnunet_150epochs_fold0/nnunet_train_150ep_fold0.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=nnunet_150ep_fold0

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

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export nnUNet_wandb_enabled=1
export nnUNet_wandb_project=3d-brain-ssl
export WANDB_NAME="nnunet_150ep_fold0_full660"
export WANDB_DIR="$REPO/wandb"

mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/supervised"

echo "=== nnUNet 150ep | fold 0 | full 660 patients ===" && hostname && date
nvidia-smi

nnUNetv2_train 1 3d_fullres 0 \
    -tr nnUNetTrainer_150epochs_SingleFold \
    --npz

echo "=== Done ===" && date