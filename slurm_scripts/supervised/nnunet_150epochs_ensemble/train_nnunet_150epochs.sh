#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/supervised/18_june/train_nnunet_150ep_%a.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=nnunet_150ep
#SBATCH --array=0-4
# ─────────────────────────────────────────────────────────────────────
# nnUNet training — 150 epochs × 250 steps = 37,500 gradient steps.
# Matches SSL finetuning budget for fair comparison.
# Trainer: nnUNetTrainer_150epochs (src/supervised/nnunet_150epochs.py)
#
# BEFORE SUBMITTING — install trainer once:
#   cp src/supervised/nnunet_150epochs.py \
#      $(python -c "import nnunetv2, os; print(os.path.join(
#          os.path.dirname(nnunetv2.__file__),
#          'training/nnUNetTrainer/variants/training_length/'))")
#
# Submit:  mkdir -p slurm_logs/supervised/18_june
#          sbatch train_nnunet_150epochs.sh
# ─────────────────────────────────────────────────────────────────────
set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export nnUNet_compile=false
export PYTHONPATH="$REPO/src:$REPO:$PYTHONPATH"
export nnUNet_raw="$REPO/data/nnunet/nnUNet_raw"
export nnUNet_preprocessed="$REPO/data/nnunet/nnUNet_preprocessed"
export nnUNet_results="$REPO/data/nnunet/nnUNet_results"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONFAULTHANDLER=1

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export nnUNet_wandb_enabled=1
export nnUNet_wandb_project=3d-brain-ssl
export nnUNet_wandb_mode=online
export WANDB_NAME="nnunet_150ep_bratsmen_fold${SLURM_ARRAY_TASK_ID}"
export WANDB_DIR="$REPO/wandb"
mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/supervised/18_june"

echo "=== nnUNet 150ep | fold ${SLURM_ARRAY_TASK_ID} ==="
hostname && date
echo "nnUNet_raw=$nnUNet_raw"
echo "nnUNet_results=$nnUNet_results"
nvidia-smi

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
PY

echo "=== Starting training fold ${SLURM_ARRAY_TASK_ID} ==="
nnUNetv2_train 1 3d_fullres ${SLURM_ARRAY_TASK_ID} \
    -tr nnUNetTrainer_150epochs \
    --npz

echo "=== Fold ${SLURM_ARRAY_TASK_ID} complete ===" && date