#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/amaes_v2/pretrain_fomo60k.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=pretrain_fomo60k_amaes_v2

set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1

# NCCL settings required for this cluster (from working fomo25 script)
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL

# DDP — required for torchrun on this cluster
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((10000 + SLURM_JOB_ID % 50000))

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"
mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/amaes_v2"

echo "=== AMAES pretraining ==="
hostname && date
echo "MASTER_ADDR=${MASTER_ADDR}  MASTER_PORT=${MASTER_PORT}"
nvidia-smi

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=4 \
    "$REPO/src/pretraining/pretrain_fomo60k_amaes.py" \
    --save_dir            "$REPO/artifacts" \
    --pretrain_data_dir   /vol/biomedic2/bglocker_studproj/am525/data/fomo-60k-preprocessed/FOMO60k \
    --splits_json         "$REPO/artifacts/splits/fomo60k_splits.json" \
    --model_name          unet_b_lw_dec \
    --patch_size          96 \
    --mask_patch_size     4 \
    --mask_ratio          0.6 \
    --epochs              100 \
    --warmup_epochs       5 \
    --batch_size          2 \
    --learning_rate       1e-4 \
    --optimizer           AdamW \
    --precision           bf16-mixed \
    --augmentation_preset all \
    --checkpoint_every_n_epochs 25 \
    --num_workers         8 \
    --num_devices         4 \
    --experiment          pretrain_fomo60k_amaes_v2 \
    --wandb_project       3d-brain-ssl \
    --new_version

echo "=== Pretraining complete ==="
date
echo "Checkpoint: $REPO/artifacts/models/pretraining/amaes/FOMO60k/unet_b_lw_dec/versions/version_0/last.ckpt"