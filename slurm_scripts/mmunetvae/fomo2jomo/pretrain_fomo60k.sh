#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --exclude=lora
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/fomo2jomo/pretrain_fomo60k_batch2.%N.%j.log
#SBATCH --time=30-00:00:00
#SBATCH --job-name=pretrain_fomo2jomo_batch2

# FOMO2JOMO pretraining on FOMO60K — 4-GPU DDP.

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
export DISABLE_NAN_WARNING=1

# NCCL settings required for this cluster
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL

# DDP rendezvous
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((10000 + SLURM_JOB_ID % 50000))

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"
mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/fomo2jomo"

echo "=== FOMO2JOMO pretraining ==="
hostname && date
echo "MASTER_ADDR=${MASTER_ADDR}  MASTER_PORT=${MASTER_PORT}"
nvidia-smi

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=4 \
    "$REPO/src/pretraining/pretrain_fomo60k_fomo2jomo.py" \
    --save_dir            "$REPO/artifacts" \
    --pretrain_data_dir   /vol/biomedic2/bglocker_studproj/am525/data/fomo-60k-preprocessed/FOMO60k \
    --model_name          mmunetvae \
    --patch_size          64 \
    --mask_patch_size     4 \
    --mask_ratio          0.2 \
    --epochs              100 \
    --warmup_epochs       5 \
    --batch_size          2 \
    --subject_oversample  6 \
    --learning_rate       1e-4 \
    --optimizer           AdamW \
    --precision           bf16-mixed \
    --augmentation_preset none \
    --checkpoint_every_n_epochs 25 \
    --num_workers         8 \
    --num_devices         4 \
    --experiment          pretrain_fomo60k_fomo2jomo_batch2 \
    --wandb_project       3d-brain-ssl

echo "=== Pretraining complete ==="
date
echo "Checkpoint: $REPO/artifacts/models/pretraining/fomo2jomo/FOMO60k/mmunetvae/versions/version_0/last.ckpt"