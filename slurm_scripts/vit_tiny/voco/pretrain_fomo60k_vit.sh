#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/voco_vit/pretrain_fomo60k_vit.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=pretrain_fomo60k_voco_vit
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
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((10000 + SLURM_JOB_ID % 50000))
if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"
mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/voco_vit"

echo "MASTER_ADDR=${MASTER_ADDR}  MASTER_PORT=${MASTER_PORT}"
nvidia-smi
# Crop = VoCo paper Table 9: roi 96 -> roi_small 64 (encoder input), grid 4, canvas 384.
#   Per-method convention (crop matched to source paper, like AMAES 96 / FOMO2JOMO 64).
#   RoPE ViT handles the 64^3 pretrain -> 96^3 finetune token-count change.
# model_name vit_tiny: only used to give the checkpoint a distinct save path.
# batch_size 2 x 4 GPUs = effective 8, unified across methods (paper VoCo uses batch size 4 on 1 GPU)
# precision bf16-mixed: unified across all methods (overrides script default 16-mixed).
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=4 \
    "$REPO/src/pretraining/pretrain_fomo60k_voco.py" \
    --save_dir            "$REPO/artifacts" \
    --pretrain_data_dir   /vol/biomedic2/bglocker_studproj/am525/data/fomo-60k-preprocessed/FOMO60k \
    --splits_json         "$REPO/artifacts/splits/fomo60k_splits.json" \
    --backbone            vit_tiny \
    --model_name          vit_tiny \
    --vit_patch_size      16 \
    --input_channels      1 \
    --roi                 96 \
    --roi_small           64 \
    --grid                4 \
    --sw_batch_size       4 \
    --proj_hidden_dim     2048 \
    --proj_out_dim        2048 \
    --epochs              100 \
    --warmup_epochs       5 \
    --max_steps           -1 \
    --batch_size          2 \
    --learning_rate       1e-3 \
    --weight_decay        1e-2 \
    --optimizer           adamw \
    --precision           bf16-mixed \
    --checkpoint_every_n_epochs 25 \
    --num_workers         8 \
    --num_devices         4 \
    --experiment          pretrain_fomo60k_voco_vit \
    --wandb_project       3d-brain-ssl
    # --new_version
echo "=== Pretraining complete ===" && date
CKPT="$REPO/artifacts/models/pretraining/voco/FOMO60k/vit_tiny/versions/version_0/last.ckpt"
echo "Checkpoint: $CKPT"