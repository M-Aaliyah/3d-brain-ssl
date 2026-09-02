#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --nodelist=lora
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/unet_b/voco_unetb/pretrain_cardiac60k_unetb.%N.%j.log
#SBATCH --time=20-00:00:00
#SBATCH --job-name=pretrain_cardiac60k_voco_unetb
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
mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/unet_b/voco_unetb"
echo "=== VoCo unet_b pretraining on Cardiac60k ===" && hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
echo "MASTER_ADDR=${MASTER_ADDR}  MASTER_PORT=${MASTER_PORT}"
nvidia-smi
torchrun \
--standalone \
--nnodes=1 \
--nproc_per_node=4 \
"$REPO/src/pretraining/pretrain_fomo60k_voco.py" \
--save_dir            "$REPO/artifacts" \
--pretrain_data_dir   /data2/cardiac60k-preprocessed/Cardiac60k \
--splits_json         "$REPO/artifacts/splits/cardiac60k_splits.json" \
--dataset_name        Cardiac60k \
--cardiac_normalization \
--backbone            unetb \
--model_name          unet_b \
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
--checkpoint_every_n_epochs 10 \
--num_workers         4 \
--num_devices         4 \
--experiment          pretrain_cardiac60k_voco_unetb \
--wandb_project       3d-brain-ssl \
--new_version
echo "=== Pretraining complete ===" && date
CKPT="$REPO/artifacts/models/pretraining/voco/Cardiac60k/unet_b/versions/version_0/last.ckpt"
echo "Checkpoint: $CKPT"