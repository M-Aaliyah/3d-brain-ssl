#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/jepa/pretrain_fomo60k_jepa_vit_tiny.%N.%j.log
#SBATCH --time=25-00:00:00
#SBATCH --job-name=pretrain_fomo60k_jepa_vit_tiny

# Neuro-JEPA pretraining on FOMO60k, ViT-tiny.
# Flags follow paper Table 7 where a value transfers: pred_depth 4, grad_clip 3.0,
# EMA 0.99925, wd 0.04, bf16, LR 1e-4 -> 5.25e-4 -> 1e-6. Where the released
# config disagrees with the table (pred_depth 12, grad_clip 1.0), the table values are chosen.
# LR is the repo's two-stage recipe run as one job: warmup 17, constant 66,
# LINEAR decay 17 (the 40:160:40 ratio of Table 7's 240 epochs, scaled to 100).
# batch_size 2 x 4 GPUs = effective 8 -> 7,490 steps/epoch, matching AMAES/VoCo.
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
mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/jepa"
echo "=== JEPA-ViT pretraining (Neuro-JEPA released-config settings) ===" && hostname && date
echo "MASTER_ADDR=${MASTER_ADDR}  MASTER_PORT=${MASTER_PORT}"
nvidia-smi
torchrun \
--standalone \
--nnodes=1 \
--nproc_per_node=4 \
"$REPO/src/pretraining/pretrain_fomo60k_jepa.py" \
--pretrain_data_dir  /vol/biomedic2/bglocker_studproj/am525/data/fomo-60k-preprocessed/FOMO60k \
--splits_json        "$REPO/artifacts/splits/fomo60k_splits.json" \
--save_dir           "$REPO/artifacts" \
--model_size         vit_tiny \
--batch_size    2 \
--warmup_epochs 17 \
--anneal_epochs 17 \
--pred_depth    4 \
--grad_clip     3.0 \
--vit_patch_size     16 \
--crop_size          96 \
--in_chans           1 \
--pred_num_heads     6 \
--ema_m              0.99925 \
--bg_weight          0.1 \
--loss_exp           1.0 \
--epochs             100 \
--start_lr           1e-4 \
--ref_lr             5.25e-4 \
--final_lr           1e-6 \
--weight_decay       0.04 \
--min_foreground_fraction 0.1 \
--foreground_threshold    0.0 \
--precision          bf16-mixed \
--num_devices        4 \
--num_workers        8 \
--checkpoint_every_n_epochs 25 \
--experiment         pretrain_fomo60k_jepa_vit_tiny \
--wandb_project      3d-brain-ssl
# --new_version
echo "=== JEPA-ViT pretraining complete ===" && date
echo "Checkpoint: $REPO/artifacts/models/pretraining/jepa/FOMO60k/vit_tiny/versions/version_0/last.ckpt"