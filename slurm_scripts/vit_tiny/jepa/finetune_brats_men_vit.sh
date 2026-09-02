#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=luna
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/vit_tiny/jepa/finetune_brats_men.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=jepa_finetune_brats_men_vit
# JEPA-ViT: FOMO60k-pretrained vit_tiny encoder, finetuned on BraTS-MEN.
# Encoder transferred (transfer_encoder_weights), decoder/head fresh, encoder UNFROZEN.
# NB: HP search on this pretrained encoder selected val_dice 0.6588 — well below
# the vit_tiny scratch baseline (0.7955). Pretraining loss converged to 0.007;
# downstream transfer is substantially worse than random init on this data.
set -eo pipefail
REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
RUN_TAG="jepa_vit"
PRETRAINED_CKPT="$REPO/artifacts/models/pretraining/jepa/FOMO60k/vit_tiny/versions/version_0/last.ckpt"
# ===================== JEPA-ViT best config (BraTS-MEN) =====================
BEST_LR="1e-4"
BEST_WD="3e-5"
BEST_LOSS_FN="dicece"
BEST_SCHEDULER="warmup_cosine"
# =============================================================================
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4
if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"
mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/vit_tiny/$RUN_TAG"
echo "=== JEPA-ViT finetuning on BraTS-MEN (FOMO60k-pretrained encoder) ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi
ls -lh "$PRETRAINED_CKPT" || { echo "ERROR: pretrained ckpt not found"; exit 1; }
python "$REPO/src/finetuning/finetune_vit.py" \
    --data_dir        "$REPO/data/brats_men_yucca_preprocessed" \
    --save_dir        "$REPO/artifacts/models/finetuning/vit_tiny/$RUN_TAG" \
    --splits_json     "$REPO/artifacts/splits/brats_men_splits.json" \
    --pretrained_ckpt "$PRETRAINED_CKPT" \
    --method          jepa \
    --model_size      vit_tiny \
    --vit_patch_size  16 \
    --patch_size      96 \
    --epochs          150 \
    --batch_size      2 \
    --train_batches_per_epoch 250 \
    --learning_rate   "$BEST_LR" \
    --weight_decay    "$BEST_WD" \
    --loss_fn         "$BEST_LOSS_FN" \
    --lr_scheduler    "$BEST_SCHEDULER" \
    --precision       bf16-mixed \
    --augmentation_preset basic \
    --num_devices     1 \
    --num_workers     8 \
    --experiment      jepa_vit_finetune_bratsmen \
    --wandb_project   3d-brain-ssl \
    --new_version
echo "=== Finetuning complete ===" && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
echo "Checkpoint: $REPO/artifacts/models/finetuning/vit_tiny/$RUN_TAG/vit_tiny/version_0/last.ckpt"