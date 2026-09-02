#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=luna
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/vit_tiny/scratch_label_eff/train_bratsmen_scratch_8patients.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=scratch_vit_8patients
# vit_tiny label-efficiency training FROM SCRATCH (no FOMO60k pretraining) on
# BraTS-MEN with a limited number of labelled patients (8, 83, or 330).
set -eo pipefail
REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
N_PATIENTS="8" # <-- CHANGE THIS (8, 83, 330)
RUN_TAG="scratch_label_eff_${N_PATIENTS}patients"
# Also change the SBATCH --output filename above to match N_PATIENTS.
# ===================== scratch vit_tiny best config (from HP search) =====================
BEST_LR="3e-5"
BEST_WD="3e-5"
BEST_LOSS_FN="ce"
BEST_SCHEDULER="cosine"
# =============================================================================================
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4
if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"
mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/vit_tiny/scratch_label_eff"
echo "=== vit_tiny trained FROM SCRATCH on BraTS-MEN | ${N_PATIENTS} patients ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi
python "$REPO/src/finetuning/finetune_vit.py" \
    --data_dir        "$REPO/data/brats_men_yucca_preprocessed" \
    --save_dir        "$REPO/artifacts/models/finetuning/vit_tiny/$RUN_TAG" \
    --splits_json     "$REPO/artifacts/splits/brats_men_label_efficiency_splits/brats_men_splits_${N_PATIENTS}.json" \
    --method          scratch_vit \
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
    --experiment      "scratch_vit_label_eff_${N_PATIENTS}patients" \
    --wandb_project   3d-brain-ssl \
    --new_version
echo "=== Scratch training complete ===" && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
echo "Checkpoint: $REPO/artifacts/models/finetuning/vit_tiny/$RUN_TAG/vit_tiny/version_0/last.ckpt"