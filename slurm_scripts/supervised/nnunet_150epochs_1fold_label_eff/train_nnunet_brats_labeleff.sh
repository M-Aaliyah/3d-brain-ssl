#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/supervised/nnunet_150epochs_1fold_label_eff/train_%a.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=nnunet_150epochs_1fold_label_eff
#SBATCH --array=0-2%1
# ─────────────────────────────────────────────────────────────────────
# nnUNet label efficiency training — 150 epochs, fold 0 only.
# Runs N=8, N=83, N=330 sequentially (%1 prevents race on splits_final.json).
#
# BEFORE SUBMITTING:
#   1. Splits already generated:
#        splits_final_labeleff_8.json
#        splits_final_labeleff_83.json
#        splits_final_labeleff_330.json
#
#   2. Install trainers if not already done:
#        cp src/supervised/nnunet_all_trainers.py \
#           $(python -c "import nnunetv2, os; print(os.path.join(
#               os.path.dirname(nnunetv2.__file__),
#               'training/nnUNetTrainer/variants/training_length/'))")
#
# Submit:
#   TRAIN_JID=$(sbatch slurm/train_nnunet_150ep_labeleff.sh | awk '{print $4}')
#   sbatch --dependency=afterok:$TRAIN_JID slurm/infer_nnunet_150ep_labeleff.sh
# ─────────────────────────────────────────────────────────────────────
set -eo pipefail

N_VALUES=(8 83 330)
N=${N_VALUES[$SLURM_ARRAY_TASK_ID]}
TRAINER="nnUNetTrainer_150epochs_LabelEff_${N}"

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

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export nnUNet_wandb_enabled=1
export nnUNet_wandb_project=3d-brain-ssl
export nnUNet_wandb_mode=online
export WANDB_NAME="nnunet_150ep_labeleff_n${N}_fold0"
export WANDB_DIR="$REPO/wandb"

SPLITS_DIR="$nnUNet_preprocessed/Dataset001_BraTSMEN"
SPLITS_ORIG="$SPLITS_DIR/splits_final.json"
SPLITS_BACKUP="$SPLITS_DIR/splits_final_before_labeleff_${N}.json"
SPLITS_LABELEFF="$SPLITS_DIR/splits_final_labeleff_${N}.json"

mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/supervised/nnunet_labeleff"

echo "=== nnUNet 150ep | label efficiency N=${N} | fold 0 ===" && hostname && date
nvidia-smi

# Verify the label efficiency splits file exists
ls -lh "$SPLITS_LABELEFF" || {
    echo "ERROR: $SPLITS_LABELEFF not found."
    echo "Run: python src/data/brats_men/create_nnunet_full_splits.py --splits_json artifacts/splits/brats_men_label_efficiency_splits/brats_men_splits_${N}.json --output $SPLITS_LABELEFF"
    exit 1
}

# Back up current splits_final.json and swap in label efficiency splits
cp "$SPLITS_ORIG" "$SPLITS_BACKUP"
echo "Backed up splits_final.json -> $SPLITS_BACKUP"

cp "$SPLITS_LABELEFF" "$SPLITS_ORIG"
echo "Swapped in label efficiency splits for N=${N}"

# Verify
python -c "
import json
s = json.load(open('$SPLITS_ORIG'))
print(f'Active splits_final.json: fold 0 train={len(s[0][\"train\"])}, val={len(s[0][\"val\"])}')
"

# Restore original splits on exit (even if training crashes)
restore_splits() {
    echo "Restoring splits_final.json..."
    cp "$SPLITS_BACKUP" "$SPLITS_ORIG"
    echo "Restored."
}
trap restore_splits EXIT

echo "=== Starting training N=${N} ==="
nnUNetv2_train 1 3d_fullres 0 \
    -tr "$TRAINER" \
    --npz

echo "=== Done N=${N} ===" && date