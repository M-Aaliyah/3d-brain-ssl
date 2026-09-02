#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --gres=gpu:1
#SBATCH --exclude=lora
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/supervised/care/nnunet_150epochs_1fold_label_eff/labeleff_train_care_%a.%N.%j.log
#SBATCH --time=15-00:00:00
#SBATCH --job-name=nnunet_care_labeleff
#SBATCH --array=0-2%1

set -eo pipefail

N_VALUES=(1 6 21)
N=${N_VALUES[$SLURM_ARRAY_TASK_ID]}
TRAINER="nnUNetTrainer_150epochs_CARE_LabelEff_${N}"

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env

export MKL_INTERFACE_LAYER=GNU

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
export WANDB_NAME="nnunet_care_150ep_labeleff_n${N}_fold0"
export WANDB_DIR="$REPO/wandb"

DATASET="Dataset002_CAREWholeHeart"
SPLITS_DIR="$nnUNet_preprocessed/$DATASET"
SPLITS_ORIG="$SPLITS_DIR/splits_final.json"
SPLITS_BACKUP="$SPLITS_DIR/splits_final_before_labeleff_${N}.json"
SPLITS_LABELEFF="$SPLITS_DIR/splits_final_labeleff_${N}.json"

mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/supervised/care/nnunet_150epochs_1fold_label_eff"

echo "=== nnUNet 150ep | CARE label efficiency N=${N} ===" && hostname && date
nvidia-smi

ls -lh "$SPLITS_LABELEFF" || {
    echo "ERROR: $SPLITS_LABELEFF not found."
    exit 1
}

cp "$SPLITS_ORIG" "$SPLITS_BACKUP"
cp "$SPLITS_LABELEFF" "$SPLITS_ORIG"

python -c "
import json
s = json.load(open('$SPLITS_ORIG'))
print(f'Active splits: fold 0 train={len(s[0][\"train\"])}, val={len(s[0][\"val\"])}')
"

restore_splits() {
    echo "Restoring splits_final.json..."
    cp "$SPLITS_BACKUP" "$SPLITS_ORIG"
}
trap restore_splits EXIT

nnUNetv2_train 2 3d_fullres 0 -tr "$TRAINER" --npz

echo "=== Done N=${N} ===" && date