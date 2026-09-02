#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/supervised/bratsmen/nnunet150epochs_fold0/infer_bestckpt_%a.%N.%j.log
#SBATCH --time=2-00:00:00
#SBATCH --job-name=nnunet_brats_bestckpt
#SBATCH --array=0-3

set -eo pipefail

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

DATASET="Dataset001_BraTSMEN"
CONFIG="3d_fullres"

# Select experiment from SLURM array index
# 0 = full data
# 1 = 330 patients
# 2 = 83 patients
# 3 = 8 patients

case "$SLURM_ARRAY_TASK_ID" in
    0)
        TAG="full"
        TRAINER="nnUNetTrainer_150epochs_SingleFold"
        ;;
    1)
        TAG="330"
        TRAINER="nnUNetTrainer_150epochs_LabelEff_330"
        ;;
    2)
        TAG="83"
        TRAINER="nnUNetTrainer_150epochs_LabelEff_83"
        ;;
    3)
        TAG="8"
        TRAINER="nnUNetTrainer_150epochs_LabelEff_8"
        ;;
    *)
        echo "ERROR: invalid array index $SLURM_ARRAY_TASK_ID"
        exit 1
        ;;
esac

PREDS="$REPO/data/nnunet/nnunet_predictions_150ep_bestckpt_${TAG}"

mkdir -p \
    "$PREDS" \
    "$REPO/slurm_logs/supervised/bratsmen/nnunet150epochs_fold0"

CKPT="$nnUNet_results/$DATASET/${TRAINER}__nnUNetPlans__${CONFIG}/fold_0/checkpoint_best.pth"

echo "============================================================"
echo "BraTS nnU-Net evaluation"
echo "Tag:       $TAG"
echo "Trainer:   $TRAINER"
echo "Checkpoint: checkpoint_best.pth"
echo "============================================================"

hostname
date
nvidia-smi

ls -lh "$CKPT" || {
    echo "ERROR: checkpoint not found: $CKPT"
    exit 1
}

echo "=== Predicting ==="

nnUNetv2_predict \
    -d 1 \
    -i "$nnUNet_raw/$DATASET/imagesTs" \
    -o "$PREDS" \
    -f 0 \
    -tr "$TRAINER" \
    -c "$CONFIG" \
    -p nnUNetPlans \
    -chk checkpoint_best.pth

echo "=== nnU-Net folder evaluation ==="

nnUNetv2_evaluate_folder \
    "$nnUNet_raw/$DATASET/labelsTs" \
    "$PREDS" \
    -djfile "$nnUNet_raw/$DATASET/dataset.json" \
    -pfile "$nnUNet_preprocessed/$DATASET/nnUNetPlans.json"

echo "============================================================"
echo "Done: $TAG"
echo "Predictions: $PREDS"
echo "nnU-Net summary: $PREDS/summary.json"
echo "============================================================"

date