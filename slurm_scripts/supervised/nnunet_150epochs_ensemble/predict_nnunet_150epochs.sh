#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/supervised/18_june/nnunet_inference_150ep.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=nnunet_infer_150ep
# ─────────────────────────────────────────────────────────────────────
# nnUNet inference + postprocessing — 150-epoch trainer.
# Run AFTER all 5 training folds complete.
#
# Submit:  sbatch nnunet_inference_150epochs.sh
# ─────────────────────────────────────────────────────────────────────
set -eo pipefail

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export nnUNet_compile=false
export PYTHONPATH="$REPO/src:$REPO:$PYTHONPATH"
export nnUNet_raw="$REPO/data/nnunet/nnUNet_raw"
export nnUNet_preprocessed="$REPO/data/nnunet/nnUNet_preprocessed"
export nnUNet_results="$REPO/data/nnunet/nnUNet_results"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONFAULTHANDLER=1

TRAINER="nnUNetTrainer_150epochs"
DATASET="Dataset001_BraTSMEN"
CONFIG="3d_fullres"

INPUT_FOLDER="$nnUNet_raw/$DATASET/imagesTs"
OUTPUT_FOLDER="$REPO/data/nnunet/nnunet_predictions_150ep"
OUTPUT_FOLDER_PP="$REPO/data/nnunet/nnunet_predictions_150ep_postprocessed"

CROSSVAL_DIR="$nnUNet_results/$DATASET/${TRAINER}__nnUNetPlans__${CONFIG}/crossval_results_folds_0_1_2_3_4"
POSTPROCESSING_PKL="$CROSSVAL_DIR/postprocessing.pkl"
PLANS_JSON="$CROSSVAL_DIR/plans.json"

mkdir -p "$OUTPUT_FOLDER" "$OUTPUT_FOLDER_PP" \
         "$REPO/slurm_logs/supervised/18_june"

echo "=== nnUNet 150ep inference + postprocessing ==="
hostname && date
nvidia-smi

# ── Step 1: find best ensemble config + generate postprocessing.pkl ──
echo "=== Finding best configuration ==="
nnUNetv2_find_best_configuration $DATASET \
    -c $CONFIG \
    -tr $TRAINER

ls -lh "$POSTPROCESSING_PKL" || { echo "ERROR: postprocessing.pkl not found"; exit 1; }

# ── Step 2: predict on test set (5-fold ensemble) ────────────────────
echo "=== Running inference ==="
nnUNetv2_predict \
    -d $DATASET           \
    -i "$INPUT_FOLDER"    \
    -o "$OUTPUT_FOLDER"   \
    -f 0 1 2 3 4          \
    -tr $TRAINER          \
    -c $CONFIG            \
    -p nnUNetPlans

# ── Step 3: apply postprocessing ─────────────────────────────────────
echo "=== Applying postprocessing ==="
nnUNetv2_apply_postprocessing \
    -i "$OUTPUT_FOLDER"          \
    -o "$OUTPUT_FOLDER_PP"       \
    -pp_pkl_file "$POSTPROCESSING_PKL" \
    -np 8                        \
    -plans_json "$PLANS_JSON"

echo "=== Done ==="
echo "Raw predictions    : $OUTPUT_FOLDER"
echo "Postprocessed      : $OUTPUT_FOLDER_PP"
date