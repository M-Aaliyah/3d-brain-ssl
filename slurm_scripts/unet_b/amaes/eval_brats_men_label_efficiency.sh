#!/bin/bash
#SBATCH --partition=gpus
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/amaes/encoder_only_unfrozen_label_eff/eval_bratsmen_amaes_330patients.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=eval_amaes_330patients
set -eo pipefail
REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
N_PATIENTS="330" # <-- CHANGE THIS (8, 83, 330)
RUN_TAG="encoder_only_unfrozen_label_eff_${N_PATIENTS}patients"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$REPO/slurm_logs/amaes/encoder_only_unfrozen_label_eff"
FINETUNE_CKPT="/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/artifacts/models/finetuning/amaes/encoder_only_unfrozen_label_eff_330patients/unet_b/version_0/last.ckpt" # CHANGE THIS to match the number of patients (8, 83, 330)
DATA_DIR="$REPO/data/brats_men_yucca_preprocessed"
PRED_DIR="$REPO/artifacts/predictions/amaes/$RUN_TAG"
RESULTS_DIR="$REPO/artifacts/results/amaes/$RUN_TAG"
mkdir -p "$PRED_DIR" "$RESULTS_DIR"
echo "=== AMAES evaluation | ${N_PATIENTS} patients ==="
hostname && date
nvidia-smi
ls -lh "$FINETUNE_CKPT" || { echo "ERROR: checkpoint not found at $FINETUNE_CKPT"; exit 1; }
python "$REPO/src/inference/eval_brats_men_amaes.py" \
--ckpt_path    "$FINETUNE_CKPT" \
--splits_json  "$REPO/artifacts/splits/brats_men_splits.json" \
--data_dir     "$DATA_DIR" \
--output_dir   "$PRED_DIR" \
--results_dir  "$RESULTS_DIR" \
--patch_size   96 \
--split        test
echo "=== Evaluation complete ==="
date
echo "Results: $RESULTS_DIR/brats_men_summary.csv"