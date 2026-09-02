#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=luna
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/mmunetvae/scratch_label_eff/eval_bratsmen_scratch_8patients.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=eval_scratch_mmunetvae_8patients
set -eo pipefail
REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
N_PATIENTS="8" # <-- CHANGE THIS (8, 83, 330)
RUN_TAG="scratch_label_eff_${N_PATIENTS}patients"
FINETUNE_CKPT="$REPO/artifacts/models/finetuning/mmunetvae/$RUN_TAG/mmunetvae/version_0/last.ckpt"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$REPO/slurm_logs/mmunetvae/scratch_label_eff"
PRED_DIR="$REPO/artifacts/predictions/mmunetvae/$RUN_TAG"
RESULTS_DIR="$REPO/artifacts/results/mmunetvae/$RUN_TAG"
mkdir -p "$PRED_DIR" "$RESULTS_DIR"
echo "=== mmunetvae scratch evaluation on BraTS-MEN | ${N_PATIENTS} patients ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi
ls -lh "$FINETUNE_CKPT" || { echo "ERROR: checkpoint not found"; exit 1; }
python "$REPO/src/inference/eval_brats_men_fomo2jomo.py" \
    --data_dir      "$REPO/data/brats_men_yucca_preprocessed" \
    --output_dir    "$PRED_DIR" \
    --results_dir   "$RESULTS_DIR" \
    --splits_json   "$REPO/artifacts/splits/brats_men_splits.json" \
    --finetune_ckpt "$FINETUNE_CKPT" \
    --patch_size    64 \
    --split         test \
    --num_workers   8
echo "=== Evaluation complete ===" && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
echo "Results: $RESULTS_DIR/brats_men_summary.csv"