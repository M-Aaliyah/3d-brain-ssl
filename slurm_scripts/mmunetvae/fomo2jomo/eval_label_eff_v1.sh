#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/mmunetvae/fomo2jomo/label_eff_v1/eval_%a.%N.%j.log
#SBATCH --time=1-00:00:00
#SBATCH --job-name=eval_fomo2jomo_v1_labeleff
#SBATCH --array=0-2

set -eo pipefail

N_VALUES=(8 83 330)
N=${N_VALUES[$SLURM_ARRAY_TASK_ID]}

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
RUN_TAG="encoder_only_unfrozen_label_eff_v1_${N}patients"
FINETUNE_CKPT="$REPO/artifacts/models/finetuning/mmunetvae/fomo2jomo/$RUN_TAG/mmunetvae/version_0/last.ckpt"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

mkdir -p "$REPO/slurm_logs/mmunetvae/fomo2jomo/label_eff_v1"

ls -lh "$FINETUNE_CKPT" || { echo "ERROR: checkpoint not found"; exit 1; }

echo "=== FOMO2JOMO v1 evaluation | ${N} patients ===" && hostname && date
nvidia-smi

python "$REPO/src/inference/eval_brats_men_fomo2jomo.py" \
  --data_dir      "/vol/biomedic2/bglocker_studproj/am525/data/brats_men_yucca_preprocessed" \
  --output_dir    "$REPO/artifacts/predictions/fomo2jomo/$RUN_TAG" \
  --results_dir   "$REPO/artifacts/results/fomo2jomo/$RUN_TAG" \
  --splits_json   "$REPO/artifacts/splits/brats_men_splits.json" \
  --finetune_ckpt "$FINETUNE_CKPT" \
  --patch_size    64 \
  --overlap       0.5 \
  --split         test \
  --num_workers   8

echo "=== Evaluation complete | ${N} patients ===" && date