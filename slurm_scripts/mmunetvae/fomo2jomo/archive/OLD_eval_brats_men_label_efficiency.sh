#!/bin/bash
#SBATCH --partition=gpus
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/fomo2jomo/label_efficiency/eval_bratsmen_fomo2jomo_330patients.%N.%j.log
#SBATCH --time=20-00:00:00
#SBATCH --job-name=eval_fomo2jomo_330patients
set -eo pipefail
REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
N_PATIENTS="330"   # <-- CHANGE THIS (8, 83, 330)
RUN_TAG="encoder_only_label_eff_${N_PATIENTS}patients"
FINETUNE_CKPT="/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/artifacts/models/finetuning/fomo2jomo/encoder_only_unfrozen_label_eff_330patients/mmunetvae/version_0/last.ckpt" # CHANGE THIS to the path of the finetuned checkpoint for the corresponding number of patients
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$REPO/slurm_logs/fomo2jomo/label_efficiency"
ls -lh "$FINETUNE_CKPT" || { echo "ERROR: checkpoint not found at $FINETUNE_CKPT"; exit 1; }
echo "=== FOMO2JOMO evaluation | ${N_PATIENTS} patients ===" && hostname && date
nvidia-smi
python "$REPO/src/inference/eval_brats_men_fomo2jomo.py" \
--data_dir      "$REPO/data/brats_men_yucca_preprocessed"                          \
--output_dir    "$REPO/artifacts/predictions/fomo2jomo/$RUN_TAG"                   \
--results_dir   "$REPO/artifacts/results/fomo2jomo/$RUN_TAG"                       \
--splits_json   "$REPO/artifacts/splits/brats_men_splits.json"                     \
--finetune_ckpt "$FINETUNE_CKPT"                                                   \
--patch_size    64                                                                  \
--overlap       0.5                                                                 \
--split         test                                                                \
--num_workers   8
echo "=== Evaluation complete ===" && date