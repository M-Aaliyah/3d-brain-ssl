#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/mmunetvae/fomo2jomo/label_eff_v1/finetune_%a.%N.%j.log
#SBATCH --time=10-00:00:00
#SBATCH --job-name=fomo2jomo_v1_labeleff
#SBATCH --array=0-2

set -eo pipefail

N_VALUES=(8 83 330)
N=${N_VALUES[$SLURM_ARRAY_TASK_ID]}

REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
PRETRAINED_CKPT="$REPO/artifacts/models/pretraining/fomo2jomo/FOMO60k/mmunetvae/versions/version_1/last.ckpt"
RUN_TAG="encoder_only_unfrozen_label_eff_v1_${N}patients"

BEST_LR="2e-4"
BEST_WD="1e-5"
BEST_LOSS_FN="dice_focal"
BEST_SCHEDULER="warmup_cosine"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4

if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"

mkdir -p "$WANDB_DIR" "$REPO/slurm_logs/mmunetvae/fomo2jomo/label_eff_v1"

echo "=== FOMO2JOMO v1 finetuning | ${N} patients ===" && hostname && date
nvidia-smi

ls -lh "$PRETRAINED_CKPT" || { echo "ERROR: pretrained ckpt not found"; exit 1; }

python "$REPO/src/finetuning/finetune_fomo2jomo.py" \
  --data_dir        "/vol/biomedic2/bglocker_studproj/am525/data/brats_men_yucca_preprocessed" \
  --save_dir        "$REPO/artifacts/models/finetuning/mmunetvae/fomo2jomo/$RUN_TAG" \
  --splits_json     "$REPO/artifacts/splits/brats_men_label_efficiency_splits/brats_men_splits_${N}.json" \
  --pretrained_ckpt "$PRETRAINED_CKPT" \
  --model_name      mmunetvae \
  --patch_size      64 \
  --epochs          150 \
  --batch_size      2 \
  --train_batches_per_epoch 250 \
  --learning_rate   "$BEST_LR" \
  --weight_decay    "$BEST_WD" \
  --loss_fn         "$BEST_LOSS_FN" \
  --lr_scheduler    "$BEST_SCHEDULER" \
  --precision       bf16-mixed \
  --augmentation_preset none \
  --num_devices     1 \
  --num_workers     8 \
  --experiment      "fomo2jomo_v1_label_eff_${N}patients" \
  --wandb_project   3d-brain-ssl \
  --new_version

echo "=== Finetuning complete | ${N} patients ===" && date