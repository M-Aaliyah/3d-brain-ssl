#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=luna
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/voco_unetb/hp_search/hp_search_%A_%a.log
#SBATCH --time=20-00:00:00
#SBATCH --job-name=hp_voco_unetb
#SBATCH --array=0-59%10
# VoCo-UNetB HP search — same grid/protocol as AMAES, VoCo-unet_b-pretrained ckpt.
# Uses hp_search_unetb.py: load_pretrained_weights remaps student.encoder.* ->
# model.encoder.*, transfer_weights copies 39/82, in_conv (1->4ch) re-inits.
# NB: hp_search_unetb.py hardcodes wandb name/tags "unetb" — cosmetic; the
# artifacts/hp_search/voco_unetb/ dir is the real identifier.
# After all tasks finish:
#   python src/finetuning/collect_hp_results.py \
#     --search_dir artifacts/hp_search/voco_unetb/voco_unetb \
#     --output     artifacts/hp_search/voco_unetb/voco_unetb/best_config.json --method voco_unetb
set -eo pipefail
REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
PRETRAINED_CKPT="$REPO/artifacts/models/pretraining/voco/FOMO60k/unet_b/versions/version_0/last.ckpt"
CONFIGS_JSON="$REPO/artifacts/hp_search/hp_configs.json"
RUN_TAG="voco_unetb"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4
if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"
mkdir -p "$WANDB_DIR" \
         "$REPO/slurm_logs/voco_unetb/hp_search" \
         "$REPO/artifacts/hp_search/voco_unetb/$RUN_TAG"
echo "=== VoCo-UNetB HP | array task ${SLURM_ARRAY_TASK_ID}/59 ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi
ls -lh "$PRETRAINED_CKPT" || { echo "ERROR: ckpt not found"; exit 1; }
python "$REPO/src/hp_search/hp_search_unetb.py" \
    --data_dir        "$REPO/data/brats_men_yucca_preprocessed" \
    --save_dir        "$REPO/artifacts/hp_search/voco_unetb/$RUN_TAG" \
    --splits_json     "$REPO/artifacts/splits/brats_men_splits.json" \
    --pretrained_ckpt "$PRETRAINED_CKPT" \
    --configs_json    "$CONFIGS_JSON" \
    --config_idx      "$SLURM_ARRAY_TASK_ID" \
    --model_name      unet_b \
    --patch_size      96 \
    --search_epochs   75 \
    --batch_size      2 \
    --train_batches_per_epoch 250 \
    --precision       bf16-mixed \
    --augmentation_preset basic \
    --num_devices     1 \
    --num_workers     8 \
    --wandb_project   3d-brain-ssl
echo "=== Task ${SLURM_ARRAY_TASK_ID} complete ===" && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1