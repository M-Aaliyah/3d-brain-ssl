#!/bin/bash
#SBATCH --partition=gpus48
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=luna
#SBATCH --output=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl/slurm_logs/mmunetvae/from_scratch_brats_men/hp_search/hp_%A_%a.log
#SBATCH --time=20-00:00:00
#SBATCH --job-name=hp_scratch_mmunetvae
#SBATCH --array=0-59%10
# From-scratch (random init) HP search — mmunetvae on BraTS-MEN. NO --pretrained_ckpt.
# One sweep per ARCHITECTURE; winner = the single from-scratch baseline for the
# mmunetvae/FOMO2JOMO comparison. Patch 64 / aug none, matching the pretrained
# FOMO2JOMO sweep. Uses the CNN grid (hp_configs.json) — mmunetvae is a CNN
# architecture, not ViT.
# --batch_size 2: matches FOMO2JOMO's FINETUNING batch (not its pretraining
# batch of 4). Finetuning uses an identical downstream BraTS-MEN protocol
# across all methods, pretrained or scratch, so batch is held at 2 there.
# After all tasks finish:
#   python src/hp_search/collect_hp_results.py \
#     --search_dir artifacts/hp_search/mmunetvae/from_scratch_brats_men \
#     --output     artifacts/hp_search/mmunetvae/from_scratch_brats_men/best_config.json --method scratch_mmunetvae
set -eo pipefail
REPO=/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl
CONDA_ROOT=/vol/bitbucket/am525/miniconda3
ENV_NAME=3d-brain-ssl-env
CONFIGS_JSON="$REPO/artifacts/hp_search/hp_configs.json"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4
if [[ -f "$HOME/.wandb_env" ]]; then source "$HOME/.wandb_env"; fi
export WANDB_DIR="$REPO/wandb"
mkdir -p "$WANDB_DIR" \
         "$REPO/slurm_logs/mmunetvae/from_scratch_brats_men/hp_search" \
         "$REPO/artifacts/hp_search/mmunetvae/from_scratch_brats_men"
echo "=== scratch mmunetvae HP on BraTS-MEN | array task ${SLURM_ARRAY_TASK_ID}/59 ==="
hostname && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1
nvidia-smi
python "$REPO/src/hp_search/hp_search_fomo2jomo.py" \
    --data_dir        "$REPO/data/brats_men_yucca_preprocessed" \
    --save_dir        "$REPO/artifacts/hp_search/mmunetvae/from_scratch_brats_men" \
    --splits_json     "$REPO/artifacts/splits/brats_men_splits.json" \
    --configs_json    "$CONFIGS_JSON" \
    --config_idx      "$SLURM_ARRAY_TASK_ID" \
    --model_name      mmunetvae \
    --patch_size      64 \
    --search_epochs   75 \
    --batch_size      2 \
    --train_batches_per_epoch 250 \
    --precision       bf16-mixed \
    --augmentation_preset none \
    --num_devices     1 \
    --num_workers     8 \
    --wandb_project   3d-brain-ssl
echo "=== Task ${SLURM_ARRAY_TASK_ID} complete ===" && printf '%(%Y-%m-%d %H:%M:%S)T\n' -1