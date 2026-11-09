#!/bin/bash
# Step 2: download the three 224px MedMNIST datasets, then measure vit_s16 extraction
# throughput on the first 4096 chestmnist train images (upstream code path, upstream defaults).
#SBATCH --job-name=mars-prep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.log

set -euo pipefail
ASSETS=$MARS_ASSETS
REPO=$HOME/mars-repro
UV=$HOME/.local/bin/uv

echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$REPO/mars"

"$UV" run python ../scripts/download_medmnist.py \
  --root_path "$ASSETS/data" --out_json "$REPO/results/throughput/download_medmnist.json"

"$UV" run python ../scripts/throughput_check.py \
  --root_path "$ASSETS/data" --scratch_cache "$ASSETS/scratch/throughput_chest_vit_s16" \
  --out_json "$REPO/results/throughput/chestmnist_vit_s16_n4096.json" \
  --dataset chestmnist --backbone vit_s16 --n 4096

echo "end=$(date -Is)"
