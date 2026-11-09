#!/bin/bash
# Step 4: reproduce the two benchmarks with the README's cache convention:
# MaRS on the pre-norm cache, baselines on the post-norm cache, seeds 0 1 2, last layer.
# Order follows the plan; the second baseline tier runs only after the first finishes.
#SBATCH --job-name=mars-bench
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%j.log

set -uo pipefail
G=$HOME/mars-repro/scripts/run_grid.sh
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"

bash $G --caches prenorm  --methods "mars"
bash $G --caches postnorm --methods "ae mahalanobis knn vim"
bash $G --caches postnorm --methods "pca_residual msp odin ocsvm"

echo "end=$(date -Is)"
