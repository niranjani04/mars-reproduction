#!/bin/bash
# Experiment 2 (PREREGISTRATION.md): normalisation fairness audit, existing caches only.
# {mars, ae, mahalanobis, pca_residual, knn} x {prenorm, postnorm} x {default --normalize, flipped} x {chest, derma}.
# Seeds 0-2 for mars/ae (seed-dependent), seed 0 for the deterministic methods. Existing results are skipped.
# Flipped runs write to output/<cache>_nostd (mars/ae, --no-normalize) or output/<cache>_std (baselines, --normalize).
#SBATCH --job-name=mars-normaudit
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.log

set -uo pipefail
REPO=$HOME/mars-repro
G=$REPO/scripts/run_grid.sh
BB=${BACKBONE:-vit_s16}   # added 11 Dec: same audit for other backbones (exploratory, not pre-registered)
echo "host=$(hostname) job=$SLURM_JOB_ID backbone=$BB start=$(date -Is) commit=$(git -C $REPO rev-parse --short HEAD)"

bash $G --backbone $BB --caches "prenorm postnorm" --methods "mars ae" --seeds "0 1 2"
bash $G --backbone $BB --caches "prenorm postnorm" --methods "mahalanobis pca_residual knn" --seeds "0"
bash $G --backbone $BB --caches "prenorm postnorm" --methods "mars ae" --seeds "0 1 2" --out_tag _nostd --extra "--no-normalize"
bash $G --backbone $BB --caches "prenorm postnorm" --methods "mahalanobis pca_residual knn" --seeds "0" --out_tag _std --extra "--normalize"
echo "end=$(date -Is)"
