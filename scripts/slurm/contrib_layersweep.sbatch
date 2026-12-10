#!/bin/bash
# Experiment 6 (PREREGISTRATION.md, Amendment 1): input-layer sweep, ViT-S/16, both benchmarks.
# MaRS and AE (pre-norm, default standardisation) seeds 0-2; Mahalanobis++ (post-norm) once. Layer 11 = existing runs.
#SBATCH --job-name=mars-layers
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.log
set -uo pipefail
REPO=$HOME/mars-repro
G=$REPO/scripts/run_grid.sh
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) commit=$(git -C $REPO rev-parse --short HEAD)"
for L in 11 10 9 8 7 6 5 4 3 2 1 0; do
  bash $G --layer $L --caches prenorm  --methods "mars ae"     --seeds "0 1 2"
  bash $G --layer $L --caches postnorm --methods mahalanobis   --seeds "0"
done
echo "end=$(date -Is)"
