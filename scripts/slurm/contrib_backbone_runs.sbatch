#!/bin/bash
# Experiment 5 (PREREGISTRATION.md): MaRS (pre-norm) vs Mahalanobis++ (post-norm), seeds 0-2, both benchmarks,
# for $BACKBONE, after its caches are extracted. Also Mahalanobis++ with the fixed chest labels.
# Submit with: sbatch --dependency=afterok:<extract job> --export=ALL,BACKBONE=vit_b16 contrib_backbone_runs.sbatch
#SBATCH --job-name=mars-bbruns
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log

set -uo pipefail
REPO=$HOME/mars-repro
UV=$HOME/.local/bin/uv
G=$REPO/scripts/run_grid.sh
: "${BACKBONE:?set BACKBONE}"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) backbone=$BACKBONE"

bash $G --backbone "$BACKBONE" --caches prenorm  --methods mars        --seeds "0 1 2"
bash $G --backbone "$BACKBONE" --caches postnorm --methods mahalanobis --seeds "0 1 2"
cd "$REPO/mars"
"$UV" run python ../scripts/make_binlabel_cache.py --backbone "$BACKBONE" --caches postnorm \
  --out "$REPO/results/label_fix/binlabel_cache_${BACKBONE}.json" && \
bash $G --backbone "$BACKBONE" --caches postnorm_binlabel --methods mahalanobis --benchmarks chest_cs --seeds "0 1 2"
echo "end=$(date -Is)"
