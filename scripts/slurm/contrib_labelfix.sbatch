#!/bin/bash
# Experiment 1 (PREREGISTRATION.md): label fix on chest X-ray, existing caches only.
#   1. build embeddings_{prenorm,postnorm}_binlabel (symlinked features, binary "any finding" labels)
#   2. MaRS reference, seeds 0-9 (pre-norm, paper protocol)
#   3. MSP/ODIN/ViM, original labels (control) and fixed labels, seeds 0-9 (post-norm, paper protocol)
#   4. Mahalanobis++ with fixed labels: post-norm (paper protocol) + pre-norm and --normalize variants
#SBATCH --job-name=mars-labelfix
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
S10="0 1 2 3 4 5 6 7 8 9"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) commit=$(git -C $REPO rev-parse --short HEAD)"

cd "$REPO/mars"
"$UV" run python ../scripts/make_binlabel_cache.py || { echo "binlabel cache FAILED"; exit 1; }

bash $G --caches prenorm           --methods mars             --benchmarks chest_cs --seeds "$S10"
bash $G --caches postnorm_binlabel --methods "msp odin vim"   --benchmarks chest_cs --seeds "$S10"
bash $G --caches postnorm_binlabel --methods mahalanobis      --benchmarks chest_cs --seeds "0 1 2"
bash $G --caches postnorm          --methods "msp odin vim"   --benchmarks chest_cs --seeds "$S10"
bash $G --caches prenorm_binlabel  --methods mahalanobis      --benchmarks chest_cs --seeds "0"
bash $G --caches "prenorm_binlabel postnorm_binlabel" --methods mahalanobis --benchmarks chest_cs --seeds "0" \
        --out_tag _std --extra "--normalize"
echo "end=$(date -Is)"
