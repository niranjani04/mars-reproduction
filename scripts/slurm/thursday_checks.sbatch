#!/bin/bash
# Pre-Thursday checks, all on existing caches (no extraction):
#   1. MaRS (pre-norm) and AE (post-norm) on dermatoscopy, seeds 0-9 (0-2 already exist and are skipped)
#   2. 3-seed-subset analysis against the paper value
#   3. ChestMNIST label characterisation
#   4. regenerate results tables (main table stays at seeds 0-2)
#SBATCH --job-name=mars-checks
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

set -uo pipefail
REPO=$HOME/mars-repro
UV=$HOME/.local/bin/uv
G=$REPO/scripts/run_grid.sh
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"

bash $G --caches prenorm  --methods mars --benchmarks derma_semantic --seeds "0 1 2 3 4 5 6 7 8 9"
bash $G --caches postnorm --methods ae   --benchmarks derma_semantic --seeds "0 1 2 3 4 5 6 7 8 9"

cd "$REPO/mars"
"$UV" run python ../scripts/seed_analysis.py --methods mars ae --benchmark derma_semantic
"$UV" run python ../scripts/chest_label_check.py
"$UV" run python ../scripts/collect_results.py

echo "end=$(date -Is)"
