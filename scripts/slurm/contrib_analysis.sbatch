#!/bin/bash
# After Experiments 1 and 2: residual-space analysis (Experiment 3), then all contribution tables/verdicts/figures
# (Experiments 1-5, whatever is on disk), then the reproduction tables. Re-run any time; it only reads results.
#SBATCH --job-name=mars-analysis
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

set -uo pipefail
REPO=$HOME/mars-repro
UV=$HOME/.local/bin/uv
SKIP_SPECTRUM=${SKIP_SPECTRUM:-0}
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) commit=$(git -C $REPO rev-parse --short HEAD)"
cd "$REPO/mars"
[[ "$SKIP_SPECTRUM" == "1" ]] || "$UV" run python ../scripts/residual_spectrum.py
"$UV" run python ../scripts/collect_results.py
"$UV" run --with matplotlib python ../scripts/contribution_analysis.py
"$UV" run --with reportlab --with matplotlib python ../report/build_full_report.py
echo "end=$(date -Is)"
