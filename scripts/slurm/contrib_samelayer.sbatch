#!/bin/bash
# Experiment 7 (PREREGISTRATION.md, Amendment 3): same-layer MaRS, ViT-S/16, layers 10..0, seeds 0-2.
# Submit from the repo root with MARS_ASSETS exported.
#SBATCH --job-name=mars-samelayer
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log

set -uo pipefail
G=${REPO:-$HOME/mars-repro}/scripts/run_grid.sh
export MAIN=../scripts/main_samelayer.py
export MARS_OPENMIBOOD_ROOT=$MARS_ASSETS/OpenMIBOOD/data
MID="midog_1b midog_1c midog_2 midog_3 midog_4 midog_5 midog_6a midog_6b midog_7 midog_ccagt midog_fnac2019"
echo "start=$(date -Is) commit=$(git -C ${REPO:-$HOME/mars-repro} rev-parse --short HEAD)"
for L in 10 9 8 7 6 5 4 3 2 1 0; do
  bash $G --layer $L --caches prenorm --methods mars --seeds "0 1 2" --out_tag _samelayer \
       --benchmarks "chest_cs derma_semantic $MID" | grep -v "^skip"
done
echo "end=$(date -Is)"
