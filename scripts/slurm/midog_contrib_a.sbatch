#!/bin/bash
# PREREGISTRATION Amendment 2, part A (ViT-S/16): std audit on MIDOG, layer sweep L0-10, residual spectrum
# on MIDOG + FNAC2019 (paper Fig. 2 setting). Existing results are skipped by run_grid.sh.
#SBATCH --job-name=midog-contrib-a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%j.log
set -uo pipefail
REPO=$HOME/mars-repro; G=$REPO/scripts/run_grid.sh; UV=$HOME/.local/bin/uv
export MARS_OPENMIBOOD_ROOT=$MARS_ASSETS/OpenMIBOOD/data
B="midog_1b midog_1c midog_2 midog_3 midog_4 midog_5 midog_6a midog_6b midog_7 midog_ccagt midog_fnac2019"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) commit=$(git -C $REPO rev-parse --short HEAD)"
# Exp 2 grid
bash $G --benchmarks "$B" --caches "prenorm postnorm" --methods "mars ae" --seeds "0 1 2" | grep -v "^skip"
bash $G --benchmarks "$B" --caches "prenorm postnorm" --methods "mahalanobis pca_residual knn" --seeds "0" | grep -v "^skip"
bash $G --benchmarks "$B" --caches "prenorm postnorm" --methods "mars ae" --seeds "0 1 2" --out_tag _nostd --extra "--no-normalize" | grep -v "^skip"
bash $G --benchmarks "$B" --caches "prenorm postnorm" --methods "mahalanobis pca_residual knn" --seeds "0" --out_tag _std --extra "--normalize" | grep -v "^skip"
echo "== audit done $(date -Is)"
# Exp 3 on MIDOG/FNAC2019
cd $REPO/mars && "$UV" run python ../scripts/residual_spectrum.py --benchmarks midog_fnac2019 --out_dir $REPO/results/residual_spectrum_midog
echo "== spectrum done $(date -Is)"
# Exp 6 on MIDOG
for L in 10 9 8 7 6 5 4 3 2 1 0; do
  bash $G --benchmarks "$B" --layer $L --caches prenorm --methods "mars ae" --seeds "0 1 2" | grep -v "^skip"
  bash $G --benchmarks "$B" --layer $L --caches postnorm --methods mahalanobis --seeds "0" | grep -v "^skip"
done
echo "end=$(date -Is)"
