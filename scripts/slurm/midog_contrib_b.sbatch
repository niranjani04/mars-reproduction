#!/bin/bash
# PREREGISTRATION Amendment 2, part B: MIDOG features for vit_b16, dinov3_s16, dinov3_b16 (one at a time),
# then the Exp 2 standardisation grid (which includes the paper-protocol MaRS and Mahalanobis++ runs).
#SBATCH --job-name=midog-contrib-b
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%j.log
set -uo pipefail
ASSETS=$MARS_ASSETS
REPO=$HOME/mars-repro; G=$REPO/scripts/run_grid.sh; UV=$HOME/.local/bin/uv
export MARS_OPENMIBOOD_ROOT=$ASSETS/OpenMIBOOD/data
B="midog_1b midog_1c midog_2 midog_3 midog_4 midog_5 midog_6a midog_6b midog_7 midog_ccagt midog_fnac2019"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) commit=$(git -C $REPO rev-parse --short HEAD)"
for BB in vit_b16 dinov3_s16 dinov3_b16; do
  cd $REPO/mars
  for CACHE in prenorm postnorm; do
    [[ -d $ASSETS/embeddings_${CACHE}/midog/$BB ]] && { echo "skip extract $BB $CACHE"; continue; }
    flag=""; [[ $CACHE == postnorm ]] && flag="--post_norm_last"
    t0=$(date +%s)
    "$UV" run create_db.py --root_path "$ASSETS/data" --cache_path "$ASSETS/embeddings_${CACHE}" --dataset midog --backbone $BB $flag \
      > "$REPO/logs/runs/extract_midog_${BB}_${CACHE}.log" 2>&1
    echo "extract midog $BB $CACHE rc=$? wall=$(( $(date +%s) - t0 ))s"
  done
  bash $G --backbone $BB --benchmarks "$B" --caches "prenorm postnorm" --methods "mars ae" --seeds "0 1 2" | grep -v "^skip"
  bash $G --backbone $BB --benchmarks "$B" --caches "prenorm postnorm" --methods "mahalanobis pca_residual knn" --seeds "0" | grep -v "^skip"
  bash $G --backbone $BB --benchmarks "$B" --caches "prenorm postnorm" --methods "mars ae" --seeds "0 1 2" --out_tag _nostd --extra "--no-normalize" | grep -v "^skip"
  bash $G --backbone $BB --benchmarks "$B" --caches "prenorm postnorm" --methods "mahalanobis pca_residual knn" --seeds "0" --out_tag _std --extra "--normalize" | grep -v "^skip"
  echo "== $BB done $(date -Is)"
done
echo "end=$(date -Is)"
