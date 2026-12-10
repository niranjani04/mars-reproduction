#!/bin/bash
# Extract a single (dataset, cache) for one backbone, alone on the GPU.
# Used when a parallel extraction in extract_all.sbatch ran out of GPU memory (dinov3_b16 chest pre-norm, 10 Dec).
# Submit with: sbatch --export=ALL,BACKBONE=dinov3_b16,DS=chestmnist,CACHE=prenorm extract_one.sbatch
#SBATCH --job-name=mars-extract1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.log
set -uo pipefail
ASSETS=$MARS_ASSETS
REPO=$HOME/mars-repro
UV=$HOME/.local/bin/uv
: "${BACKBONE:?}" "${DS:?}" "${CACHE:?}"
flag=""; [[ "$CACHE" == "postnorm" ]] && flag="--post_norm_last"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) backbone=$BACKBONE ds=$DS cache=$CACHE"
cd "$REPO/mars"
t0=$(date +%s)
"$UV" run create_db.py --root_path "$ASSETS/data" --cache_path "$ASSETS/embeddings_${CACHE}" \
    --dataset "$DS" --backbone "$BACKBONE" $flag
rc=$?; t1=$(date +%s)
bytes=$(du -sb "$ASSETS/embeddings_${CACHE}/$DS/$BACKBONE" 2>/dev/null | cut -f1)
printf '{"dataset":"%s","backbone":"%s","cache":"%s","exit_code":%d,"wall_seconds":%d,"bytes":%s,"job":"%s","node":"%s","start":%d,"end":%d,"log":"%s"}\n' \
  "$DS" "$BACKBONE" "$CACHE" "$rc" "$((t1-t0))" "${bytes:-null}" "$SLURM_JOB_ID" "$(hostname)" "$t0" "$t1" \
  "$REPO/logs/mars-extract1_${SLURM_JOB_ID}.log" > "$REPO/results/extraction/${DS}_${BACKBONE}_${CACHE}.json"
echo "done $DS $CACHE rc=$rc wall=$((t1-t0))s bytes=${bytes:-?} end=$(date -Is)"
exit $rc
