#!/bin/bash
# MIDOG benchmark (paper Table 1, columns MIDOG cs / near / far), paper protocol:
# ViT-S/16, last layer; MaRS on pre-norm, the 8 baselines on post-norm; seeds 0-2; 11 OOD splits.
# Needs the data prepared by midog_prepare.sbatch.
#SBATCH --job-name=midog-run
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.log
set -uo pipefail
ASSETS=$MARS_ASSETS
REPO=$HOME/mars-repro
UV=$HOME/.local/bin/uv
export MARS_OPENMIBOOD_ROOT=$ASSETS/OpenMIBOOD/data
BB=vit_s16
SPLITS="1b 1c 2 3 4 5 6a 6b 7 ccagt fnac2019"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) commit=$(git -C $REPO rev-parse --short HEAD)"
cd "$REPO/mars"
for CACHE in prenorm postnorm; do
  if [[ -d $ASSETS/embeddings_${CACHE}/midog/$BB ]]; then echo "skip extract $CACHE (exists)"; continue; fi
  flag=""; [[ $CACHE == postnorm ]] && flag="--post_norm_last"
  t0=$(date +%s)
  "$UV" run create_db.py --root_path "$ASSETS/data" --cache_path "$ASSETS/embeddings_${CACHE}" --dataset midog --backbone $BB $flag \
    > "$REPO/logs/runs/extract_midog_${CACHE}.log" 2>&1
  echo "extract midog $CACHE rc=$? wall=$(( $(date +%s) - t0 ))s"
done
FAILED=0
run () {  # cache method seed split
  local res="$ASSETS/output/$1/$BB/midog/$2/test-test_midog_$4_layer-11_seed-$3.json"
  [[ -f $res ]] && return 0
  local tag="$1_${BB}_$2_midog_$4_s$3"; t0=$(date +%s)
  "$UV" run main.py --cache_path "$ASSETS/embeddings_$1" --output_path "$ASSETS/output/$1" --backbone $BB \
    --method $2 --seed $3 --layer -1 --train_dataset midog --test_dataset midog --midog_test_split test_midog_$4 \
    > "$REPO/logs/runs/$tag.log" 2>&1
  local rc=$?; echo "run $tag rc=$rc wall=$(( $(date +%s) - t0 ))s"; [[ $rc -ne 0 ]] && FAILED=$((FAILED+1))
}
for seed in 0 1 2; do for split in $SPLITS; do
  run prenorm mars $seed $split
  for m in ae mahalanobis knn pca_residual ocsvm msp odin vim; do run postnorm $m $seed $split; done
done; done
echo "failed runs: $FAILED end=$(date -Is)"
