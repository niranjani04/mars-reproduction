#!/bin/bash
# Fresh-clone check: new clone of upstream at the pinned commit, new env from the lock file
# (uv sync --frozen), one MaRS chest X-ray run (pre-norm cache, seed 0, last layer) into an EMPTY
# output dir so the autoencoder is trained from scratch (no --load_projection reuse), then a
# field-by-field comparison with the existing result. Reuses the existing embedding caches.
#SBATCH --job-name=mars-freshclone
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

set -uo pipefail
REPO=$HOME/mars-repro
ASSETS=$MARS_ASSETS
UV=$HOME/.local/bin/uv
PIN=2a755d1d727ca1028de66c4268594b2fae17adfd
WORK=$ASSETS/scratch/fresh_clone_${SLURM_JOB_ID}
OUTDIR=$REPO/results/fresh_clone
REF=$ASSETS/output/prenorm/vit_s16/chestmnist/mars/test-pneumoniamnist_layer-11_seed-0.json
CAND=$WORK/output/vit_s16/chestmnist/mars/test-pneumoniamnist_layer-11_seed-0.json
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
mkdir -p "$WORK" "$OUTDIR"

echo "== clone"
git clone https://github.com/francescodisalvo05/mars "$WORK/mars" || exit 1
git -C "$WORK/mars" checkout --quiet "$PIN" || exit 1
echo "fresh clone HEAD: $(git -C "$WORK/mars" rev-parse HEAD)"
echo "== tracked-file diff vs the clone used for all results (excluding .venv/.git/caches)"
diff -rq -x .git -x .venv -x __pycache__ -x assets "$REPO/mars" "$WORK/mars" && echo "no differences"

echo "== uv sync --frozen (new .venv inside the fresh clone)"
cd "$WORK/mars"
"$UV" sync --frozen 2>&1 | tee "$OUTDIR/uv_sync_frozen_${SLURM_JOB_ID}.log"

echo "== MaRS chest_cs seed 0 (empty output dir -> AE trained from scratch)"
t0=$(date +%s)
"$UV" run --frozen main.py --cache_path "$ASSETS/embeddings_prenorm" \
  --output_path "$WORK/output" --backbone vit_s16 --method mars --seed 0 --layer -1 \
  --train_dataset chestmnist --test_dataset pneumoniamnist 2>&1 | tee "$OUTDIR/run_${SLURM_JOB_ID}.log"
rc=${PIPESTATUS[0]}
echo "run rc=$rc wall=$(( $(date +%s) - t0 ))s"
[[ $rc -ne 0 || ! -f "$CAND" ]] && { echo "FAILED: no result at $CAND"; exit 1; }
cp "$CAND" "$OUTDIR/mars_chest_cs_seed0_fresh_${SLURM_JOB_ID}.json"

echo "== compare"
"$UV" run --frozen python "$REPO/scripts/compare_results_json.py" --reference "$REF" --candidate "$CAND" \
  --out "$OUTDIR/comparison_${SLURM_JOB_ID}.json" \
  --meta job=$SLURM_JOB_ID host=$(hostname) pin=$PIN wall_s=$(( $(date +%s) - t0 ))
echo "end=$(date -Is)"
