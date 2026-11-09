#!/bin/bash
# Step 3: cache vit_s16 embeddings for chestmnist, pneumoniamnist, dermamnist, pre- and post-norm,
# with upstream create_db.py exactly as in the README (only paths differ).
# Gate: if the throughput measured in Step 2 extrapolates to > 2 h for all six caches run
# one after another, stop without extracting and leave a note asking for a go-ahead.
# Three lanes run concurrently on the one GPU: chest pre-norm | chest post-norm | the four small ones.
#SBATCH --job-name=mars-extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log

set -uo pipefail
ASSETS=$MARS_ASSETS
REPO=$HOME/mars-repro
UV=$HOME/.local/bin/uv
BACKBONE=${BACKBONE:-vit_s16}
FORCE=${FORCE:-0}   # FORCE=1 skips the 2 h gate (only after an explicit go-ahead)
REC_DIR=$REPO/results/extraction
mkdir -p "$REC_DIR"

echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) backbone=$BACKBONE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$REPO/mars"

# ---- gate -------------------------------------------------------------------
GATE=$("$UV" run python - "$REPO" <<'PY'
import json, sys
repo = sys.argv[1]
tp = json.load(open(f"{repo}/results/throughput/chestmnist_vit_s16_n4096.json"))
dl = json.load(open(f"{repo}/results/throughput/download_medmnist.json"))
total_imgs = sum(sum(r["split_counts"].values()) for r in dl)
est = 2 * total_imgs / tp["images_per_second"]   # two caches, sequential
print(f"{est:.0f} {tp['images_per_second']:.1f} {total_imgs}")
PY
)
read -r EST_S RATE TOTAL <<<"$GATE"
echo "gate: rate=${RATE} img/s, images per cache=${TOTAL}, sequential estimate for 6 caches=${EST_S}s"
if [[ "$FORCE" != "1" && "$EST_S" -gt 7200 ]]; then
  echo "STOP: estimate ${EST_S}s exceeds 2 h. Waiting for user go-ahead (resubmit with FORCE=1)." \
    | tee "$REC_DIR/GATE_STOPPED_${SLURM_JOB_ID}.txt"
  exit 3
fi

# ---- one extraction, recorded to JSON ---------------------------------------
extract () {  # $1 dataset, $2 cache (prenorm|postnorm)
  local ds=$1 cache=$2 flag=""
  [[ "$cache" == "postnorm" ]] && flag="--post_norm_last"
  local out="$ASSETS/embeddings_${cache}"
  local log="$REPO/logs/extract_${ds}_${BACKBONE}_${cache}_${SLURM_JOB_ID}.log"
  local t0=$(date +%s)
  "$UV" run create_db.py --root_path "$ASSETS/data" --cache_path "$out" \
      --dataset "$ds" --backbone "$BACKBONE" $flag > "$log" 2>&1
  local rc=$?
  local t1=$(date +%s)
  local bytes=$(du -sb "$out/$ds/$BACKBONE" 2>/dev/null | cut -f1)
  printf '{"dataset":"%s","backbone":"%s","cache":"%s","exit_code":%d,"wall_seconds":%d,"bytes":%s,"job":"%s","node":"%s","start":%d,"end":%d,"log":"%s"}\n' \
    "$ds" "$BACKBONE" "$cache" "$rc" "$((t1-t0))" "${bytes:-null}" "$SLURM_JOB_ID" "$(hostname)" "$t0" "$t1" "$log" \
    > "$REC_DIR/${ds}_${BACKBONE}_${cache}.json"
  echo "done $ds $cache rc=$rc wall=$((t1-t0))s bytes=${bytes:-?}"
  return $rc
}

( extract chestmnist prenorm ) & P1=$!
( extract chestmnist postnorm ) & P2=$!
( extract pneumoniamnist prenorm && extract dermamnist prenorm && \
  extract pneumoniamnist postnorm && extract dermamnist postnorm ) & P3=$!

FAIL=0
for p in $P1 $P2 $P3; do wait $p || FAIL=1; done
echo "end=$(date -Is) fail=$FAIL"
exit $FAIL
