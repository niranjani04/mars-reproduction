#!/bin/bash
# Run upstream main.py over a grid of (cache, method, benchmark, seed) at one layer.
# Outputs go to $ASSETS/output/<cache>/... so pre- and post-norm runs never share a
# result file or an AE checkpoint (upstream paths encode neither the cache nor --normalize).
# Skips any run whose result JSON already exists, so the grid can be resumed.
#
# MIDOG: benchmark names midog_<split> (e.g. midog_1b, midog_fnac2019); set MARS_OPENMIBOOD_ROOT.
# Usage: run_grid.sh --caches "prenorm" --methods "mars" [--benchmarks "chest_cs derma_semantic"]
#                    [--seeds "0 1 2"] [--layer -1] [--backbone vit_s16]
#                    [--out_tag _flipnorm --extra "--no-normalize"]
# --out_tag is appended to the output directory (never the cache), so runs with a non-default
# --normalize get their own result files and AE checkpoints. --extra is passed to main.py verbatim.
set -uo pipefail

ASSETS=${ASSETS:-$MARS_ASSETS}
REPO=${REPO:-$HOME/mars-repro}
UV=${UV:-$HOME/.local/bin/uv}

CACHES="prenorm"; METHODS="mars"; BENCHMARKS="chest_cs derma_semantic"
SEEDS="0 1 2"; LAYER=-1; BACKBONE=vit_s16; OUT_TAG=""; EXTRA=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --caches) CACHES=$2; shift 2;;
    --methods) METHODS=$2; shift 2;;
    --benchmarks) BENCHMARKS=$2; shift 2;;
    --seeds) SEEDS=$2; shift 2;;
    --layer) LAYER=$2; shift 2;;
    --backbone) BACKBONE=$2; shift 2;;
    --out_tag) OUT_TAG=$2; shift 2;;
    --extra) EXTRA=$2; shift 2;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done

# benchmark name -> main.py dataset args (as in the README)
bench_args () {
  case $1 in
    chest_cs)       echo "--train_dataset chestmnist --test_dataset pneumoniamnist";;
    derma_semantic) echo "--train_dataset dermamnist --test_dataset dermamnist --exclude_classes 4 5";;
    midog_*)        echo "--train_dataset midog --test_dataset midog --midog_test_split test_${1}";;  # added 11 Dec
    *) echo "UNKNOWN"; return 1;;
  esac
}
# result filename main.py will write (layer -1 resolves to 11 for the 12-block backbones)
result_path () {  # cache method bench seed
  local train test L=$LAYER
  [[ $L -lt 0 ]] && L=11
  case $3 in chest_cs) train=chestmnist; test=pneumoniamnist;; derma_semantic) train=dermamnist; test=dermamnist;; esac
  [[ $3 == midog_* ]] && { train=midog; test=test-test_$3; echo "$ASSETS/output/$1${OUT_TAG}/$BACKBONE/$train/$2/${test}_layer-${L}_seed-${4}.json"; return; }
  echo "$ASSETS/output/$1${OUT_TAG}/$BACKBONE/$train/$2/test-${test}_layer-${L}_seed-${4}.json"
}

mkdir -p "$REPO/logs/runs"
cd "$REPO/mars"
FAILED=0
for cache in $CACHES; do
  for method in $METHODS; do
    for bench in $BENCHMARKS; do
      for seed in $SEEDS; do
        res=$(result_path "$cache" "$method" "$bench" "$seed")
        tag="${cache}${OUT_TAG}_${BACKBONE}_${method}_${bench}_L${LAYER}_s${seed}"
        if [[ -f "$res" ]]; then echo "skip  $tag (exists)"; continue; fi
        log="$REPO/logs/runs/${tag}.log"
        t0=$(date +%s)
        # shellcheck disable=SC2046
        "$UV" run ${MAIN:-main.py} --cache_path "$ASSETS/embeddings_${cache}" \
          --output_path "$ASSETS/output/${cache}${OUT_TAG}" --backbone "$BACKBONE" \
          --method "$method" --seed "$seed" --layer "$LAYER" $(bench_args "$bench") $EXTRA > "$log" 2>&1
        rc=$?
        echo "run   $tag rc=$rc wall=$(( $(date +%s) - t0 ))s"
        [[ $rc -ne 0 ]] && FAILED=$((FAILED+1))
      done
    done
  done
done
echo "grid finished, failed runs: $FAILED"
exit 0
