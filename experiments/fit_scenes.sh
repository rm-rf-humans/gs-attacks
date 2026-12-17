#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=${ROOT:-/workspace}
REPO=$PWD DATA=$PWD/data OUT=$ROOT/gs_official
export OMP_NUM_THREADS=16
mkdir -p "$OUT/logs"
.venv/bin/python tools/graphdeco_splits.py data/nerf_synthetic "$OUT/splits" lego ship hotdog
cd "$ROOT/third_party/gaussian-splatting"

fit() {
  local gpu=$1 port=$2 scene=$3 src=$4; shift 4
  [[ -f $OUT/3dgs/$scene/train_seconds.txt ]] && return
  local t0; t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$gpu "$ROOT/gs_venv/bin/python" train.py -s "$src" -m "$OUT/3dgs/$scene" "$@" --quiet --port "$port" \
    > "$OUT/logs/$scene.log" 2>&1 && echo $(( $(date +%s) - t0 )) > "$OUT/3dgs/$scene/train_seconds.txt"
  echo "$(date +%T) $scene exit $?"
}
fit 0 6101 lego   "$OUT/splits/lego"   -w --eval &
fit 0 6102 ship   "$OUT/splits/ship"   -w --eval &
fit 0 6103 hotdog "$OUT/splits/hotdog" -w --eval &
fit 1 6104 garden "$DATA/mipnerf360/garden" -r 2 --eval &
fit 1 6105 room   "$DATA/mipnerf360/room"   -r 2 --eval &
fit 1 6106 bonsai "$DATA/mipnerf360/bonsai" -r 2 --eval &
wait
