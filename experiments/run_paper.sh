#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
G=".venv/bin/python -m glasssplat.cli.main"
CFG="--config configs/paper.yaml $*"
GS_OUT=${GS_OUT:-/workspace/gs_official}
GS_DIR=${GS_DIR:-/workspace/third_party/GuardSplat}
TEST=(lego ship garden room)
REAL=(garden room)
GRID="2 3 4 5 6 8 10 15 30"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} MKL_NUM_THREADS=${MKL_NUM_THREADS:-16}
LOG=logs/paper; mkdir -p "$LOG"; : > "$LOG/FAILED"

if [[ ${USE_MPS:-1} == 1 ]] && command -v nvidia-cuda-mps-control >/dev/null \
   && [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
  nvidia-cuda-mps-control -d && trap 'echo quit | nvidia-cuda-mps-control' EXIT && echo "MPS on"
fi

run() {
  local gpu=$1 job=$2; shift 2
  echo "$(date +%T) start  $job (gpu$gpu)"
  if CUDA_VISIBLE_DEVICES=$gpu $G "$@" >> "$LOG/$job.log" 2>&1; then echo "$(date +%T) done   $job"
  else echo "$(date +%T) FAILED $job ($LOG/$job.log)"; echo "$job" >> "$LOG/FAILED"; fi
}

run 0 import_scenes import-official $CFG --decoder-pkl "$GS_DIR/decoders/CLIP-MsgDecoder-32.pkl" \
    --scenes-root "$GS_OUT/3dgs" --scenes hotdog bonsai "${TEST[@]}"

run 0 calibrate_cnn calibrate $CFG --decoders cnn &
run 1 calibrate_vit calibrate $CFG --decoders vit &
run 1 calibrate_guardsplat calibrate $CFG --decoders guardsplat &
wait
for d in cnn vit; do
  gpu=$([[ $d == cnn ]] && echo 0 || echo 1)
  for l in $GRID; do run $gpu "tune_lambda_${d}_$l" tune-lambda $CFG --decoders $d --lams $l & done
done
official_wm_ready() {
  for s in lego ship; do
    [[ -f $GS_OUT/wm/$s/wm_seconds.txt ]] || return 1
    pgrep -f "[r]un_watermark.py .*--sdir $GS_OUT/wm/$s " > /dev/null && return 1
  done
  return 0
}
( until official_wm_ready; do sleep 30; done
  run 0 import_guardsplat import-official $CFG --scenes-root "$GS_OUT/3dgs" --wm-root "$GS_OUT/wm" --wm-scenes lego ship ) &
for s in "${REAL[@]}"; do run 1 "embed_guardsplat_$s" embed $CFG --decoders guardsplat --scenes $s & done
for s in lego ship; do run 0 "embed_guardsplat_port_$s" embed $CFG --decoders guardsplat --scenes $s --tag @port & done
wait
run 0 tune_lambda_cnn tune-lambda $CFG --decoders cnn &
run 1 tune_lambda_vit tune-lambda $CFG --decoders vit &
wait

for d in cnn vit; do
  gpu=$([[ $d == cnn ]] && echo 0 || echo 1)
  for s in "${TEST[@]}"; do run $gpu "embed_${d}_$s" embed $CFG --decoders $d --scenes $s & done
done
for a in base params_all no_distortion views1; do run 0 "ablate_vit_$a" ablate $CFG --decoder vit --only $a & done
wait

for s in "${TEST[@]}"; do
  run 0 "attack_cnn_$s" attack $CFG --decoders cnn --scenes $s &
  run 1 "attack_vit_$s" attack $CFG --decoders vit --scenes $s &
  run $([[ $s == lego || $s == garden ]] && echo 0 || echo 1) "attack_guardsplat_$s" attack $CFG --decoders guardsplat --scenes $s &
done
for s in lego ship; do run 1 "attack_guardsplat_port_$s" attack $CFG --decoders guardsplat@port --scenes $s & done
wait

run 0 official_cams import-official $CFG --official-cams-runs guardsplat guardsplat@port cnn vit

run 0 paths paths $CFG --decoders cnn vit guardsplat
$G report $CFG --out results/paper_results.md
echo "failed jobs: $(wc -l < "$LOG/FAILED")"
