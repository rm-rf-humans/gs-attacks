#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
G=".venv/bin/python -m glasssplat.cli.main"
CFG="--config configs/final.yaml"
GS_OUT=${GS_OUT:-/workspace/gs_official}
TEST=(lego ship garden room)
DECODERS=(spread_spectrum cnn vit)
GRID="2 4 6 8 10 15 30 60 100 200"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
LOG=logs/final; mkdir -p "$LOG"; : > "$LOG/FAILED"

run() {
  local gpu=$1 job=$2; shift 2
  echo "$(date +%T) start  $job"
  if CUDA_VISIBLE_DEVICES=$gpu $G "$@" >> "$LOG/$job.log" 2>&1; then echo "$(date +%T) done   $job"
  else echo "$(date +%T) FAILED $job"; echo "$job" >> "$LOG/FAILED"; fi
}
gpu_of() { case $1:${2:-} in vit:*|spread_spectrum:ship|spread_spectrum:room) echo 1;; *) echo 0;; esac; }

if command -v nvidia-cuda-mps-control >/dev/null \
   && [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
  nvidia-cuda-mps-control -d && trap 'echo quit | nvidia-cuda-mps-control' EXIT && echo "MPS on"
fi

echo "== stage 1"
run 0 train_cnn train-decoder $CFG --decoders cnn &
run 0 train_ss train-decoder $CFG --decoders spread_spectrum &
run 1 train_vit train-decoder $CFG --decoders vit &
wait
echo "== clean scenes"
run 0 import_scenes import-official $CFG --scenes-root "$GS_OUT/3dgs" --scenes hotdog bonsai "${TEST[@]}"
echo "== null set and lambda"
for d in "${DECODERS[@]}"; do run "$(gpu_of $d)" "calibrate_$d" calibrate $CFG --decoders $d & done
wait
i=0
for d in "${DECODERS[@]}"; do for l in $GRID; do
  run $((i % 2)) "lambda_${d}_$l" tune-lambda $CFG --decoders $d --lams $l & i=$((i + 1))
  (( i % 10 == 0 )) && wait
done; done
wait
for d in "${DECODERS[@]}"; do run 0 "lambda_$d" tune-lambda $CFG --decoders $d; done
echo "== embedding, l1 edits, ablations"
for s in "${TEST[@]}"; do
  for d in "${DECODERS[@]}"; do run "$(gpu_of $d $s)" "embed_${d}_$s" embed $CFG --decoders $d --scenes $s & done
done
wait
for a in base params_all no_distortion views1; do run $((i % 2)) "ablate_$a" ablate $CFG --decoder vit --only $a & i=$((i + 1)); done
for a in jit3 shift4; do run $((i % 2)) "ablate_$a" ablate $CFG --decoder vit --only $a --scenes lego garden & i=$((i + 1)); done
wait
echo "== l3 attack"
for s in "${TEST[@]}"; do
  for d in "${DECODERS[@]}"; do run "$(gpu_of $d $s)" "attack_${d}_$s" attack $CFG --decoders $d --scenes $s & done
done
wait
echo "== generated paths, probes, report"
for d in "${DECODERS[@]}"; do run "$(gpu_of $d)" "paths_$d" paths $CFG --decoders $d & done
wait
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/pose_probe.py > "$LOG/pose_probe.log" 2>&1 || echo pose_probe >> "$LOG/FAILED"
mkdir -p outputs_final/camerapath && cp -r outputs/camerapath/default outputs_final/camerapath/
$G report $CFG --out results/final_results.md
echo "ALL DONE, failed jobs: $(wc -l < "$LOG/FAILED")"
