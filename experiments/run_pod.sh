#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
G=".venv/bin/python -m glasssplat.cli.main"
CFG="--config configs/initial.yaml $*"
TEST_SCENES=(lego ship)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} MKL_NUM_THREADS=${MKL_NUM_THREADS:-16}
mkdir -p logs; : > logs/FAILED

run() {
  local gpu=$1 job=$2; shift 2
  echo "$(date +%T) start  $job (gpu$gpu)"
  if CUDA_VISIBLE_DEVICES=$gpu $G "$@" >> "logs/$job.log" 2>&1; then
    echo "$(date +%T) done   $job"
  else
    echo "$(date +%T) FAILED $job (logs/$job.log)"; echo "$job" >> logs/FAILED
  fi
}

chain() {
  local gpu=$1 d=$2 s a
  run "$gpu" "calibrate_$d" calibrate $CFG --decoders "$d"
  run "$gpu" "tune_lambda_$d" tune-lambda $CFG --decoders "$d"
  for s in "${TEST_SCENES[@]}"; do run "$gpu" "embed_${d}_$s" embed $CFG --decoders "$d" --scenes "$s" & done
  if [[ $d == vit ]]; then
    for a in base params_all no_distortion views1; do run "$gpu" "ablate_${d}_$a" ablate $CFG --decoder "$d" --only "$a" & done
  fi
  wait
  for s in "${TEST_SCENES[@]}"; do run "$gpu" "attack_${d}_$s" attack $CFG --decoders "$d" --scenes "$s" & done
  wait
}

$G download --what nerf_synthetic re10k_cap --nerf-scenes drums ficus materials mic hotdog lego ship

.venv/bin/python - <<'EOF'
from pathlib import Path
from glasssplat.data.photos import load_photos_u8, scene_image_paths
paths = [p for s in ("drums", "ficus", "materials", "mic", "hotdog") for p in scene_image_paths(Path("data"), s)]
load_photos_u8(paths, 400, workers=64)
print(f"photo cache: {len(paths)} photos")
EOF

run 0 reconstruct reconstruct $CFG &
run 0 decoder_spread_spectrum train-decoder $CFG --decoders spread_spectrum &
run 0 decoder_cnn train-decoder $CFG --decoders cnn &
run 1 decoder_vit train-decoder $CFG --decoders vit &
run 1 decoder_vit_plain train-decoder $CFG --decoders vit_plain &
run 1 camerapath camerapath --config configs/camerapath.yaml &
wait

chain 0 cnn &
chain 0 spread_spectrum &
chain 1 vit &
wait

run 1 paths paths $CFG
$G report $CFG --out results/initial_results.md
echo "failed jobs: $(wc -l < logs/FAILED)"
