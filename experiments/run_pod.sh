#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
G=".venv/bin/python -m glasssplat.cli.main"
CFG="--config configs/initial.yaml $*"
mkdir -p logs

lane() {
  local gpu=$1 name=$2; shift 2
  (
    export CUDA_VISIBLE_DEVICES=$gpu
    for cmd in "$@"; do
      echo "== [gpu$gpu] $cmd"
      eval "$cmd"
    done
  ) > "logs/${name}_gpu${gpu}.log" 2>&1
}

chain() {
  local gpu=$1; shift
  local cmds=()
  for d in "$@"; do
    cmds+=("$G calibrate $CFG --decoders $d" "$G tune-lambda $CFG --decoders $d"
           "$G embed $CFG --decoders $d" "$G attack $CFG --decoders $d")
  done
  lane "$gpu" phase2 "${cmds[@]}"
}

$G download --what nerf_synthetic re10k_cap --nerf-scenes drums ficus materials mic hotdog lego ship

lane 0 phase1 "$G reconstruct $CFG" "$G train-decoder $CFG --decoders spread_spectrum cnn" &
lane 1 phase1 "$G train-decoder $CFG --decoders vit vit_plain" \
              "$G camerapath --config configs/camerapath.yaml" &
wait

chain 0 cnn spread_spectrum &
chain 1 vit &
wait

lane 0 phase3 "$G ablate $CFG --decoder vit" &
lane 1 phase3 "$G paths $CFG" &
wait
$G report $CFG --out results/initial_results.md
