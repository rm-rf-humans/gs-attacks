#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
G=".venv/bin/python -m glasssplat.cli.main"
CFG=(--config configs/initial.yaml)

$G download --what nerf_synthetic re10k_cap --nerf-scenes drums ficus materials mic hotdog lego ship
$G reconstruct "${CFG[@]}"
$G train-decoder "${CFG[@]}"
$G calibrate "${CFG[@]}"
$G tune-lambda "${CFG[@]}"
$G embed "${CFG[@]}"
$G attack "${CFG[@]}"
$G ablate "${CFG[@]}" --decoder cnn
$G camerapath --config configs/camerapath.yaml
$G paths "${CFG[@]}"
$G report "${CFG[@]}" --out results/initial_results.md
