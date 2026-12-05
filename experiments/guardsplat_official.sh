#!/usr/bin/env bash
set -uo pipefail
export CUDA_HOME=/usr/local/cuda OMP_NUM_THREADS=16
PY=/workspace/gs_venv/bin/python
GS=/workspace/third_party/GuardSplat
DATA=/workspace/glasssplat/data
OUT=/workspace/gs_official
mkdir -p $OUT/logs
cd $GS

PORT=6100
train3dgs() {
  local gpu=$1 port=$2 scene=$3 src=$4; shift 4
  [[ -f $OUT/3dgs/$scene/point_cloud/iteration_30000/point_cloud.ply ]] && return
  local t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$gpu $PY gaussian-splatting/train.py -s $src -m $OUT/3dgs/$scene "$@" --quiet --port $port \
    > $OUT/logs/3dgs_$scene.log 2>&1 && echo $(( $(date +%s) - t0 )) > $OUT/3dgs/$scene/train_seconds.txt \
    && echo "$(date +%T) 3dgs $scene done" || echo "$(date +%T) 3dgs $scene FAILED"
}

train3dgs 0 6101 lego $DATA/nerf_synthetic/lego -w &
train3dgs 0 6102 ship $DATA/nerf_synthetic/ship -w &
train3dgs 0 6103 hotdog $DATA/nerf_synthetic/hotdog -w &
train3dgs 1 6104 garden $DATA/mipnerf360/garden -r 2 --eval &
train3dgs 1 6105 room $DATA/mipnerf360/room -r 2 --eval &
train3dgs 1 6106 bonsai $DATA/mipnerf360/bonsai -r 2 --eval &
( [[ -f decoders/CLIP-MsgDecoder-32.pkl ]] || CUDA_VISIBLE_DEVICES=1 $PY make_decoder.py --mode train --msg_len 32 \
    --save --num_epochs 200 > $OUT/logs/decoder.log 2>&1; \
  CUDA_VISIBLE_DEVICES=1 $PY make_decoder.py --mode test --msg_len 32 >> $OUT/logs/decoder.log 2>&1; \
  echo "$(date +%T) decoder done" ) &
wait

for scene in lego ship; do
  gpu=$([[ $scene == lego ]] && echo 0 || echo 1)
  ( t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$gpu $PY run_watermark.py -s $DATA/nerf_synthetic/$scene -m $OUT/3dgs/$scene -w \
      --mode train --msg_len 32 --sdir $OUT/wm/$scene --dtype blender > $OUT/logs/wm_$scene.log 2>&1
    echo $(( $(date +%s) - t0 )) > $OUT/wm/$scene/wm_seconds.txt
    CUDA_VISIBLE_DEVICES=$gpu $PY run_watermark.py -s $DATA/nerf_synthetic/$scene -m $OUT/3dgs/$scene -w \
      --mode eval --msg_len 32 --sdir $OUT/wm/$scene --dtype blender >> $OUT/logs/wm_$scene.log 2>&1
    echo "$(date +%T) watermark $scene done" ) &
done
wait
echo OFFICIAL_DONE
