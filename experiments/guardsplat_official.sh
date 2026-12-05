#!/usr/bin/env bash
set -uo pipefail
export CUDA_HOME=/usr/local/cuda OMP_NUM_THREADS=16
PY=/workspace/gs_venv/bin/python
GS=/workspace/third_party/GuardSplat
DATA=/workspace/glasssplat/data
OUT=/workspace/gs_official
SPLITS=$OUT/splits
mkdir -p $OUT/logs
/workspace/glasssplat/.venv/bin/python /workspace/glasssplat/tools/graphdeco_splits.py $DATA/nerf_synthetic $SPLITS lego ship hotdog
cd $GS

running() { pgrep -f "$1" > /dev/null; }   # pass bracketed patterns, e.g. [t]rain.py, so pgrep skips itself

PORT=6100
train3dgs() {
  local gpu=$1 port=$2 scene=$3 src=$4; shift 4
  while running "[t]rain.py -s $src -m $OUT/3dgs/$scene "; do sleep 30; done   # adopt a run already going
  [[ -f $OUT/3dgs/$scene/point_cloud/iteration_30000/point_cloud.ply ]] && return
  local t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$gpu $PY gaussian-splatting/train.py -s $src -m $OUT/3dgs/$scene "$@" --quiet --port $port \
    > $OUT/logs/3dgs_$scene.log 2>&1 && echo $(( $(date +%s) - t0 )) > $OUT/3dgs/$scene/train_seconds.txt \
    && echo "$(date +%T) 3dgs $scene done" || echo "$(date +%T) 3dgs $scene FAILED"
}

train3dgs 0 6101 lego $SPLITS/lego -w --eval &
train3dgs 0 6102 ship $SPLITS/ship -w --eval &
train3dgs 0 6103 hotdog $SPLITS/hotdog -w --eval &
train3dgs 1 6104 garden $DATA/mipnerf360/garden -r 2 --eval &
train3dgs 1 6105 room $DATA/mipnerf360/room -r 2 --eval &
train3dgs 1 6106 bonsai $DATA/mipnerf360/bonsai -r 2 --eval &
( while running "[m]ake_decoder.py"; do sleep 30; done   # adopt a run already going
  [[ -f decoders/CLIP-MsgDecoder-32.pkl ]] || CUDA_VISIBLE_DEVICES=1 $PY make_decoder.py --mode train --msg_len 32 \
    --save --num_epochs 200 > $OUT/logs/decoder.log 2>&1
  [[ -s $OUT/logs/decoder_test.log ]] || CUDA_VISIBLE_DEVICES=1 $PY make_decoder.py --mode test --msg_len 32 \
    > $OUT/logs/decoder_test.log 2>&1
  echo "$(date +%T) decoder done" ) &
wait

for scene in lego ship; do
  gpu=$([[ $scene == lego ]] && echo 0 || echo 1)
  ( t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$gpu $PY run_watermark.py -s $SPLITS/$scene -m $OUT/3dgs/$scene -w \
      --mode train --msg_len 32 --sdir $OUT/wm/$scene --dtype blender > $OUT/logs/wm_$scene.log 2>&1
    echo $(( $(date +%s) - t0 )) > $OUT/wm/$scene/wm_seconds.txt
    CUDA_VISIBLE_DEVICES=$gpu $PY run_watermark.py -s $SPLITS/$scene -m $OUT/3dgs/$scene -w \
      --mode eval --msg_len 32 --sdir $OUT/wm/$scene --dtype blender >> $OUT/logs/wm_$scene.log 2>&1
    echo "$(date +%T) watermark $scene done" ) &
done
wait
echo OFFICIAL_DONE
