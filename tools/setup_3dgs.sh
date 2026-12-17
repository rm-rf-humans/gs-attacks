#!/usr/bin/env bash
set -euxo pipefail
ROOT=${ROOT:-/workspace}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0} MAX_JOBS=${MAX_JOBS:-64}
export PATH=$CUDA_HOME/bin:$PATH
mkdir -p "$ROOT/third_party"; cd "$ROOT/third_party"
if [[ ! -d gaussian-splatting/.git ]]; then
  git clone -q https://github.com/graphdeco-inria/gaussian-splatting.git
  git -C gaussian-splatting checkout -q 472689c0dc70417448fb451bf529ae532d32c095
  git -C gaussian-splatting submodule update -q --init --recursive submodules/diff-gaussian-rasterization submodules/simple-knn
fi
cd gaussian-splatting
R=submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h
grep -q "<cstdint>" $R || sed -i 's/#include <iostream>/#include <iostream>\n#include <cstdint>/' $R
K=submodules/simple-knn/simple_knn.cu
grep -q "<cfloat>" $K || sed -i '1i #include <cfloat>' $K
sed -i "s/np.array(arr\*255.0, dtype=np.byte)/np.array(arr*255.0, dtype=np.uint8)/" scene/dataset_readers.py
python3 -m venv --system-site-packages "$ROOT/gs_venv"
PIP=$ROOT/gs_venv/bin/pip
$PIP install -q ninja setuptools wheel plyfile opencv-python-headless tqdm
$PIP install -q --no-build-isolation ./submodules/diff-gaussian-rasterization
$PIP install -q --no-build-isolation ./submodules/simple-knn
"$ROOT/gs_venv/bin/python" -c "import torch, diff_gaussian_rasterization, simple_knn; print('3DGS_ENV_OK')"
