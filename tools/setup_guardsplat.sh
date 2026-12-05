#!/usr/bin/env bash
set -euxo pipefail
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=64 PATH=/usr/local/cuda/bin:$PATH
cd /workspace/third_party/GuardSplat
if [[ ! -d gaussian-splatting/.git ]]; then
  rm -rf gaussian-splatting
  git clone -q https://github.com/graphdeco-inria/gaussian-splatting.git
  git -C gaussian-splatting checkout -q 472689c0dc70417448fb451bf529ae532d32c095
  git -C gaussian-splatting submodule update --init --recursive
fi
git -C gaussian-splatting/submodules/diff-gaussian-rasterization fetch -q origin main
git -C gaussian-splatting/submodules/diff-gaussian-rasterization checkout -q origin/main
git -C gaussian-splatting/submodules/diff-gaussian-rasterization submodule update --init --recursive
R=gaussian-splatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h
grep -q "<cstdint>" $R || sed -i 's/#include <iostream>/#include <iostream>\n#include <cstdint>/' $R
K=gaussian-splatting/submodules/simple-knn/simple_knn.cu
grep -q "<cfloat>" $K || sed -i '1i #include <cfloat>' $K
sed -i "s/np.array(arr\*255.0, dtype=np.byte)/np.array(arr*255.0, dtype=np.uint8)/" gaussian-splatting/scene/dataset_readers.py
python3 -m venv --system-site-packages /workspace/gs_venv
PIP=/workspace/gs_venv/bin/pip
$PIP install -q ninja plyfile opencv-python-headless ftfy regex tqdm kornia compressai
$PIP install -q --no-build-isolation ./gaussian-splatting/submodules/diff-gaussian-rasterization
$PIP install -q --no-build-isolation ./gaussian-splatting/submodules/simple-knn
$PIP install -q git+https://github.com/openai/CLIP.git
$PIP install -q git+https://github.com/necla-ml/Diff-JPEG
/workspace/gs_venv/bin/python -c "import diff_gaussian_rasterization, simple_knn, clip, diff_jpeg, compressai; print('GUARDSPLAT_ENV_OK')"
