#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MPSPLAT_URL=https://github.com/zacsmms/mpsplat.git
MPSPLAT_COMMIT=5a6bf1b05f

python3 -m venv --system-site-packages .venv 2>/dev/null || true
PY=.venv/bin/python
$PY -m pip install -q -e ".[dev]"

if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  if [[ ! -d third_party/mpsplat ]]; then
    git clone -q "$MPSPLAT_URL" third_party/mpsplat
  fi
  git -C third_party/mpsplat checkout -q "$MPSPLAT_COMMIT"
  if git -C third_party/mpsplat apply --check ../../patches/mpsplat-early-termination.patch 2>/dev/null; then
    git -C third_party/mpsplat apply ../../patches/mpsplat-early-termination.patch
  fi
  $PY -m pip install -q -e third_party/mpsplat
else
  $PY -m pip install -q ninja setuptools wheel
  PATH=$PWD/.venv/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH $PY -m pip install -q --no-build-isolation \
    git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3
fi
$PY -m pytest -q tests
