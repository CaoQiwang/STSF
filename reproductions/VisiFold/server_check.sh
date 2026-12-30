#!/usr/bin/env bash
# Data, software and tensor-shape checks only. Never calls the train loop.
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ "$(uname -s)" != Linux ]]; then
    echo '只允许在科研服务器上执行。' >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" -B -c 'import os, platform, numpy, torch; assert os.environ["CUDA_VISIBLE_DEVICES"] == ""; print("Server CPU only", platform.python_version(), numpy.__version__, torch.__version__, flush=True)'
if [[ $# == 1 ]]; then
  "$PYTHON_BIN" -B verify_source.py "$1" --save verification.json
fi
"$PYTHON_BIN" -B test_protocol.py
