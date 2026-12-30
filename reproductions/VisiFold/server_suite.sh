#!/usr/bin/env bash
# Launch manually on the server only after confirming an assigned card.
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ "$(uname -s)" != Linux ]]; then
    echo '只允许在科研服务器上执行。' >&2
    exit 2
fi
if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
    echo '用法：bash server_suite.sh <已协调的单张 GPU 编号>' >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="$1"
PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" -B -c 'from server_guard import training_device; training_device("cuda")'
mkdir -p logs
log="logs/suite_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$log") 2>&1
echo "Host $(hostname) | device $CUDA_VISIBLE_DEVICES | $(date -Is)"
for mode in full unique; do
    for ds in PEMS08 PEMS04; do
        "$PYTHON_BIN" -B run.py --device cuda --datasets "$ds" --horizons 24 --seed 42 --variant "$mode"
        flags=()
        if [[ "$mode" == unique ]]; then flags+=(--skip-interventions); fi
        "$PYTHON_BIN" -B evaluate.py --device cuda "${flags[@]}" "runs/${ds}_24_42_${mode}"
        "$PYTHON_BIN" -B summarize.py
    done
done
