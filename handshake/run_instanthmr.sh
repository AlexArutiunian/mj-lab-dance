#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="/home/al/Github/InstantHMR:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/home/al/miniconda3/envs/g1_ulc_official/lib/python3.11/site-packages/nvidia/cudnn/lib:/home/al/miniconda3/envs/g1_ulc_official/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec /home/al/.venvs/instanthmr/bin/python -m handshake.capture_instanthmr "$@"
