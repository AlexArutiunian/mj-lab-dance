#!/usr/bin/env bash
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH=/home/al/Github/FAB:/home/al/Github/InstantHMR:$PWD${PYTHONPATH:+:$PYTHONPATH}
exec /home/al/.venvs/fab-l/bin/python -m handshake.capture_instanthmr \
  --backend fab-l --quest --pause-unused-pose --device cuda --full-body-port 15559 --walk-pose-fps "${G1_WALK_CAMERA_FPS:-5}" "$@"
