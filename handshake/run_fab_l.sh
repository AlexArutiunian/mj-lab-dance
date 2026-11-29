#!/usr/bin/env bash
set -euo pipefail
cd /home/al/Github/mj-lab-dance-handshake
export PYTHONPATH=/home/al/Github/FAB:/home/al/Github/InstantHMR:$PWD${PYTHONPATH:+:$PYTHONPATH}
exec /home/al/.venvs/fab-l/bin/python -m handshake.capture_instanthmr \
  --backend fab-l --quest --device cuda --full-body-port 15559 "$@"
