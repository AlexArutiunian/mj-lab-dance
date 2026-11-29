#!/usr/bin/env bash
set -euo pipefail
export MUJOCO_GL=${MUJOCO_GL:-egl}
cd /home/al/Github/mj-lab-dance-handshake
exec /home/al/.venvs/fab-l/bin/python -u -m handshake.physical_live \
  --backend sonic --navigation --start-paused --policy-device cuda \
  --scene /home/al/.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml \
  --second-house --physics-dt .004 --fpv --render-fps 25 --fpv-fps 25 "$@"
