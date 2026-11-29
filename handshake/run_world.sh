#!/usr/bin/env bash
set -euo pipefail
export MUJOCO_GL=${MUJOCO_GL:-egl}
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
world_args=()
if [ "${G1_WORLD:-district}" = district ]; then world_args+=(--district); if [ "${G1_CROWD:-1}" = 1 ]; then world_args+=(--crowd); fi; fi
exec /home/al/.venvs/fab-l/bin/python -u -m handshake.physical_live \
  --backend sonic --navigation --autopilot --start-paused --policy-device cuda \
  --scene /home/al/.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml \
  "${world_args[@]}" --second-house --physics-dt .004 --fpv --render-fps "${G1_WORLD_RENDER_FPS:-25}" --fpv-fps "${G1_WORLD_FPV_FPS:-25}" "$@"
