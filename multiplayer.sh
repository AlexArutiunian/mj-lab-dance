#!/bin/sh
# Browser-only host. For Quest + browsers: G1_DESKTOP_PLAYERS=1 sh run.sh
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)" || exit 1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export G1_ZONE_ACTIVITY="${G1_ZONE_ACTIVITY:-1}"
export G1_DESKTOP_PLAYERS="${G1_DESKTOP_PLAYERS:-1}"
if [ "${G1_CROWD:-1}" = 1 ]; then set -- --crowd "$@"; fi
exec flock -n -E 73 /tmp/g1-quest-session.lock "${G1_SESSION_PYTHON:-/home/al/.venvs/fab-l/bin/python}" -u -m handshake.desktop_session \
  --backend sonic --navigation --district --physics-dt .004 \
  --policy-device "${G1_POLICY_DEVICE:-cuda}" --desktop-players "${G1_DESKTOP_PLAYERS:-1}" \
  --scene /home/al/.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml \
  --desktop-only --render-fps 15 --status-file /tmp/g1_multiplayer.json "$@"
