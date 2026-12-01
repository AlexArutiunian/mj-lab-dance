#!/usr/bin/env bash
set -uo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
quest_host=${1:-10.42.0.119}
while true; do
  /home/al/.venvs/instanthmr/bin/python -u -m handshake.send_quest_video \
    --host "$quest_host" --shm g1_fullbody_xr_rgb --fps 30 --quality 72
  sleep 2
done
