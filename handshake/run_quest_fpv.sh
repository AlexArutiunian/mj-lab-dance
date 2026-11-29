#!/usr/bin/env bash
set -uo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
quest_host=${1:-10.42.0.119}
while true; do
  /home/al/.venvs/instanthmr/bin/python -u -m handshake.send_quest_video \
    --host "$quest_host" --port 10086 --shm g1_world_fpv \
    --width 1280 --height 720 --fps 25 --quality 78 \
    --status-file /tmp/g1_quest_fpv_status.json
  sleep 2
done
