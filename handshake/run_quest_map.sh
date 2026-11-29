#!/usr/bin/env bash
set -uo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
quest_host=${1:-10.42.0.119}
while true; do
  /home/al/.venvs/instanthmr/bin/python -u -m handshake.send_quest_video \
    --host "$quest_host" --port 10087 --shm g1_district_map_rgb \
    --width 900 --height 1100 --fps 2 --quality 92 \
    --status-file /tmp/g1_quest_map_status.json
  sleep 2
done
