#!/usr/bin/env bash
set -euo pipefail
cd /home/al/Github/mj-lab-dance-handshake
/home/al/.venvs/instanthmr/bin/python -u -m handshake.quest_usb_controls &
quest_bridge_pid=$!
trap 'kill "$quest_bridge_pid" 2>/dev/null || true' EXIT
adb wait-for-device
while [[ "$(adb shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" != "1" ]]; do
  sleep 1
done
adb shell input keyevent KEYCODE_WAKEUP || true
adb shell am start -a android.intent.action.MAIN -c org.khronos.openxr.intent.category.IMMERSIVE_HMD \
  -n com.oculus.xrsamples.xrbodyfaceeyesocial/.MainActivity
while true; do
  adb wait-for-device
  adb forward tcp:10082 tcp:10082
  adb reverse tcp:10085 tcp:10085
  if [ "${G1_NPC_CHAT:-0}" = 1 ]; then adb reverse tcp:8791 tcp:8791; fi
  /home/al/.venvs/instanthmr/bin/python -u -m handshake.send_quest_video \
    --host 127.0.0.1 --shm g1_fullbody_xr_rgb --fps 30 --quality 72 || true
  sleep 2
done
