#!/bin/sh
set -eu
project_root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
sdk_root="${G1_QUEST_VOICE_SDK:-/home/al/Meta-OpenXR-SDK-npc}"
cd "$project_root"
python3 -m handshake.prepare_quest_voice --sdk "$sdk_root"
cd "$sdk_root/Samples/XrSamples/XrBodyFaceEyeSocial/Projects/Android"
CMAKE_BUILD_PARALLEL_LEVEL=2 nice -n 15 ./gradlew assembleDebug --offline --max-workers=2
checkpoint="$project_root/handshake_runs/checkpoints/20261201-npc-voice"
mkdir -p "$checkpoint"
cp build/outputs/apk/debug/XrBodyFaceEyeSocial-debug.apk "$checkpoint/G1Teleop.apk.tmp"
mv "$checkpoint/G1Teleop.apk.tmp" "$checkpoint/G1Teleop.apk"
cd "$project_root"
python3 -c 'from pathlib import Path; from handshake.quest_apk import validate_npc_voice_apk; validate_npc_voice_apk(Path("handshake_runs/checkpoints/20261201-npc-voice/G1Teleop.apk"))'
printf 'Native voice APK prepared (not installed): %s\n' "$checkpoint/G1Teleop.apk"
