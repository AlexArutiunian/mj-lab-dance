#!/bin/sh
# Build the native district-map controls and save the local APK checkpoint.
set -eu
project_root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
sdk_root="${G1_QUEST_SDK:-/home/al/Meta-OpenXR-SDK-autopilot}"
android_project="$sdk_root/Samples/XrSamples/XrBodyFaceEyeSocial/Projects/Android"
if ! rg -q 'G1MapDistrictIndex' "$sdk_root/Samples/XrSamples/XrBodyFaceEyeSocial/Src/main.cpp"; then
    echo 'Нужен SDK с актуальным handshake/native_quest_dashboard.patch.' >&2
    exit 1
fi
cd "$android_project"
CMAKE_BUILD_PARALLEL_LEVEL=2 nice -n 15 ./gradlew assembleDebug --offline --max-workers=2
checkpoint="$project_root/handshake_runs/checkpoints/20261201-district-layout"
mkdir -p "$checkpoint"
cp build/outputs/apk/debug/XrBodyFaceEyeSocial-debug.apk "$checkpoint/G1Teleop.apk.tmp"
mv "$checkpoint/G1Teleop.apk.tmp" "$checkpoint/G1Teleop.apk"
printf 'APK: %s\n' "$checkpoint/G1Teleop.apk"
