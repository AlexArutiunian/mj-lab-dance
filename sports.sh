#!/bin/sh
# Same world, explicit sports profile; NPC brain settings are passed unchanged.
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)" || exit 1
export G1_MOVES_NPCS=1
export G1_MICRODUCK=1
export G1_HUSKY_NPC=1
export G1_OMNIXTREME_NPC="${G1_OMNIXTREME_NPC:-1}"
export G1_OMNI_DEVICE="${G1_OMNI_DEVICE:-cuda}"
if [ "${1:-}" = --pc ]; then shift; exec sh multiplayer.sh "$@"; fi
exec sh run.sh "$@"
