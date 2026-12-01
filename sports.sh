#!/bin/sh
# Same world, explicit sports profile; NPC brain settings are passed unchanged.
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)" || exit 1
export G1_MOVES_NPCS=1
export G1_MICRODUCK=1
export G1_HUSKY_NPC=1
sport_client=quest
sport_profile=light
while [ "$#" -gt 0 ]; do
  case "$1" in
    --pc) sport_client=pc; shift ;;
    --full) sport_profile=full; shift ;;
    --light) sport_profile=light; shift ;;
    *) break ;;
  esac
done
if [ "$sport_profile" = full ]; then
  export G1_NPC_POPULATION="${G1_NPC_POPULATION:-full}"
  export G1_OMNIXTREME_NPC="${G1_OMNIXTREME_NPC:-1}"
else
  export G1_NPC_POPULATION="${G1_NPC_POPULATION:-compact}"
  export G1_OMNIXTREME_NPC="${G1_OMNIXTREME_NPC:-0}"
fi
printf 'Спортивный профиль: %s; состав NPC: %s; OmniXtreme: %s (1=вкл, 0=выкл).\n' \
  "$sport_profile" "$G1_NPC_POPULATION" "$G1_OMNIXTREME_NPC"
export G1_PLANNER_DEVICE="${G1_PLANNER_DEVICE:-remote}"
export G1_NPC_SIM_DISTANCE="${G1_NPC_SIM_DISTANCE:-40}"
export G1_OMNI_DEVICE="${G1_OMNI_DEVICE:-cuda}"
if [ "$sport_client" = pc ]; then
  export G1_DESKTOP_PLAYERS="${G1_DESKTOP_PLAYERS:-1}"
  exec sh multiplayer.sh "$@"
fi
export G1_DESKTOP_PLAYERS="${G1_DESKTOP_PLAYERS:-0}"
printf 'ПК-слотов: %s; дальность симуляции NPC: %s м; планировщик: %s.\n' "$G1_DESKTOP_PLAYERS" "$G1_NPC_SIM_DISTANCE" "$G1_PLANNER_DEVICE"
exec sh run.sh "$@"
