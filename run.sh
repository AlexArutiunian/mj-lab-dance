#!/bin/sh
# Запуск: sh run.sh. Остановка: Ctrl+C.
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)" || exit 1
export G1_ZONE_ACTIVITY="${G1_ZONE_ACTIVITY:-1}"
export G1_DESKTOP_PLAYERS="${G1_DESKTOP_PLAYERS:-1}"
session_python="${G1_SESSION_PYTHON:-/home/al/.venvs/fab-l/bin/python}"
if [ ! -x "$session_python" ]; then
    echo "Не найден Python окружения: $session_python. Укажи G1_SESSION_PYTHON." >&2
    exit 1
fi
exec "$session_python" -u -m handshake.launch_session "$@"
