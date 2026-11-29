#!/bin/sh
# Запуск: sh run.sh. Остановка: Ctrl+C.
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)" || exit 1
exec python3 -u -m handshake.launch_session "$@"
