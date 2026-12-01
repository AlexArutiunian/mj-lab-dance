# Голос Quest на сервере .109, без ADB audio tunnel

2026-12-01. Текущий режим: **вся обработка речи и диалога на 192.168.0.109**.
Локальная модель означает self-hosted модель на этом сервере, не на ноутбуке.

На .109 работают существующие Whisper/Supertonic (`local-ai-voice.service`,8092),
LLM qwen38-fable:q5 (`local-ai-bonsai.service`,18080), новые NPC brain/voice
orchestrator (`g1-npc-voice.service`,loopback8791) и paired LAN gateway
(`g1-npc-lan.service`,192.168.0.109:8794). Новые копии моделей не создавались.

На ноутбуке остановлены прежние `g1-npc-voice.service` и
`g1-npc-inference-tunnel.service`. Остались только два лёгких транспорта:

- `g1-npc-wifi-transport.service`: Quest подключается по Wi-Fi к10.42.0.1:8794,
  SSH переносит байты на .109:8794. HTTP-порты .109 напрямую с ноутбука
  недоступны; существующий разрешённый SSH использован без изменения firewall.
- `g1-npc-world-relay.service`: подписанный обмен выбором NPC и состоянием
  разговора между локальной физикой и удалённым brain, без аудио или моделей.
  Межмашинный канал использует Unix time, локальный мир — monotonic time.
  Релей проверяет HMAC, TTL и повтор сообщений, переводит шкалы времени.

Замер MemoryCurrent обоих локальных unit вместе около12MB; GPU и inference
библиотеки в них не загружаются. Это сетевой транспорт, не голосовой сервер.
Физика/SONIC остаются на ноутбуке как часть мира; их эта миграция не переносит.

## Что изменилось в Quest

G1NpcVoice больше не обращается к127.0.0.1:8791. Адрес голосового транспорта
и отдельный device capability читаются из приватного файла приложения
`files/npc_lan.json`. Он создаётся через `run-as` при однократном сопряжении
debug APK. Проектный API key и proxy/admin capability в шлем не передаются.
Адрес проверяется на RFC1918 IPv4, запросы подписываются отдельным capability
в заголовке, в URL/логах/аргументах команд его нет. Gateway разрешает только
известные NPC endpoints и фиксированного наблюдателя Quest. ПК-прокси имеет
отдельный capability и связывает разговор с существующим LAN player lease.

ADB нужен для установки/однократного сопряжения и запуска приложения; голос
после запуска не использует ни USB, ни ADB reverse. Прежние reverse tcp8791
удалены. Новый APK установлен, приватное сопряжение сохранено. Исходный
API-ключ пользователя в его внешнем .env не удалялся; runtime читает защищённую
копию на .109. В APK/репозиторий ключ не попадал.

## Запуск

Обычная команда сохраняется:

```sh
G1_DESKTOP_PLAYERS=1 sh sports.sh
```

По умолчанию G1_NPC_SERVER=192.168.0.109. Launcher не создаёт локальный speech
worker. Он запускает только настроенные transports и обновляет приватное
Wi-Fi сопряжение. Browser-only `sh sports.sh --pc` использует тот же remote
NPC-сервис. Explicit G1_NPC_SERVER=local оставлен только как developer override.
При --check сеть/модели не запускаются.

Проверка служб без вывода секретов:

```sh
systemctl --user is-active g1-npc-wifi-transport.service g1-npc-world-relay.service
ssh alpc@192.168.0.109 systemctl --user is-active g1-npc-voice.service g1-npc-lan.service local-ai-voice.service local-ai-bonsai.service
```

Unit-файлы находятся в ~/.config/systemd/user на соответствующих машинах,
remote modules — /home/alpc/g1-npc/handshake. Runtime pairing на ноутбуке:
~/.local/state/g1-npc/quest_lan.json,0600. Не коммитить/публиковать этот файл.
Gateway хранит только counters, не пишет речь, диалоги или credentials в логи.

## Бюджет и проверки

Ledger перенесён на .109 без сброса: исходная сумма $0.008364434 сохранена,
неизвестных вызовов0. Локальный marker budget.sqlite3.remote запрещает новые
платные вызовы через старую ноутбучную копию счётчика. Ключ используется только
удалённым backend; обычный старт/проверки канала платных вызовов не делают.
Отдельно проверен бесплатный models lookup с .109: ключ принят, Luna доступна.
Live streaming по-прежнему отдельный выполненный smoke, не режим APK.

Подтверждён реальный HTTP200 запрос **из Quest по Wi-Fi** к gateway. Затем
после установки APK и удаления reverse8791 сам G1Teleop сделал18 успешных
аутентифицированных запросов; последний age0.34s. Это подтверждает новый
канал из установленного приложения без ADB tunnel. Человеческий микрофон
не включался автоматически; фактический разговор проверяется по RECORD.

81 targeted/regression tests pass: paired auth, раздельные Quest/PC observers,
передача audio request, clock-domain relay, частичные SSH frames, migrated
budget и старые Quest/LAN/navigation проверки. Native Gradle build и
`sh run.sh --camera off --check` прошли. Скан распакованного APK на настоящий
проектный ключ — PASS. APK SHA256:
e5e795abcce3dc68a3a81561f75f7f20ab26ce1877676c4c750e7b65456d060b.

Если voice channel подключён, но «нет свежих данных мира», это отдельный
статус: мир ещё загружается, на паузе или не запущен. Для TALK требуется
живой мир, NPC до3m и примерно1s фокуса по центру FPV.


## Автоматические реплики в Quest

В текущем APK один `NPC TALK` открывает разговор и включает микрофон. После
120 мс устойчивого сигнала начинается реплика; после 3 с тишины она отправляется
на .109. Во время озвучки порог старта выше, подтверждение занимает 200 мс:
начало собственной речи останавливает AudioTrack и отменяет устаревшую генерацию.
`SEND NOW` отправляет уже начатую реплику раньше таймера. `END TALK`, пауза,
потеря сессии, уход приложения в фон и закрытие освобождают микрофон.
Разрешение RECORD_AUDIO запрашивается при явном TALK. До TALK захват не идёт.
Максимальная непрерывная реплика — около 30 с; звук и буфер упреждения 0.5 с
хранятся только в памяти, в логах только события/размеры без содержимого речи.

На шлеме работает простой адаптивный детектор энергии, а не отдельная ASR/LLM.
Основное распознавание/ответ/озвучка остаются на .109. Источник VOICE_COMMUNICATION,
Android AcousticEchoCanceler/NoiseSuppressor при наличии и корреляция с реальным
PCM ответа уменьшают самоперебивание. Акустическая проверка с человеком ещё
нужна: в шуме или при громких динамиках пороги могут потребовать настройки.
Android AEC зависит от устройства: https://developer.android.com/reference/android/media/audiofx/AcousticEchoCanceler

Перебивание использует generation fence: `/api/interrupt` возвращает поколение,
новый WAV несёт `X-Reply-Generation`. Шлюз сохраняет заголовок; backend отклоняет
устаревшую реплику даже если она ждала освобождения предыдущего worker. Старый
ответ не озвучивается и не попадает в историю. Отмена HTTP не обещает мгновенное
прекращение уже запущенного вычисления LLM; ожидающий новый запрос ограничен.

Проверки: Java sample-clock harness проверяет 3 с тишины, продолжение после
короткой паузы, барж-ин, отклонение задержанного эха, отсутствие отправок тишины
и предел 30 с. HTTP тест проверяет приветствие и две реплики; конкурентный тест
проверяет отмену старого и ожидающего ответа. LAN тест проверяет передачу fence.
Команда проверки с отдельным окружением:
`/home/al/.venvs/fab-l/bin/python -m pytest -q handshake/test_npc_voice_turns.py handshake/test_npc_talk_feedback.py handshake/test_npc_dialogue.py handshake/test_npc_lan.py handshake/test_npc_native.py handshake/test_npc_gestures.py handshake/test_desktop_npc.py handshake/test_npc_catalog.py handshake/test_quest_apk.py` — 40 passed.
