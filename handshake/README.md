[Быстрый спортивный профиль: 47,5 Гц в измеренном сценарии, настройки и ограничения](PERFORMANCE_45HZ_RU.md).

Живой квартал: [роботы на улице, PPO-бокс и танцевальная студия](LIVING_DISTRICT_RU.md).

# G1: Quest + D415 и эксперимент рукопожатия

[Автопилот по карте: выбор цели, запуск и измеренные ограничения](AUTOPILOT_RU.md). Эта ветка подготовлена отдельно от текущей тестовой сессии.

[Карта в Quest и на ноутбуке: Leaflet, подписи и положение робота](MAP_RU.md).

Расширенный квартал: [четыре планировки, кафе, механизмы дверей, мастерская и вагон](DISTRICT_RU.md). Новый запуск `sh run.sh` выбирает его по умолчанию; прежний мир: `G1_WORLD=small sh run.sh`.

**Текущий запуск Quest + D415:** [единая инструкция на русском](QUEST_TELEOP_RU.md). Из папки проекта: `sh run.sh`. Остановка: Ctrl+C.

Разделы обучения ниже относятся к раннему эксперименту автономного рукопожатия, а не к текущей SONIC-телеоперации.

Два дома, физические двери и FPV в Quest: [запуск и проверки](WORLD_RU.md).

Ходьба стиками, бег, USB и физические Inspire-кисти: [управление и проверки](NAVIGATION_RU.md).

Приседания: [исправления стоп, высоты над полом и непрерывности IK](SQUAT_FIX_RU.md).

Дрожание и вид спереди: [проверки и ограничения](JITTER_REVIEW_RU.md).

Режим рук из работающего сортера: [инструкция, сравнение и ограничения](SORTER_IK_RU.md).

Полная сборка с поясом 3 DOF, ногами от камеры и пальцами Inspire:
[проверки и отдельный запуск](FULL_BODY_RU.md).

Проверка двух новых записей, стабилизация и ограничения результата:
[сравнение версий](RETARGET_REVIEW_RU.md).

Цель: один Unitree G1 управляется телеоператором, второй принимает положение ладони первого и автономно выполняет подведение, мягкий контакт и возврат. Ветка не изменяет существующий танцевальный pipeline.

**Статус:** только симуляция. Smoke-run выполнен на MJLab 1.2.0 и MuJoCo Warp 3.5.0. Первый диагностический PPO-run на 3 072 000 шагах научился сокращать расстояние, но не дал контакта, поэтому не считается готовой политикой. Первая версия использует контакт резиновых кистей G1 29 DOF, не захват пальцами. База телеуправляемого партнёра фиксирована; агент имеет свободную базу и управляет 29 суставами.

## Запуск из корня репозитория

Используется существующий venv и установленный upstream:
```bash
git switch experiment/g1-handshake-rl
source dance_sim/.venv/bin/activate
export PYTHONPATH="$PWD/dance_sim/external/unitree_rl_mjlab:$PWD:$PYTHONPATH"
python -c 'import mjlab, mujoco, src; print(mjlab.__file__, mujoco.__version__, src.__file__)'
python -m unittest handshake.test_protocol
python -m handshake.run smoke --device cuda:0 --num-envs 1
python -m handshake.run smoke --device cuda:0 --num-envs 64
```

Если upstream ещё не установлен, следуй setup в корневом README, используй commit 1425b15 и версии mjlab==1.2.0, mujoco-warp==3.5.0. ONNX Runtime нужен для проверки экспорта. Не обновляй зависимости танцевальной среды вслепую.

## Обучение

```bash
python -m handshake.run train --device cuda:0 --num-envs 256 --iterations 1500 --out handshake_runs/baseline
# Только после стабильного smoke и проверки видеосцены увеличивать до 1024/2048.
python -m handshake.run play --checkpoint handshake_runs/baseline/model_final.pt
python -m handshake.run play --onnx handshake_runs/baseline/policy.onnx
```

Частота 50 Гц, 4 физических подшага по 5 мс. Программный партнёр тянет руку с рандомизированными углами и небольшим движением, затем убирает. PPO учится по расстоянию/ориентации, контакту, штрафам за усилие, нежелательный контакт, резкость и потерю устойчивости. Награды и геометрия — стартовые гиперпараметры, подлежат проверке в viewer.

Actor: gyro 3 + gravity 3 + greeting 24 + q 29 + dq 29 + previous action 29 = 117. Greeting содержит геометрию ладоней, active, относительную скорость, силу и one-hot фазу idle/reach/align/contact/shake/release/return. Не полная 6D ориентация: вращение вокруг продольной оси пока не контролируется. Critic имеет тот же интерфейс. Только агент генерирует RL actions; партнёр получает независимые position targets.

## Телеоперация

```bash
python -m handshake.run play --onnx handshake_runs/baseline/policy.onnx --teleop-port 15555
# В другом терминале, для проверки интерфейса без костюма:
python -m handshake.send_demo --port 15555
```

После ретаргетинга SDK костюма передавать JSON UDP на 127.0.0.1:15555, 30–50 Гц:
```json
{"seq": 123, "active": true, "q": [-0.55,-0.08,0.10,0.72,0,0,0]}
```
q: right shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw (рад). seq монотонный. active=false завершает приветствие. Пакеты валидируются, устаревшие игнорируются, при отсутствии пакетов >250 мс active сбрасывается, цель партнёра постепенно возвращается к номиналу.

### Quest/WebXR с изображением симуляции

Контур использует проверенный `xr_teleoperate` TeleVuer и G1 Pinocchio/CasADi IK. Команды остаются на `127.0.0.1` и воздействуют только на MJLab. В отдельном терминале запускается сцена с desktop viewer и чистой offscreen-картинкой 1280×720:

```bash
python -m handshake.run play --device cuda:0 \
  --checkpoint handshake_runs/baseline/model_final.pt \
  --teleop-port 15555 --vr
```

Адаптер запускается Python-окружением `tv`, в котором уже установлены Pinocchio, CasADi и TeleVuer:

```bash
export PYTHONPATH="$PWD:/home/al/xr_teleoperate:/home/al/xr_teleoperate/teleop/televuer/src:/home/al/Github/icaas4neurohumanoid/experiments/g1_sorter_isaac/scripts"
/home/al/miniconda3/envs/tv/bin/python -m handshake.vr_adapter \
  --port 15555 --display ego
```

В Quest открыть `https://<IP-ноутбука>:8012/?ws=wss://<IP-ноутбука>:8012`, принять локальный сертификат и разрешить WebXR/hand tracking. `ego` показывает симуляцию в окне поверх passthrough; `immersive` показывает её на весь экран. Флаг `--controllers` переключает источник с optical hand tracking на контроллеры.

Путь данных:

```text
Quest wrist/elbow pose -> TeleVuer -> G1 IK -> rate/joint guards
-> localhost UDP -> фиксированный G1-партнёр в MJLab

MJLab offscreen RGB 1280x720 -> local shared memory -> TeleVuer -> Quest
```

При исчезновении tracking `active` сбрасывается. Симулятор имеет дополнительный watchdog 250 мс и ограничивает скорость суставов независимо от адаптера.

## Экспорт

```bash
python -m handshake.run export --checkpoint handshake_runs/baseline/model_final.pt --out handshake_runs/export
```
Сохраняются policy.onnx и contract.json после 16-step parity PyTorch/ORT. Это контракт симуляционного инференса, не готовый Unitree deploy.yaml. Для физического робота потребуется реализация FK/наблюдений, ROS target pose, независимая защита и проверка контакта. Никаких команд реальному роботу этот код не отправляет.

## Количественная оценка на отдельном seed

```bash
python -m handshake.evaluate --onnx handshake_runs/baseline/policy.onnx --num-envs 16 --seed 2027 --out handshake_runs/eval.json
```

Скрипт измеряет один эпизод на среду: контакт и его длительность, минимальную ошибку активной цели, наблюдаемые силы, досрочное завершение и ошибку возврата руки. `success_proxy` — предварительный симуляционный критерий, не сертифицированная метрика безопасности. Seed меняет траектории внутри тех же распределений, это ещё не OOD-тест.

## Приёмка

1. Smoke: отсутствие ошибок и NaN, 117 входов, 29 выходов, 50 Гц.
2. Viewer: оба G1 видны, целевые кисти достижимы, нет пересечений в начальной позе. Проверить реальные site/geom и направление осей.
3. Обучение: отдельно логировать расстояние, долю контакта, силу, падения; проверять возврат после active=false. Нулевая политика в smoke НЕ является доказательством выполнения задачи.
4. VR: тестировать новые положения/скорости, потерю пакетов и прекращение контакта. Уточнить допустимые зоны/критерии с сенсорикой.
5. Расширения: полноценная 6D ориентация, отдельный hold/release FSM, измерение success rate на held-out траекториях, randomization задержки/шума/динамики. До верификации не заявлять Sim2Real.

## Источники

Установка и измерения альтернативного RGB pose backend: [FAB-L](FAB_L_RU.md).

Физический трекер для геометрической телеоперации: [варианты и контракт](PHYSICAL_TRACKING_RU.md).

Общая политика в живой сцене Quest: [запуск и управление](LIVE_PHYSICS_RU.md).

Проверенные альтернативы и текущий SONIC: [сравнение контроллеров](CONTROLLER_COMPARISON_RU.md).

Паузы при позднем референсе и настройка задержки: [адаптивный буфер](ADAPTIVE_DELAY_RU.md).

- https://github.com/unitreerobotics/unitree_rl_mjlab/tree/1425b15
- https://github.com/mujocolab/mjlab/tree/v1.2.0
- исходный dance_sim/native deployment в main этого репозитория.
