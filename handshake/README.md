# G1 Greeting / Handshake — эксперимент

Цель: один Unitree G1 управляется телеоператором, второй принимает положение ладони первого и автономно выполняет подведение, мягкий контакт и возврат. Ветка не изменяет существующий танцевальный pipeline.

**Статус:** исходный прототип, API сверены с unitree_rl_mjlab 1425b15 и MJLab 1.2.0. Обучение и реальный smoke-run не выполнены. Чекпойнта нет. Только симуляция. Первая версия — контакт резиновых кистей G1 29 DOF, не захват пальцами. База партнёра фиксирована (облегчает телеприсутствие и исключает обучение балансировать за обоих); агент имеет свободную базу и управляет 29 суставами.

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

Actor: gyro 3 + gravity 3 + goal 13 + q 29 + dq 29 + previous action 29 = 106. Goal: XYZ цели относительно базы (со смещением вдоль кисти партнёра), XYZ ошибки, желаемая и фактическая продольные оси кисти, active. Не полная 6D ориентация: вращение вокруг продольной оси пока не контролируется. Critic имеет тот же интерфейс. Только агент генерирует RL actions; партнёр получает независимые position targets.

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
q: right shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw (рад). seq монотонный. active=false завершает приветствие. Пакеты валидируются, устаревшие игнорируются, при отсутствии пакетов >250 мс active сбрасывается, цель партнёра постепенно возвращается к номиналу. Необходимо написать отдельный адаптер конкретного костюма: модель, SDK, соответствие суставов и калибровка пока неизвестны.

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

1. Smoke: отсутствие ошибок и NaN, 106 входов, 29 выходов, 50 Гц.
2. Viewer: оба G1 видны, целевые кисти достижимы, нет пересечений в начальной позе. Проверить реальные site/geom и направление осей.
3. Обучение: отдельно логировать расстояние, долю контакта, силу, падения; проверять возврат после active=false. Нулевая политика в smoke НЕ является доказательством выполнения задачи.
4. VR: тестировать новые положения/скорости, потерю пакетов и прекращение контакта. Уточнить допустимые зоны/критерии с сенсорикой.
5. Расширения: полноценная 6D ориентация, отдельный hold/release FSM, измерение success rate на held-out траекториях, randomization задержки/шума/динамики. До верификации не заявлять Sim2Real.

## Источники

- https://github.com/unitreerobotics/unitree_rl_mjlab/tree/1425b15
- https://github.com/mujocolab/mjlab/tree/v1.2.0
- исходный dance_sim/native deployment в main этого репозитория.
