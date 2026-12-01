# WearBench-G1

Голос Quest теперь по Wi-Fi, **вся речь и мозг на `.109`**; на ноутбуке только лёгкий транспорт (~12MB), без voice models. Новый APK установлен, ADB voice reverse удалён, Wi-Fi запросы из приложения проверены. [Размещение и запуск](handshake/NPC_REMOTE_VOICE_RU.md).

Общение NPC: подготовлен выбор персонажей по реестру сцены, включая бармена, спортсменов и робопсов; игроки с ПК исключены. Спортивные контроллеры продолжают свой навык, разворот/жесты сохраняются только у проверенных гуляющих G1. Новый Quest APK показывает имя выбранного NPC и причину отказа; применение требует следующего запуска мира/обновления APK. [Подробности](handshake/NPC_CONVERSATION_RU.md).

Спортивный запуск по умолчанию облегчён; полный состав: `sh sports.sh --full`. При подключённом USB открытие Quest не ждёт первого XR-кадра и не прерывает общий мир по таймауту.

[Спортивный профиль общего мира](handshake/SPORTS_WORLD_RU.md): 60 G1 Moves, HUSKY, OmniXtreme и Microduck вместе с Quest, ПК-игроками и диалогами NPC. `sh sports.sh`, с одним ПК-игроком по умолчанию: `sh sports.sh`, без Quest: `sh sports.sh --pc`. Максимальный профиль пока работает медленнее реального времени.

Голосовые NPC внутри G1Teleop: [нативные TALK/RECORD/END, локальный LLM/Whisper/Supertonic и опциональный API](handshake/NPC_CONVERSATION_RU.md). Подключены к обычному `sh run.sh`, новый APK собран для следующего запуска; текущий Quest не перезапускался. Проверка реального звука в шлеме и нейрожесты ещё не выполнены.

[Вход с ПК по LAN-ссылке](handshake/DESKTOP_LAN_RU.md): `sh multiplayer.sh`; Quest вместе с одним ПК-игроком по умолчанию: `sh run.sh`. У каждого свой физический G1, WASD/мышь, ходьба/бег, первый и третий вид.

Интеллект NPC в разработке: [локальные роли и память, GPT-6 Luna, GPT-Live-1.1 и общий бюджет API](handshake/NPC_BRAIN_SPEC_RU.md). Облако по умолчанию выключено; лимит проекта ещё не настроен.

Транспорт в разработке: [физическая посадка G1, SONIC/GRAIL/METATRON и автономный шаттл или вагончик](handshake/TRANSPORT_DEVELOPMENT_RU.md). Исправлен скрытый reset при восстановлении SONIC; сама посадка пока не проверена.

Интерактивный мир: [принципы физической достоверности](handshake/WORLD_PRINCIPLES_RU.md), [план трёх районов](handshake/DISTRICTS_PLAN_RU.md), [каталог спортивных политик и новых NPC](handshake/SPORT_POLICIES_SPEC_RU.md).

Три района по согласованной схеме: [планировка, карта, новый APK и проверки](handshake/DISTRICTS_LAYOUT_RU.md).
Исправлены препятствия камеры от третьего лица для зданий районов и читаемость двусторонних вывесок. Изменения применятся при следующем запуске; текущая сессия не перезапускалась.

Склад с открытым конвейером Kenney, физическими посылками и местами G1/малого манипулятора: [сцена, источники и передача агенту](handshake/WAREHOUSE_RU.md). Политики сортировки пока не подключены.

Геометрия трёх районов и карта проверены отдельно. Живой Quest и цикл четырёх Go2 требуют проверки: [статус NPC](handshake/NPC_CPU_RU.md).

В обычной ходьбе вычисление скелета D415 приостанавливается; при трекинге/записи включается автоматически. Превью камеры остаётся живым.

D415 необязательна для ходьбы и NPC: запуск автоматически пропускает FAB-L, если камера не обнаружена. Явно без камеры: `sh run.sh --camera off`. Для обязательного full-body захвата: `sh run.sh --camera required`. В текущем контуре POSE и трекинг рук/тела требуют синхронизированную D415; самостоятельный Quest-only ретаргетинг пока не подключён. После подключения камеры повтори запуск.

`sh run.sh` использует готовое окружение `~/.venvs/fab-l`; активация Conda не нужна. Проверка запуска без GPU: `sh run.sh --check`.

Физические танцоры и карате G1 Moves: [отдельный профиль NPC, пять политик и проверки](handshake/G1_MOVES_RU.md). Главный G1 сохраняет телеоперацию.

Опционально добавлены два физических Microduck: ходьба и приседания/подъём, CPU ONNX. [Запуск, измерения и ограничения](handshake/MICRODUCK_RU.md).

19 NPC, включая H1, B2, колёсный Go2W, Lite3 и физические сальто: [источники, CPU-проверки и ограничения](handshake/NPC_CPU_RU.md).

Камеры и скорость мира: [исправления, измерения и оставшиеся ограничения](handshake/LIVE_VIEW_FIXES_RU.md).

OBS и YouTube: [сцены, запуск, адаптация битрейта и передача через прокси](handshake/OBS_RU.md).

Жители квартала, ринг, спортзал и студия: [запуск, восстановление live-потока и ограничения](handshake/LIVING_DISTRICT_RU.md).

Two furnished houses, physical doors and Quest FPV: [setup and measured limits](handshake/WORLD_RU.md).

Quest walking/running and dynamic Inspire hands: [controls, USB startup and measurements](handshake/NAVIGATION_RU.md).

Squat retargeting fixes: [floor alignment, sole support and IK continuity](handshake/SQUAT_FIX_RU.md).

Live jitter audit and front camera defaults: [measurements and limitations](handshake/JITTER_REVIEW_RU.md).

G1 handshake branch: [Quest + D415 arm retargeting with sorter IK](handshake/SORTER_IK_RU.md).
Full-body preview: [camera legs, 3-DOF waist and Inspire hands](handshake/FULL_BODY_RU.md).
Recorded-motion comparison: [two-session retargeting audit](handshake/RETARGET_REVIEW_RU.md).

Research prototype for simulation-based joint wear and functional lifetime analysis of a Unitree G1 executing a repeated dance.

The repository combines:

- the deploy-matched `RB + Y` 16.24 s motion and ONNX policy;
- MuJoCo/MJLab telemetry collection;
- per-joint load and degradation models;
- actuator torque-capability degradation;
- fall/survival evaluation;

## Current conclusion

The one-robot deploy reference now uses native MuJoCo with the Unitree
`scene_g1.xml`, the deploy ONNX policy and the C++ deploy observation/control
semantics. It passed 100 fresh processes with `100/100` completed dances and
zero floor-level falls. All physical extrema were identical: minimum pelvis
height `0.492385 m`, minimum torso height `0.784822 m`, and final root height
`0.758102 m`. Headless execution is approximately `5x` real time on this
laptop, so the native viewer can display the dance smoothly without using GPU
physics.

GPU MJWarp remains **not qualified for deterministic single-world evidence**.
Paired traces show GPU runs with the same seed and inputs diverging around
control step 48--50, followed by different contact/constraint sets. Newton and
CG both reproduce the issue; PGS is unsupported by MJWarp 3.5.0. GPU MJWarp
remains appropriate for training and explicitly labeled robustness/stress
batches, not for the healthy deploy baseline.

Read [docs/mjwarp_healthy_fall_investigation.md](docs/mjwarp_healthy_fall_investigation.md)
before interpreting any survival result.

Run the deterministic deploy simulator:

```bash
./dance_sim/run_native_mujoco_deploy.sh --viewer
```

Run the bundled Unitree velocity-walking policy through its own deploy-matched
native-MuJoCo observation path:

```bash
./dance_sim/run_native_mujoco_velocity.sh --vx 0.4 --duration 30 --viewer
```

The velocity policy has a distinct 98-element observation interface and must
not be evaluated through the dance/mimic wrapper. Full dance evaluation uses
the complete bundled `dance1_subject2` assets:

```bash
./dance_sim/run_native_mujoco_deploy.sh \
  --policy dance_sim/assets/policies/mimic/dance1_subject2/exported/policy.onnx \
  --motion dance_sim/assets/policies/mimic/dance1_subject2/params/dance1_subject2.npz \
  --deploy dance_sim/assets/policies/mimic/dance1_subject2/params/deploy.yaml \
  --duration 131.48
```

Run a headless right-knee torque-capability checkpoint:

```bash
./dance_sim/run_native_mujoco_deploy.sh \
  --joint-torque-scale right_knee_joint=0.5
```

Run the native 100-member conditional health ensemble:

```bash
cd mvp_mujoco
./run_native_health_sweep.sh \
  --trials 100 --workers 6 --seed 20260826 --wear-rate-cv 0.25 \
  --out-dir outputs/rb_y_16s/native_health_ensemble_100
```

This has two deliberately separate controls. At `0` completed dances all 100
processes are exact replicas: this is a deterministic regression gate, and
therefore they must have the same physical outcome. At worn checkpoints,
each virtual robot receives an independent lognormal multiplier for the
accelerated joint-wear rate (mean `1.0`, CV `0.25`) while preserving the exact
initial state, policy, motion and physics. Thus the resulting completion count
is conditional parameter sensitivity, **not** a population-level G1 failure
probability. The runner writes complete traces and percentiles of joint,
action, pelvis, torso and orientation deviation into `summary.json` and
`summary.csv`.

Render all saved ensemble traces as four 4K `10x10` collages plus four
full-HD representative videos:

```bash
cd mvp_mujoco
MUJOCO_GL=egl ./run_render_native_health_ensemble.sh
```

The renderer replays saved native traces rather than rerunning the controller,
so every video corresponds exactly to the recorded trial metrics. Videos are
generated under the ensemble output directory and excluded from Git because
the high-quality evidence set is large.

Run the dense `500k`--`1M` transition sweep and create its plot:

```bash
cd mvp_mujoco
./run_native_health_transition.sh
MPLBACKEND=Agg ../dance_sim/.venv/bin/python scripts/17_plot_native_health_transition.py \
  --input outputs/rb_y_16s/native_health_transition_500k_1m/summary.json
```

The dense sweep uses common random numbers: virtual robot `i` keeps the same
wear-rate multiplier at every checkpoint, so the plotted change is due to the
wear coordinate rather than resampling the parameter ensemble.

The deploy clip is a numerically equivalent recut of the full motion interval:

```text
short clip 0.00 s  == full motion 20.50 s
short clip 8.00 s  == full motion 28.50 s
short clip 9.00 s  == full motion 29.50 s
```

The recut is not bit-identical because of export rounding: measured maximum differences are approximately `1e-4 rad` for joint position and `0.003 rad/s` for joint velocity.

Primary evidence must use one MJWarp world per process until the batch implementation passes the healthy-control quality gate.

A transmission-index audit also found that earlier worn runs applied
joint-ordered scales to actuator-array positions. The corrected implementation
maps through MuJoCo `actuator_trnid`. With that correction, exact-start tests
complete at right-knee target scales `0.8` and `0.5`, while `0.3` produces a
floor-level fall at 2.76 s. This is conditional simulator sensitivity, not a
physical lifetime prediction.

## Repository map

```text
dance_sim/          deploy-matched playback tools and lightweight assets
mvp_mujoco/         wear model, experiment runners and visualization
docs/               architecture, protocol, model and known issues
patches/            local changes required in upstream unitree_rl_mjlab
```

Read [docs/status.md](docs/status.md) before interpreting any generated result.

## Setup

The local bundle already uses `dance_sim/.venv`. For a clean machine, install upstream `unitree_rl_mjlab` at commit `1425b15`, create a Python 3.11 environment, install `mvp_mujoco/requirements.txt`, and apply:

```bash
git -C dance_sim/external/unitree_rl_mjlab apply ../../../patches/unitree_rl_mjlab_motion_start.patch
```

## Legacy MJWarp smoke test

```bash
cd mvp_mujoco
./run_batched_wear_survival.sh \
  --motion-file ../dance_sim/assets/policies/mimic/dance1_subject2_16s_faststart/params/dance1_subject2_16s_faststart.npz \
  --policy ../dance_sim/assets/policies/mimic/dance1_subject2_16s_faststart/exported/policy.onnx \
  --num-envs 1 \
  --duration 16.24 \
  --checkpoints 0 \
  --target-scale 1.0 \
  --out-dir outputs/validated_single_world_baseline
```

The run is valid only if `failed_envs == 0` and `baseline_validation == "valid"`.

## Independent paired stress tests

Use independent single-world processes for paired robustness experiments:

```bash
cd mvp_mujoco
./run_independent_trials.sh \
  --trials 10 \
  --checkpoints 0 \
  --devices cpu
```

Multiple CPU worker processes may be requested with `--devices cpu,cpu,...`.
GPU execution remains diagnostic until it passes equivalence against the CPU
reference. Every trial runs its own healthy control before worn checkpoints
with the same seed. A failed healthy control invalidates the pair.

## Scientific scope

Quest/D415 pose backend installation and measured latency: [FAB-L notes](handshake/FAB_L_RU.md).

Physics-based tracking of teleoperation references: [assessment](handshake/PHYSICAL_TRACKING_RU.md).

Live Quest dashboard with a general physical tracker: [local launch](handshake/LIVE_PHYSICS_RU.md).

SONIC, TWIST2 and ProtoMotions controller checks: [results and runtime](handshake/CONTROLLER_COMPARISON_RU.md).

Adaptive live reference timing and hot delay changes: [measured behaviour](handshake/ADAPTIVE_DELAY_RU.md).

The current `alpha` is an intentionally accelerated and uncalibrated coefficient. Current repetition counts are integration stress-test coordinates, not predictions of physical G1 lifetime. See [docs/math_model.md](docs/math_model.md) and [docs/experiment_protocol.md](docs/experiment_protocol.md).

2026-11-28 IK recovery: fixed conflicting GMR arm bounds versus sorter/physical G1 Rev1 bounds in body-only mode, and removed rejected-frame early exits that skipped Quest commands/rendering. Actual failed frame (shoulder1.1563rad versus legacy upper1.149rad) solved three times after correction. Regression test reproduces old infeasibility. Physical world was not restarted. See handshake/WORLD_RU.md, IK TARGET REJECTED section.

2026-11-28 Quest interaction update: normal SONIC planner gait restored as default; explicit CARRY toggle blends upper-body references over0.8s. Added whole-simulation PAUSE/RESUME, HMD yaw/pitch FPV and optional head-heading steering while translating in CARRY. UI: overview above a larger central1280x720 FPV, side columns of controls. Fresh launches start paused. Actual MuJoCo pause preserved qpos/qvel/ctrl/time exactly; 19 focused tests pass. Two-house CPU mode-switch/pause probe:362 control steps,7.24 simulated seconds,0falls/0warnings. Wi-Fi APK install verified; headset visual acceptance pending wearer. Details: handshake/WORLD_RU.md.

2026-11-28 pinch input follow-up: updated TinyUI device press-edge dispatch independently of previous target; distinct controller IDs; noninteractive video panels excluded from ray tests; rectangular button hit bounds and visible hover; hand pinch hysteresis plus G1Input/G1Pinch/click diagnostics. APK built and installed over Wi-Fi. Physical scene remains paused and was not restarted. Wearer has not tried the update yet; actual pinch acceptance pending. SDK diff saved in patches/quest_tinyui_pinch.patch.

2026-11-29: добавлен единый локальный запуск Quest + D415: `sh run.sh` (FAB, sorter, fullbody, SONIC world, два видеопотока, открытие приложения через ADB). Ctrl+C завершает всю сессию; логи сохраняются отдельно. Проверены синтаксис и зависимости через `sh run.sh --check`; полный повторный запуск не выполнялся после просьбы остановить GPU. Инструкция: handshake/RESUME_SESSION_RU.md.

2026-11-29: актуальная инструкция Quest + D415: [handshake/QUEST_TELEOP_RU.md](handshake/QUEST_TELEOP_RU.md). Описаны запуск одной командой, управление, два reset, окружения, логи и фактические ограничения.

2026-11-29: добавлен расширенный MuJoCo-квартал из MolmoSpaces и 14 CC0-моделей Grab3D: четыре разные планировки, кафе, входной зал с разными механизмами дверей, мастерская, машины и грузовой вагон. Физика механизмов и визуальное наливание проверены отдельно; открытие и захват руками робота пока не подтверждены. Инструкция: handshake/DISTRICT_RU.md.

2026-11-29: добавлена офлайн-карта Leaflet 1.9.4 с планировками из файлов сцены, подписями мест, масштабом и живой XY/yaw позицией из физики. Отдельная панель Quest справа от FPV; интерактивная страница на localhost:8766. Автопилот не добавлялся. Документация: handshake/MAP_RU.md.

2026-11-29: в отдельной ветке experiment/g1-map-autopilot подготовлен симуляционный автопилот: python-pathfinding A*, коллизионная карта MuJoCo, pure pursuit и прежняя SONIC-политика. Четыре физических сценария завершены без падений; обход машины с нулём контактов. Выбор цели мышью и нативная сборка выбора взглядом подготовлены; фактический тест в Quest отложен до завершения текущего теста пользователя. Документация: handshake/AUTOPILOT_RU.md.


### 2026-12-01: снижение лишней нагрузки браузерного FPV

Кэш индексов собственных визуальных геометрий головы заменяет полный обход сцены при каждом FPV-кадре. Проверяются перестановка и исчезновение геометрий; маски коллизий не меняются. Для CPU-планировщика SONIC отключено активное ожидание потоков ONNX Runtime. Частоты физики и политик сохранены. Девять unittest-проверок (scene_geom_hider, session_camera, desktop_lan, desktop_npc, npc_native) прошли. Изменения вступают в силу при следующем запуске; прирост скорости общего мира пока не измерен. Галерея 60 навыков: http://127.0.0.1:8792/ (28 танцев, 27 карате, 5 дополнительных).


### 2026-12-01: GPU-планировщик спортивного мира

`sports.sh` задаёт `G1_PLANNER_DEVICE=cuda`: общий экземпляр весов и блокировка вызовов для Quest, NPC и ПК, независимые контексты Navigation. Откат: `G1_PLANNER_DEVICE=cpu sh sports.sh`. Текущая сессия не обновляется автоматически. CPU остаётся базовым значением при прямом запуске Python.

Изолированная проверка на работающем ноутбуке: CPU-планировщик 70–115 мс после первого вызова, CUDA 21–26 мс; первый CUDA-вызов 286 мс. Три команды (режимы 0/2/3, скорости 0/0.7/1.8), random_seed=11: максимальное расхождение CPU/CUDA 3.86e-5, по 44 кадра. Это проверка трёх входов, не всех траекторий.

`G1_PLANNER_DEVICE=cuda OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m handshake.check_cuda_navigation`: один G1, 20 с, MuJoCo 3.5.0, physics_dt=.004, control_dt=.02, без возмущений. Минимальная высота корня .7455 м, предупреждений 0, состояния конечны, два клиента общего планировщика дали одинаковые результаты. Провал теста: высота <.5 м, предупреждение, неконечное состояние или расхождение параллельного запроса >1e-5. Проверяется ходьба, а не качество остановки. SHA256 планировщика 39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea. Метрики: handshake_runs/cuda_navigation/. Два теста выбора провайдера и семь тестов Navigation прошли; до этого прошли 16 проверок навигации, FPV и LAN. Прирост общей частоты полного города ещё не измерен.


### 2026-12-01: пакетные референсы и проверка выноса на .109

`LocalGestureReference.at_many` вызывает пакетный интерфейс базовой навигации один раз, затем вычисляет жесты над массивом. Скалярный путь сохранён для проверки; тесты сравнивают начало/конец жеста, пределы суставов и переключение планов. `G1 Moves` повторно использует преобразованный референс текущего кадра, не пересчитывает его для observations и termination. Состояние симуляции, политики и частоты не меняются. Новые функции требуют следующего запуска; работающий мир не перезапускался.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m handshake.check_gesture_batch`: 600 повторов, первые 50 исключены, seed=42 для тестовых данных; десять скалярных кадров median .966 мс / p95 1.117 мс, пакет .166 / .205 мс. Это микробенчмарк, а не FPS города. Тест кэша reference сравнивает оригинальное преобразование на кадрах 0/0/1/2/0 без изменения полей мира.

Короткий cProfile (70 control steps, .004 physics_dt, компактный спортивный состав, 2 PC-аватара, без рендера и NPC-чата, CUDA): 2.279 с, внутри mj_step .979 с, Crowd.prepare .793 с. На пользовательском мире наблюдались 28.3 Гц, стадии 2.46/15.07/15.80 мс. Цель 50 Гц не достигнута.

Проверенные, но не включённые варианты:
- CPU вместо CUDA для SONIC encoder+decoder: 7.90 против .99 мс median, 55 входов seed=42; хуже.
- CUDA Graphs с фиксированным IO по [документации ORT](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#using-cuda-graphs-preview): изолированные outputs совпали, 20 с ходьбы прошли с тем же конечным состоянием (4.32 против 6.05 с wall), но короткий городской профиль занял 2.939 с против 2.279 с. Конкурирующая работа GPU и разное время замеров мешают считать это контролируемым сравнением. Производственный адаптер не оставлен.
- Временное закрепление рендера/физики на P-ядрах: 26.87 против 27.13 Гц median в двух шестисекундных окнах, прежние affinity восстановлены. Недостаточно для включения.

Сервер alpc@192.168.0.109: Ryzen 5 5500, RTX 3060, V100. ICMP median около .17 мс (5 пакетов); в .venv-remote-voice найден ORT CUDA. Планировщик проверен отдельным SSH-stdio процессом на RTX 3060: первый запрос 378 мс, последующие 23.1–24.1 мс вместе с JSON/SSH, конечные массивы 44×36, конечны. Это не подключённый production offload и не проверка численной эквивалентности remote/local. Скопированы веса и probe worker в ~/.cache/g1-policies/sonic-low-latency на сервере; процесс завершён, порты не открывались, существующие сервисы не менялись. Полная физика осталась локальной. Артефакты: handshake_runs/performance_20261201/.

Для дальнейшего достижения 50 Гц нужен отдельный проект управления физическими зонами: учёт всех наблюдателей, видимости/границ контактов, сохранение полного состояния и проверенные переходы. Простое отключение политики у невидимого динамического тела не реализовано, поскольку оно не останавливает расчёт физики и может привести к падению.


### 2026-12-01: 50 Гц на простой сцене подтверждены

`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m handshake.check_simple_rate`. Один физический G1 на полу, SONIC CUDA, GPU-планировщик, physics_dt=.004 (250 Гц), управление .02 (50 Гц), без NPC/видео/сетевых клиентов. random_seed планировщика 11, без возмущений, MuJoCo 3.5.0.

Без ограничения: 10 с симуляции за 3.596 с, 139.05 управляющих шагов/с, RTF 2.781. С заданной частотой: 20 с симуляции за 20.00008 с, 49.9998 Гц, пропусков дедлайна 20 мс — 0/1000; median работы 4.47 мс, p95 10.28 мс, максимум 14.45 мс. Падений/предупреждений/ошибок планировщика нет, состояния конечны, минимальная высота корня .7386 м в paced-прогоне. Синхронный планировщик в unlimited и асинхронный в paced — это разные режимы, а не парное сравнение оптимизаций. Загрузка моделей исключена из замера. Артефакт: handshake_runs/simple_rate/metrics.json с хешем планировщика. Критерий текущего smoke: отсутствие падения, предупреждений, неконечных состояний и ошибки планировщика; deadline_misses записываются отдельно. Это подтверждает 50 Гц на простой сцене, не на полном городе с рендером.


### 2026-12-01: простой G1 с двумя видеопотоками Quest

Живой запуск через physical_live: один G1 с Inspire на полу, SONIC CUDA, GPU-планирование, physics_dt=.004, control_dt=.02; без NPC/D415. Штатные renderer и send_quest_video: третье лицо 400×720 и FPV 1280×720, оба отправлены как JPEG 1280×720 по Wi-Fi на Quest, по 25 FPS. Первые 5 с — прогрев, следующие 25 с — замер. Физика median 49.984 Гц, минимум секундных окон 49.948 Гц, падений нет. В конце окна оба потока подтверждали декодирование всех 620 отправленных кадров, скорость около 24.65 FPS. Однако XR uploads отставали, upload_age около 3.57 с, appFrames=13; визуальная плавность в надетом Quest этим замером не подтверждена. Сцену оставили работающей для проверки оператором. Это не полный городской pipeline и не камера D415.

Метрики: handshake_runs/simple_video/metrics.json, логи world/third/fpv/controls в той же папке. Воспроизведение после остановки текущего мира: `python -m handshake.check_simple_video`; нужен установленный APK, ADB-подключение и Quest 10.42.0.119. Первые 30 с задаётся ходьба .4 м/с; далее сцена остаётся запущенной до Ctrl+C. Не устанавливает APK. Файл репозитория обобщён из выполненного временного supervisor: выбор ADB serial и flock добавлены, синтаксис проверен, повторно работающая сессия ради проверки не перезапускалась.


### 2026-12-01: поэтапный замер города и NPC

[Отчёт по производительности](handshake/PERFORMANCE_LADDER_RU.md) содержит 11 конфигураций и повторы. Пол/дом/город без NPC: 50 Гц; город с 3 пешеходами и 2 боксёрами: 50 Гц. Патрули и Microduck: 47–50 Гц. Добавление 4 G1 Moves: 40.54/40.89 Гц; HUSKY: около 39 Гц; один активный ПК-аватар с серверной камерой: 34.18, два: 31.30 Гц. Во всех случаях включены два видеопотока Quest по 25 FPS, штатная физика .004 и управление .02. D415/оценка позы/диалоги отключены. ПК-клиенты синтетические с heartbeat, браузерный decode не измерялся. Ошибочные подготовительные прогоны исключены и помечены в артефактах.

Воспроизведение: `python -m handshake.check_world_stages --window 15` при остановленном мире и открытом Quest. Скрипт перезапускает отдельные диагностические сцены, не меняет production-состав NPC. Исправлено растягивание вертикального видеокадра в send_quest_video: сохранение пропорций с полями. Проверены изображение и пять тестов (video_aspect, world_stage_worker, scene_geom_hider). Тестовые процессы после серии остановлены.


NPC focus fix (2026-12-01): read composed resident metadata from `world_info.district.residents`; the previous top-level lookup produced an empty dialogue catalog. Verified with 8 catalog/attention tests. An already running world needs restart to load this fix.


2026-12-01 — Исправлена озвучка первого NPC-приветствия в Quest: native TALK запрашивает speak_greeting, сервер возвращает WAV и generation, приложение воспроизводит его тем же плеером, что ответы. Добавлены аудиофокус, усиление тихого PCM с ограничением пика и последовательная отмена перед записью. Проверки: 23 теста, сборка APK, две реальные локальные ASR→LLM→TTS реплики на .109 без fallback; APK установлен в подключённый Quest. Пользователь уточнил: последующие реплики и ранее озвучивались, молчало только приветствие. Слышимость нового приветствия в шлеме пока не подтверждена пользователем.


### 2026-12-01: пауза изолированных спортивных площадок

[Описание зон и ограничений](handshake/ZONE_ACTIVITY_RU.md). G1_ZONE_ACTIVITY=1 по умолчанию в run.sh/multiplayer.sh (sports.sh наследует). Дальние скрытые площадки приостанавливают физику, политики и локальное время; учитываются все игроки, реальные позиции камер и внешние динамические объекты. Позиции не перезаписываются, сохранённые скорости восстанавливаются перед продолжением. Неподдерживаемая модель или неожиданное пробуждение возвращают обычную активную симуляцию. Патрули, Go2 с сальто и OmniXtreme пока не отключаются.

41 целевой тест прошёл. CPU-прогоны настоящих танцевальной политики, пары боксёров и Microduck: по 30 активных секунд, по 19 пауз, нулевой дрейф qpos во время паузы и точное восстановление скорости, без падений/предупреждений. Полный город на CPU: 14 симуляционных секунд, пробуждение площадок второй камерой, без termination/падений/предупреждений. Новая система наблюдается в текущей телеметрии, но управляемый замер FPS с Quest не выполнен: пользователь предпочёл самостоятельно перезапустить сессию. Отключение: G1_ZONE_ACTIVITY=0 sh sports.sh.


2026-12-01 — Quest: NPC TALK включает разговор с автоматическими репликами, 3 с тишины отправляют WAV; начало речи останавливает NPC и отменяет предыдущую генерацию. SEND NOW — досрочная отправка; END/пауза/фон выключают микрофон. Эхоподавление Android и сверка с PCM ответа; серверные generation fences защищают от старых ответов. 40 targeted tests и Gradle build прошли. Модели/ASR/TTS остаются на .109. Подробности и ограничения: handshake/NPC_REMOTE_VOICE_RU.md, раздел «Автоматические реплики». Акустическая проверка в Quest с человеком пока не выполнена.


### 2026-12-01: пригибания при беге и HUSKY

[Разбор и результаты](handshake/GAIT_AND_SKATE_FIX_RU.md). Выбор gait теперь соответствует диапазонам исходного SONIC: RUN от 2.5 м/с; возвращён штатный seed 1234 вместо 11. CUDA-прогоны G1 с Inspire: по 20 с на команды 2.4/2.8 м/с, минимум высоты корня после разгона .724/.700 м, без кадров ниже .65 м, падений и предупреждений. CPU-прогоны и 14 с города с NPC тоже прошли.

Восемь геометрий скейтборда теперь видны при штатной маске городского рендера; физические свойства сохранены. Центр площадки перенесён с (16,68) на (20,68), край x=6 с зазором 1.3 м от тротуара; карта и навигационные границы обновлены. На новом месте HUSKY прошёл 360 с и 6.229 круга, без падений/предупреждений, моторное усилие колёс 0. Пройдено 38 целевых тестов и 13 тестов карты/навигации; 3 дополнительные проверки пропущены окружением. Изображение доски проверено. Текущий мир не перезапускался; изменения применяются при следующем запуске.


2026-12-01 — Самоописание NPC привязано к подключённым контроллерам (`npc_identity.py`). Общая фраза «можешь только разговаривать» заменена различением навыков тела и команд через диалог. Go2-акробат знает про сальто назад/возврат/отдых; обычный Go2, Husky, G1 Moves, боксёры, бегун, Microduck, OmniXtreme и визуальные персонажи получают разные факты. Local/API используют общий контекст; FAQ тоже учитывает собственные навыки. Реальная qwen38-fable:q5 на .109 проверена пятью вопросами: акробат подтвердил сальто, отказался обещать выполнение по голосу, другой Go2 не присвоил сальто; после уточнения визуальной роли тренер верно сообщил об отсутствии физического бокса. API-контракт проверен mock без платных вызовов. 35 targeted tests passed. Сервер .109 обновлён, мир не перезапускался. Код crowd добавляет свежие mode/attempts/fallen/clip/cycles в подписанный каталог; эта новая телеметрия начнёт поступать после следующего запуска мира, до этого NPC не знает текущую фазу и не должен её придумывать.


2026-12-01 — Дополнена проверка всех авторских NPC: боксёрские роли, физические танцоры G1 Moves, визуальные танцоры, тренер, бармен, все дополнительные роботы и Go2-площадки имеют отдельные карточки. Реальная модель при первом прогоне приписала танцору сальто; поэтому явные вопросы «кто ты/что умеешь» теперь отвечаются непосредственно по карточке навыков в обоих backend, без генерации новых способностей моделью. Восемь ролей перепроверены через рабочий backend на .109; 37 targeted tests прошли, включая полный roster и отсутствие вызова модели для прямого списка навыков. Свободный диалог остаётся генеративным, ошибки в нём не исключены. Обновление развёрнуто на .109 без перезапуска мира.


### Быстрый спортивный профиль: 1 декабря 2026

[Измерения, запуск и ограничения](handshake/PERFORMANCE_45HZ_RU.md): 47,54 Гц вдоль улицы и 49,80 Гц в спортивном квартале с двумя TCP-видеопотоками, без падений. `sh sports.sh` по умолчанию использует только Quest, предел симуляции NPC 40 м и планировщик на RTX 3060 сервера .109 с локальным fallback. Физический шаг .004 и исходные FP32-политики сохранены. Частота картинки и частота физики измеряются отдельно; минимум 45 Гц во всех местах не гарантируется.


2026-12-01 — Подготовлен авторазговор по Quest focus (мир уже удерживает взгляд 1 с). Java G1GazeTalkGate делает одну попытку на встречу со взглядом, не переоткрывает после END, разрешает повтор после потери фокуса 1.5 с; разрешение микрофона по-прежнему необходимо. Новый клиент требует stop_before_talk: сервер создаёт WAITING сессию, мир применяет команды остановки через существующие контроллеры, подтверждает низкую скорость 0.4 с, только после этого `/api/greeting` озвучивает приветствие и клиент открывает микрофон. Pending можно отменить через END. Нет записи qpos/qvel, внешних сил, усыпления видимого NPC или остановки управления в воздухе. Поддержаны команды остановки SONIC пешеходов/бегуна, дополнительных пешеходов, Microduck и Go2-акробата; последний завершает полёт и не начинает новое сальто, таймеры отдыха/возврата сохраняются. У визуальных персонажей приостанавливается только воспроизведение движения. Бокс, G1 Moves, OmniXtreme и Husky не имеют здесь квалифицированного перехода в спокойный режим: новый строгий клиент явно отклоняет разговор с ними вместо речи во время продолжающегося навыка. Это оставшаяся часть запроса, а не поддержка остановки всех NPC.

54 targeted tests passed (Java gaze/turn/echo harness, signed WAITING→ready handshake, no greeting before ack, flight completion without retrigger, NPC/Quest/LAN/crowd/Microduck/Husky checks). Gradle build и скан APK на проектный ключ прошли. Backend и gateway на .109 обновлены обратно совместимо. Новый APK собран, но ещё НЕ установлен; текущий мир НЕ перезапускался, новая остановка в живой сцене НЕ проверена. Нужен согласованный перезапуск мира и установка подготовленного APK. Новое поведение не объявляется работающим в текущем старом запуске.
