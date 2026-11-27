# Два робота G1: бокс и управление с клавиатуры

Этот режим запускает две одинаковые boxing tracking-policy в одном мире
MJLab/MuJoCo. Роботы имеют общую контактную физику и могут физически
взаимодействовать друг с другом.

Модель и motion-файл не хранятся в Git. Для запуска нужны:

- checkpoint обученной policy в формате `.pt`;
- ретаргетированная траектория G1 в формате `.npz`;
- установленное окружение `dance_sim/.venv` и зависимости проекта.

## Интерактивный режим

```bash
cd dance_sim
PYTHONPATH=external/unitree_rl_mjlab \
  .venv/bin/python scripts/two_player_boxing_mjlab.py \
  --checkpoint /path/to/model.pt \
  --motion /path/to/motion.npz \
  --control-hz 25 \
  --move-force 40 \
  --turn-torque 16 \
  --opponent-phase-offset-s 2.5
```

Управление:

| Игрок | Вперёд/назад | Поворот |
|---|---|---|
| 1 | `W` / `S` | `A` / `D` |
| 2 | `↑` / `↓` | `←` / `→` |

Состояние клавиш опрашивается через X11. Воздействие применяется только пока
клавиша физически удерживается. `Space` ставит симуляцию на паузу, `Enter`
перезапускает сцену.

`--opponent-phase-offset-s` сдвигает вторую копию motion во времени. Например,
`2.5` запускает правого робота на 2,5 секунды дальше по циклу, поэтому две policy
исполняют одну боксёрскую траекторию несинхронно.

Режим `25 Hz` предназначен для интерактивной работы в реальном времени на
одном GPU. Он согласованно использует каждый второй кадр исходной траектории и
шаг среды 40 мс. Исходный режим 50 Hz доступен через `--control-hz 50`, но на
ноутбучной RTX 3080 Ti два робота работали примерно с RTF 0.55.

## Запись общей физической сцены

```bash
PYTHONPATH=external/unitree_rl_mjlab MUJOCO_GL=egl \
  .venv/bin/python scripts/capture_two_robot_contact_mjlab.py \
  --checkpoint /path/to/model.pt \
  --motion /path/to/motion.npz \
  --out /tmp/two_robot_trace.npz \
  --separation 0.85 \
  --inward-force 12 \
  --steps 500

MUJOCO_GL=egl .venv/bin/python scripts/render_two_robot_contact_trace.py \
  --trace /tmp/two_robot_trace.npz \
  --out /tmp/two_robot_boxing.mp4
```

`capture_two_robot_contact_mjlab.py` создаёт два G1 внутри одного solver world,
с отдельными observation/action groups и общей контактной физикой. Это не два
независимых rollout и не монтаж двух записей.

## Ограничение

Policy обучена отслеживать боксёрскую траекторию, а не выполнять locomotion
commands. Клавиши добавляют ограниченные внешние силы и моменты к торсу. Для
естественных управляемых шагов нужна отдельная locomotion-policy или обучение
политики с командами линейной и угловой скорости.
