# Захват скелета RealSense D415

Запуск из корня репозитория:

```bash
/home/al/.venvs/handshake-capture/bin/python -m handshake.capture_skeleton \
  --model /home/al/.cache/handshake-capture/pose_landmarker_full.task
```

В окне `D415 skeleton`: R начинает запись, повторное R сохраняет её;
Q или Escape завершает программу и сохраняет незавершённую запись.
Файлы находятся в `handshake_runs/capture/`.

Записываются 33 landmarks MediaPipe, visibility/presence, координаты
из совмещённой карты глубины в метрах, отдельная оценка model world,
host monotonic timestamps и timestamps камеры. Оси камеры: X вправо,
Y вниз, Z от камеры. Пропуски глубины обозначаются NaN.
Landmarks на поверхности тела не являются точными центрами суставов.

Этот этап даёт запись человеческих точек и 2D-просмотр. Фиксация длин
костей, восстановление локальных вращений, BVH и слияние с Quest
требуют следующего этапа обработки. Текущие NPZ не являются готовым
референсом для физического трекинга G1.
