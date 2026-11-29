# FAB-L: установка и ускорение

Окружение: `/home/al/.venvs/fab-l`. Исходники FAB:
`/home/al/Github/FAB`, commit `ddaa0329a25b5eb01afa16851855b6ad3bea00a0`.
Используется существующий PyTorch 2.14.1+cu130 из окружения dance_sim.
Вес FAB-L находится в `~/.cache/fab/weights/fab-l/model.pt`.
SHA256: `83531ac15212feb72aec8ba520e3e7bb19493e2263867bde1bf06d828a17fc6d`.

Конфиг SAM 3D Body получен из публичной копии
https://huggingface.co/mingjiexie/sam-3d-body-dinov3/blob/main/model_config.yaml.
Его Git blob `c43c46e52f41c76094a6fdfe12aee0348213a82b` совпадает
с опубликованными метаданными оригинала facebook/sam-3d-body-dinov3.
Происхождение сохранено в `~/.cache/fab/sam-3d-body-dinov3/config_provenance.json`.

## Измерения на записи

RTX 3080 Ti Laptop, режим MHR 70 суставов и G1 head, без дополнительного
SMPL fit. Параллельно работал прежний live pipeline.
Обычный PyTorch: медиана 286.8 мс, 3.49 FPS, 8 кадров.
Компиляция PyTorch: медиана 115.6 мс, 8.65 FPS, 20 кадров.
TensorRT BF16: 40.97 мс, 24.41 FPS, 40 кадров, p95 42.24 мс.
Повтор на тех же 20 кадрах, что и compiled baseline: 40.90 мс, 24.45 FPS.
Средняя абсолютная разница XYZ суставов 2.50 мм, максимальная компонента
15.19 мм; для G1 q средняя 0.00249 рад, максимальная 0.02734 рад.
Это сравнение с compiled PyTorch, не с физическим ground truth.
Это скорость обработки отдельных кадров после прогрева, не FPS в Quest.
Метрики: `handshake_runs/fab_l/record2_{eager,fast}/metrics.json`.

## TensorRT

Установлен TensorRT 11.4.0.106. Движок собирается локально для данной GPU:

```bash
cd /home/al/Github/FAB
export PATH=/home/al/.venvs/fab-l/bin:$PATH
bash scripts/build_engines.sh \
  --images /home/al/Github/mj-lab-dance-handshake/handshake_runs/retarget_audit/source \
  --model fab-l --batches '' --no_detector
```

Сначала выполняется экспорт с проверкой согласованности ONNX и PyTorch,
затем сборка BF16 движка для одного человека. Детектор пока остаётся PyTorch.
Наличие установленного TensorRT само по себе не означает ускоренный инференс.
В повторном замере нужно проверить поле `backend` и задержки.

На текущем PyTorch штатная оптимизация ONNX занимала более 19 минут.
Локальная правка `patches/fab_fast_export.patch` отключает её при экспорте
(base commit указан выше). Сам экспорт прошёл численную проверку.
Затем `prepare_fab_onnx.py` выполняет ORT BASIC constant folding, восстанавливает
формы тензоров и заменяет статические sequence операции на Split/Identity.
Шесть ScatterND-add заменены штатной FAB реализацией с проверками суммирования
повторяющихся индексов; максимальная ошибка этих проверок меньше 1e-6.

```bash
cd /home/al/Github/mj-lab-dance-handshake
export PYTHONPATH=/home/al/Github/FAB:$PWD
/home/al/.venvs/fab-l/bin/python -m handshake.prepare_fab_onnx \
  ~/.cache/fab/engines/nvidia-geforce-rtx-3080-ti-laptop-gpu/fab-l/work/m1/body.onnx
cd /home/al/Github/FAB
/home/al/.venvs/fab-l/bin/python -m fab.trt_build build \
  --onnx ~/.cache/fab/engines/nvidia-geforce-rtx-3080-ti-laptop-gpu/fab-l/work/m1/body-trt-compatible.onnx \
  --out ~/.cache/fab/engines/nvidia-geforce-rtx-3080-ti-laptop-gpu/fab-l/body-m1.engine \
  --prec bf16 --scope fullbb_all
```

Движок собран за 109 с. Метрики: `handshake_runs/fab_l/record2_trt/metrics.json`,
сравнение точности: `record2_trt_matched/precision_comparison.json`.

```bash
cd /home/al/Github/mj-lab-dance-handshake
/home/al/.venvs/fab-l/bin/python -m handshake.fab_recordings \
  --source handshake_runs/instanthmr/20261128-111251-598496.npz \
  --out handshake_runs/fab_l/record2_trt --start 4 --end 18 --limit 40 --fast
```

`handshake/run_fab_l.sh` подготовлен для live capture. Не запускать
одновременно с другим владельцем D415. До замера движка FAB не заменяет
работающий capture. Изображения используются локально и не публикуются.
