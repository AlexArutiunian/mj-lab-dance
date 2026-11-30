#!/bin/sh
# Small background checks only: no renderer, camera, training or CUDA context.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
npc_python="${G1_NPC_PYTHON:-/home/al/.venvs/fab-l/bin/python}"
nice -n 15 "$npc_python" -m handshake.prepare_npc_policies
nice -n 15 "$npc_python" -m handshake.check_npc_batch
nice -n 15 "$npc_python" -m handshake.check_npc_policies --seconds 5 --dt .004
nice -n 15 "$npc_python" -m handshake.check_extra_npcs --seconds 16 --stunts
nice -n 15 "$npc_python" -m handshake.check_backflip_cpu --attempts 3
nice -n 15 "$npc_python" -m unittest discover -s handshake/tests -p test_scene_assets.py
