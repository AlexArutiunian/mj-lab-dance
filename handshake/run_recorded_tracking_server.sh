#!/usr/bin/env bash
set -euo pipefail
# Isolated experiment; never overwrites boxing/dance runs or policies.
experiment_dir=/mnt/data/home/arutiunyan_ag/quest_physical_tracking_20261128
training_repo=/mnt/data/home/arutiunyan_ag/neurohumanoid_RL_dance_train/unitree_rl_mjlab
training_python=/home/arutiunyan_ag/miniconda3/envs/unitree_rl_mjlab/bin/python
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl OMP_NUM_THREADS=4 WANDB_MODE=disabled
cd "$training_repo"
export PYTHONPATH="$training_repo${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=timestamp,index,name,temperature.gpu,memory.used,utilization.gpu \
  --format=csv -l 60 > "$experiment_dir/gpu.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
if [ ! -s "$experiment_dir/motion.npz" ]; then
"$training_python" scripts/csv_to_npz.py --robot g1 \
  --input-file "$experiment_dir/reference_g1_xyzw_50fps.csv" \
  --output-name "$experiment_dir/motion.npz" --input-fps 50 --output-fps 50 --device cuda:1
fi
"$training_python" scripts/train.py Unitree-G1-Tracking \
  --motion-file "$experiment_dir/motion.npz" --gpu-ids '[1]' \
  --env.scene.num-envs 512 --agent.max-iterations 2 \
  --agent.logger tensorboard --agent.experiment-name quest_record2_smoke --agent.run-name smoke
"$training_python" scripts/train.py Unitree-G1-Tracking \
  --motion-file "$experiment_dir/motion.npz" --gpu-ids '[1]' \
  --env.scene.num-envs 512 --agent.max-iterations 5000 \
  --agent.logger tensorboard --agent.experiment-name quest_record2_tracking --agent.run-name initial_5k
