#!/bin/bash
# GPU smoke test: Warp backend at the full 8192 envs, ~10M steps. Checks compile, throughput and memory.
#SBATCH --job-name=walk-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere|adalovelace
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --time=00:45:00
#SBATCH --output=%x.%j.out
set -euo pipefail
nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=utilization.gpu,memory.used --format=csv -l 60 > gpu_util.$SLURM_JOB_ID.csv &
cd $HOME/dog-sim
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# JAX must not preallocate: MuJoCo Warp needs its own GPU memory (CUDA graphs, mempool)
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
$HOME/venvs/walk/bin/python -c "import jax; print(jax.devices())"
$HOME/venvs/walk/bin/python walk_train.py --preset gpu --num-timesteps 10000000 --num-evals 4 \
    --out results_walk/ppo/gpu_smoke_$SLURM_JOB_ID
