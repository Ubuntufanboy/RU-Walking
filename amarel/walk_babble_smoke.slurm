#!/bin/bash
# Warp-backend dry run of walk_babble.py, small scale: checks compile, throughput, memory, and
# reports data-quality diagnostics before committing to the full 4096x500 collection (the Warp
# path is otherwise untested -- the local smoke tests only exercise the jax/CPU backend).
#SBATCH --job-name=walk-babble-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere|adalovelace
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --time=00:30:00
#SBATCH --output=%x.%j.out
set -euo pipefail
nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=utilization.gpu,memory.used --format=csv -l 30 > gpu_util.$SLURM_JOB_ID.csv &
cd $HOME/dog-sim
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 PYTHONUNBUFFERED=1
$HOME/venvs/walk/bin/python walk_babble.py --impl warp --n-envs "${BABBLE_ENVS:-256}" \
    --n-steps "${BABBLE_STEPS:-100}" --chunk-steps "${CHUNK_STEPS:-50}" \
    --out results_walk/babble/smoke_$SLURM_JOB_ID/data.npz
