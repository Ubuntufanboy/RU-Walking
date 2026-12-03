#!/bin/bash
# Full PPO run: 4096 envs, 300M steps (walk_train.py --preset gpu), ~35k steps/s on an L40S/A100.
# Auto-resumes from its latest checkpoint if a transient GPU OOM kills training (up to 5 attempts).
# Resume a previous job: sbatch --export=ALL,RESTORE=<ckpt dir>,STEPS=<remaining> amarel/walk_train.slurm
#SBATCH --job-name=walk-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere|adalovelace
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --time=24:00:00
#SBATCH --output=%x.%j.out
set -uo pipefail
nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=utilization.gpu,memory.used --format=csv -l 120 > gpu_util.$SLURM_JOB_ID.csv &
cd $HOME/dog-sim
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# Fixed split: JAX preallocates 40% of the GPU, MuJoCo Warp (CUDA graphs, per-step collision scratch) gets the rest.
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 PYTHONUNBUFFERED=1
REMAIN=${STEPS:-300000000}
R=${RESTORE:-}
for attempt in 1 2 3 4 5; do
  OUT=results_walk/ppo/gpu_${SLURM_JOB_ID}_$attempt
  echo "=== attempt $attempt: $REMAIN steps, restore '${R}' -> $OUT"
  $HOME/venvs/walk/bin/python walk_train.py --preset gpu --out $OUT --num-timesteps $REMAIN ${R:+--restore $R} && exit 0
  last=$(ls -d $OUT/checkpoints/0* 2>/dev/null | tail -1)
  if [ -n "$last" ]; then
    REMAIN=$((REMAIN - 10#$(basename $last)))
    R=$HOME/dog-sim/$last
  fi
  [ "$REMAIN" -gt 0 ] || exit 0
done
exit 1
