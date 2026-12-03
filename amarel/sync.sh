#!/bin/bash
# Push the walking training code to Amarel (~/dog-sim) through the ocproxy tunnel (ssh alias "amarel"),
# or pull results back with: amarel/sync.sh pull <path under results_walk/> (e.g. "ppo/gpu_123_1",
# "babble/run0", "worldmodel/run0", "imagine_ppo/run0")
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${1:-push}" = pull ]; then
  p="${2:?path under results_walk/}"
  mkdir -p "results_walk/$(dirname "$p")"
  rsync -az --exclude checkpoints "amarel:dog-sim/results_walk/${p}" "results_walk/$(dirname "$p")/"
  exit 0
fi
rsync -az --relative requirements-walk.txt walk_model.py walk_sensors.py walk_mjx_env.py walk_train.py \
    walk_worldmodel.py walk_babble.py walk_imagine_env.py walk_imagine_ppo.py \
    amarel/setup_env.sh amarel/walk_gpu_smoke.slurm amarel/walk_train.slurm amarel/walk_mbrl.slurm amarel:dog-sim/
