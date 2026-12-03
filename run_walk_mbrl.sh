#!/bin/bash
# run_walk_mbrl.sh — local CPU smoke driver for the babble -> world model -> PPO-in-imagination
# pipeline (see amarel/walk_mbrl.slurm for the real-scale Amarel run). Tiny end-to-end pass,
# same philosophy as run_walk.sh's verification ladder: catch wiring bugs before spending GPU time.
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PY=.venv-walk/bin/python
mkdir -p logs results_walk/babble/smoke results_walk/worldmodel/smoke results_walk/imagine_ppo/smoke

$PY walk_checks.py 8a 2>&1 | grep -v "^W0\|^I0" | tee logs/walk_checks_8a.log

$PY walk_babble.py --impl jax --n-envs 4 --n-steps 40 --seed 0 \
  --out results_walk/babble/smoke/data.npz 2>&1 | tee logs/walk_babble_smoke.log

$PY walk_worldmodel.py --data results_walk/babble/smoke/data.npz --K 2 --hidden 32 --depth 2 \
  --epochs 3 --batch-size 64 --ms-epochs 1 --ms-horizon 4 \
  --out results_walk/worldmodel/smoke/model.npz 2>&1 | tee logs/walk_worldmodel_smoke.log

$PY walk_imagine_ppo.py --preset smoke --wm results_walk/worldmodel/smoke/model.npz \
  --babble results_walk/babble/smoke/data.npz --out results_walk/imagine_ppo/smoke \
  2>&1 | grep -v "^W0\|^I0" | tee logs/walk_imagine_ppo_smoke.log

$PY walk_rollout.py --policy ppo:results_walk/imagine_ppo/smoke --amp 0.03 --seed 0 --seconds 2 \
  --out results_walk/rollout_imagine_smoke.npz 2>&1 | tee logs/walk_rollout_imagine_smoke.log

echo "ALL DONE -- smoke pipeline wired correctly (rewards will be nonsense at this scale)"
