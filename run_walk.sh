#!/bin/bash
# run_walk.sh — G1 walking with real contact: piezo soles, 3D LiDAR, bumpy terrain (CPU smoke pipeline).
#   verification ladder -> logged rollout (Unitree pretrained policy) -> MJX/PPO smoke -> video.
# Full training runs on Amarel: amarel/sync.sh && ssh amarel 'cd dog-sim && sbatch amarel/walk_train.slurm'
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PY=.venv-walk/bin/python
mkdir -p logs results_walk
[ -x $PY ] || { python3 -m venv --system-site-packages .venv-walk && $PY -m pip install -r requirements-walk.txt; }
[ -f assets/g1_motion.pt ] || curl -sL -o assets/g1_motion.pt \
  https://github.com/unitreerobotics/unitree_rl_gym/raw/main/deploy/pre_train/g1/motion.pt
$PY walk_checks.py 1 2 3 4 5 6 2>&1 | tee logs/walk_checks.log
# 7 cm amplitude: walked 32 s on seeds 0-2 with the path follower; 8 cm fell on seed 2 (rung 5 sweeps separately)
$PY walk_rollout.py --amp 0.07 --seed 2 2>&1 | tee logs/walk_rollout.log
$PY walk_train.py --preset smoke 2>&1 | grep -v "^W0\|^I0" | tee logs/walk_train_smoke.log
$PY walk_checks.py 7 2>&1 | tee -a logs/walk_checks.log
$PY walk_rollout.py --policy ppo:results_walk/ppo/smoke --seconds 2 --out results_walk/rollout_ppo_smoke.npz \
  2>&1 | tee logs/walk_rollout_ppo_smoke.log
$PY walk_video.py --preview-dir results_walk/preview 2>&1 | tee logs/walk_video.log
echo "ALL DONE -> g1_walk_bumpy.mp4"
