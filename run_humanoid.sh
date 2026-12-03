#!/bin/bash
# run_humanoid.sh — G1 humanoid pipeline: entropy-seeking babbling -> IMU world model
# -> target-IMU reaching eval -> scripted demo -> video.
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
mkdir -p logs results_humanoid

[ -f results_humanoid/explore/seed0/data.npz ] || \
  python3 humanoid_explore.py --duration 1800 --seed 0 2>&1 | tee logs/humanoid_explore_0.log
[ -f results_humanoid/testset.npz ] || python3 humanoid_testset.py 2>&1 | tee logs/humanoid_testset.log
python3 humanoid_train.py 2>&1 | tee logs/humanoid_train.log
python3 humanoid_mpc.py 2>&1 | tee logs/humanoid_reach.log
python3 humanoid_demo.py 2>&1 | tee logs/humanoid_demo.log
python3 humanoid_video.py 2>&1 | tee logs/humanoid_video.log
echo "ALL DONE -> g1_imu_world_model.mp4"
