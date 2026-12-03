#!/usr/bin/env python3
"""Held-out IMU test trajectories for the gantry G1 (never used for training).

- ``babble``: smooth random joint-target babbling (neutral exploration policy)
- ``poses``:  random collision-free poses commanded as steps and held 1-2 s,
              the regime target-reaching MPC operates in
Each part is one contiguous trajectory: states (T+1, 90), actions (T, 20), qpos (T+1, 20).
"""
from __future__ import annotations

import argparse
import os
import time

import mujoco
import numpy as np

from humanoid_env import (ACT_DIM, DT_CTRL, STATE_DIM, G1GantryEnv, SmoothBabbler,
                          action_to_q, q_to_action)

HERE = os.path.dirname(os.path.abspath(__file__))


def sample_pose(env: G1GantryEnv, rng: np.random.Generator, scratch: mujoco.MjData,
                margin: float = 0.15) -> np.ndarray:
    """Collision-free joint configuration inside the (shrunken) command box."""
    while True:
        q = action_to_q(rng.uniform(-1 + margin, 1 - margin, ACT_DIM))
        if not env.in_collision(q, scratch):
            return q


def rollout(env: G1GantryEnv, policy, n: int):
    S = np.zeros((n + 1, STATE_DIM), np.float32)
    A = np.zeros((n, ACT_DIM), np.float32)
    Q = np.zeros((n + 1, ACT_DIM), np.float32)
    S[0], Q[0] = env.state(), env.q()
    for i in range(n):
        A[i] = policy(i)
        S[i + 1] = env.step(A[i])
        Q[i + 1] = env.q()
    return S, A, Q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=200.0, help="seconds per part")
    ap.add_argument("--seed", type=int, default=999)
    ap.add_argument("--out", default=os.path.join(HERE, "results_humanoid"))
    args = ap.parse_args()
    n = int(round(args.duration / DT_CTRL))
    rng = np.random.default_rng(7700 + args.seed)
    env = G1GantryEnv()
    scratch = mujoco.MjData(env.model)
    out = {}

    t0 = time.time()
    babbler = SmoothBabbler(rng)
    env.reset()
    S, A, Q = rollout(env, lambda i: babbler.sample(), n)
    out.update(babble_states=S, babble_actions=A, babble_qpos=Q)
    print(f"babble part: {n} steps in {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    env.reset()
    hold = {"left": 0, "a": q_to_action(env.home_q())}

    def pose_policy(i):
        if hold["left"] <= 0:
            hold["a"] = q_to_action(sample_pose(env, rng, scratch)).astype(np.float32)
            hold["left"] = int(rng.integers(25, 50))
        hold["left"] -= 1
        return hold["a"]

    S, A, Q = rollout(env, pose_policy, n)
    out.update(poses_states=S, poses_actions=A, poses_qpos=Q)
    print(f"poses part: {n} steps in {time.time() - t0:.0f}s", flush=True)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "testset.npz")
    np.savez_compressed(path, seed=args.seed, **out)
    print(f"testset -> {path}", flush=True)


if __name__ == "__main__":
    main()
