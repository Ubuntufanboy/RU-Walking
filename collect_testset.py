#!/usr/bin/env python3
"""Collect the neutral motor-babble test set (excluded from every condition's data)."""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from experiment import DT_CTRL, SpotTorqueEnv, TorqueBabbler
from worldmodel import ACT_DIM, STATE_DIM

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=999)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    n = int(round(args.duration / DT_CTRL))
    rng = np.random.default_rng(7700 + args.seed)
    env_rng = np.random.default_rng(8800 + args.seed)
    env = SpotTorqueEnv(env_rng)
    env.settle_feedforward()
    babbler = TorqueBabbler(rng, amp=35.0)

    S = np.zeros((n, STATE_DIM), dtype=np.float32)
    A = np.zeros((n, ACT_DIM), dtype=np.float32)
    S2 = np.zeros((n, STATE_DIM), dtype=np.float32)
    t0 = time.time()
    for i in range(n):
        s = env.state()
        a = babbler.sample()
        s2, fell = env.step(a)
        if fell:
            babbler.reset()
        S[i], A[i], S2[i] = s, a, s2
        if i % 2500 == 0:
            print(f"testset t={i * DT_CTRL:5.0f}s falls={env.falls} "
                  f"wall={time.time() - t0:.0f}s", flush=True)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "testset.npz")
    np.savez_compressed(path, states=S, actions=A, next_states=S2,
                        seed=args.seed, duration=args.duration)
    print(f"testset saved: {n} transitions, falls={env.falls} -> {path}", flush=True)


if __name__ == "__main__":
    main()
