#!/usr/bin/env python3
"""Entropy-seeking motor babbling on the gantry-mounted G1 (IMU observations only).

An ensemble of IMU world models (bawm ``EnsemblePosterior``) is retrained online;
bawm's ``CEMPlanner`` picks joint-target sequences that maximize the predictive
entropy of the ensemble mixture over imagined IMU rollouts.
Usage:
    python humanoid_explore.py --duration 1800 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from bawm.planners import CEMPlanner
from bawm.posteriors import EnsemblePosterior
from estimators import EntropySeekingEstimator
from experiment import batch_metrics
from humanoid_env import ACT_DIM, DT_CTRL, STATE_DIM, G1GantryEnv, SmoothBabbler
from imu_worldmodel import StackedIMUEnsemble
from worldmodel import Ctx

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_humanoid")

HOLD = 5                # each planned joint-target knot is held for 5 x 40 ms
PLAN_KNOTS = 3          # 3 knots -> 15-step (600 ms) imagined rollouts
PLAN_INIT_STD = 0.6     # CEM search width, re-opened at every decision
ACTION_NOISE = 0.05     # executed-action Gaussian noise (normalized units)
K_ENSEMBLE = 5
HIDDEN = 192
WARMUP_EPOCHS = 15
RETRAIN_EPOCHS = 3
RETRAIN_SAMPLES = 15000


class HeldActionEstimator:
    """Scores knot sequences by expanding each knot into ``hold`` repeated actions."""

    def __init__(self, inner, hold: int):
        self.inner = inner
        self.hold = hold

    def estimate(self, posterior, world_model, action_seq, horizon):
        return self.estimate_batch(posterior, world_model, [list(action_seq)], horizon)[0]

    def estimate_batch(self, posterior, world_model, action_seqs, horizon):
        knots = np.stack([np.stack(seq) for seq in action_seqs])[:, :horizon]
        expanded = np.repeat(knots, self.hold, axis=1).astype(np.float32)
        return self.inner.estimate_batch(posterior, world_model, list(expanded),
                                         horizon * self.hold)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=1800.0)
    ap.add_argument("--warmup", type=float, default=60.0)
    ap.add_argument("--retrain-every", type=float, default=30.0)
    ap.add_argument("--out", default=RESULTS)
    args = ap.parse_args()

    seed = args.seed
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    n_warm = int(round(args.warmup / DT_CTRL))
    n_trans = int(round(args.duration / DT_CTRL))
    out_dir = os.path.join(args.out, "explore", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(1000 + seed)
    plan_rng = np.random.default_rng(3000 + seed)
    act_rng = np.random.default_rng(4000 + seed)
    fit_rng = np.random.default_rng(5000 + seed)

    env = G1GantryEnv()
    n_all = n_warm + n_trans
    S = np.zeros((n_all, STATE_DIM), np.float32)
    A = np.zeros((n_all, ACT_DIM), np.float32)
    S2 = np.zeros((n_all, STATE_DIM), np.float32)
    Q = np.zeros((n_all, ACT_DIM), np.float32)          # joint angles, for rendering only
    ENT = np.full(n_all, np.nan, np.float32)             # planned-sequence entropy score

    # ---- warmup: smooth random babbling ----
    babbler = SmoothBabbler(rng)
    s = env.state()
    t0 = time.time()
    for i in range(n_warm):
        a = babbler.sample()
        Q[i] = env.q()
        s2 = env.step(a)
        S[i], A[i], S2[i] = s, a, s2
        s = s2
    print(f"[explore seed{seed}] warmup {n_warm} transitions in {time.time() - t0:.1f}s", flush=True)

    ctx = Ctx()
    ensemble = StackedIMUEnsemble(K=K_ENSEMBLE, hidden=HIDDEN, seed=seed)
    loss = ensemble.fit(S[:n_warm], A[:n_warm], S2[:n_warm], epochs=WARMUP_EPOCHS, rng=fit_rng)
    print(f"[explore seed{seed}] warmup fit K={K_ENSEMBLE} nll={loss:.3f}", flush=True)
    members = ensemble.members(ctx)
    posterior = EnsemblePosterior(members=members)
    estimator = HeldActionEstimator(EntropySeekingEstimator(), HOLD)
    planner = CEMPlanner(
        action_dim=ACT_DIM, horizon=PLAN_KNOTS, n_samples=96, n_iters=3, elite_frac=0.1,
        action_low=-1.0, action_high=1.0,
        init_mean=np.zeros((PLAN_KNOTS, ACT_DIM)),
        init_log_std=np.full((PLAN_KNOTS, ACT_DIM), np.log(PLAN_INIT_STD)), rng=plan_rng,
    )

    logf = open(os.path.join(out_dir, "run_log.jsonl"), "w")
    retrain_steps = int(round(args.retrain_every / DT_CTRL))
    a = np.zeros(ACT_DIM, np.float32)
    ent = np.nan
    t0 = time.time()
    t_plan = 0.0
    t_fit = 0.0
    for step in range(n_trans):
        i = n_warm + step
        if step % HOLD == 0:
            tp = time.time()
            ctx.state = s
            # Re-open the search each decision: carried-over CEM std collapses within a few
            # plans, and bawm refills the shifted-in knot with 0, which together pin the
            # babbling to a small random walk around the neutral command.
            planner._log_std[:] = np.log(PLAN_INIT_STD)
            plan = planner.plan(posterior, ctx, estimator, s)
            planner._mean[-1] = planner._mean[-2]
            ent = float(estimator.estimate(posterior, ctx, [plan] * PLAN_KNOTS, PLAN_KNOTS))
            a = np.clip(plan + act_rng.normal(0.0, ACTION_NOISE, ACT_DIM), -1.0, 1.0).astype(np.float32)
            t_plan += time.time() - tp
        Q[i] = env.q()
        s2 = env.step(a)
        S[i], A[i], S2[i], ENT[i] = s, a, s2, ent
        s = s2

        if step > 0 and step % retrain_steps == 0:
            tf = time.time()
            loss = ensemble.fit(S[:i + 1], A[:i + 1], S2[:i + 1], epochs=RETRAIN_EPOCHS,
                                max_samples=RETRAIN_SAMPLES, rng=fit_rng)
            posterior.refresh(members)
            t_fit += time.time() - tf
            probe = fit_rng.integers(0, i + 1, size=256)
            disag, ent_probe = batch_metrics(members, S[probe], A[probe])
            rand_a = fit_rng.uniform(-1, 1, (256, ACT_DIM)).astype(np.float32)
            disag_rand, _ = batch_metrics(members, S[probe], rand_a)
            rec = {"event": "retrain", "t": step * DT_CTRL, "nll": loss,
                   "disagreement": disag, "disag_random_a": disag_rand, "entropy": ent_probe,
                   "plan_entropy": ent, "wall": time.time() - t0,
                   "wall_plan": t_plan, "wall_fit": t_fit}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"[explore seed{seed}] t={step * DT_CTRL:6.0f}s nll={rec['nll']:.2f} "
                  f"disag={disag:.5f} disag_rand={disag_rand:.5f} plan_ent={ent:.3f} "
                  f"wall={time.time() - t0:.0f}s (plan {t_plan:.0f}s, fit {t_fit:.0f}s)", flush=True)

    ensemble.save(os.path.join(out_dir, "explore_ensemble.pt"))
    np.savez_compressed(os.path.join(out_dir, "data.npz"), states=S, actions=A, next_states=S2,
                        qpos=Q, plan_entropy=ENT, n_warmup=n_warm, seed=seed,
                        duration=args.duration)
    logf.write(json.dumps({"event": "done", "wall": time.time() - t0}) + "\n")
    logf.close()
    print(f"[explore seed{seed}] DONE {n_all} transitions in {time.time() - t0:.0f}s -> {out_dir}",
          flush=True)


if __name__ == "__main__":
    main()
