#!/usr/bin/env python3
"""Collect 30 min (sim time) of data on torque-controlled Spot with one strategy.

Conditions: entropy | eig | eig_cf. Ensemble world model (bawm EnsemblePosterior)
is retrained online; the bawm CEMPlanner maximizes the condition's objective.
Usage:
    python experiment.py --condition eig --seed 0 --duration 1800
"""
from __future__ import annotations

import argparse
import json
import os
import time

import mujoco
import numpy as np
import torch

from worldmodel import ACT_DIM, STATE_DIM, MLPWorldModel, Ctx
from estimators import (
    BatchedDisagreementEstimator,
    EIGPlusCounterfactualEstimator,
    EntropySeekingEstimator,
)
from bawm.estimators import EnsembleDisagreementEstimator
from bawm.planners import CEMPlanner
from bawm.posteriors import EnsemblePosterior

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("DOG_SIM_SPOT", os.path.join(HERE, "assets", "spot"))
SCENE_PATH = os.path.join(MODEL_DIR, "scene.xml")

DT_CTRL = 0.02          # action/transition period (s)
SUBSTEPS = 10           # sim steps per action period
DECISION_EVERY = 20     # planner runs every 20 transitions (400 ms)
PLAN_HORIZON = 6        # multi-step imagined rollouts (6 x 20 ms = 120 ms lookahead)
PLAN_STD_FLOOR = 20.0   # keep the CEM search distribution from collapsing
KP, KV = 500.0, 40.0    # stance PD gains (matches original position actuator gains)
TAU_LIMIT = 1000.0      # actuator ctrlrange
EXPL_LIMIT = 150.0      # executed exploration torque clip
PLAN_BOX = 100.0        # planner action bounds
ACTION_NOISE = 8.0      # executed-action Gaussian noise (all conditions identical)
K_ENSEMBLE = 5
HIDDEN_WIDTHS = [128, 192, 256, 320, 384]   # per-member width diversity
WARMUP_EPOCHS = 12
RETRAIN_EPOCHS = 4
RETRAIN_SAMPLES = 15000                     # aggressive per-member bootstrap window
FALL_HEIGHT = 0.35
WARMUP_AMP = 35.0


class TorqueBabbler:
    """Uniform random smooth torque exploration (motor babbling in torque space)."""

    def __init__(self, rng: np.random.Generator, amp: float = WARMUP_AMP):
        self.rng = rng
        self.amp = amp
        self.reset()

    def reset(self) -> None:
        self.c0 = np.zeros(ACT_DIM)
        self.c1 = self.rng.uniform(-self.amp, self.amp, ACT_DIM)
        self.tstart = np.zeros(ACT_DIM)
        self.tdur = np.full(ACT_DIM, 0.5)
        self.t = 0.0

    def sample(self) -> np.ndarray:
        for j in range(ACT_DIM):
            if self.t >= self.tstart[j] + self.tdur[j]:
                self.tstart[j] = self.t
                self.tdur[j] = self.rng.uniform(0.5, 1.2)
                self.c0[j] = self.c1[j]
                self.c1[j] = self.rng.uniform(-self.amp, self.amp)
        u = np.clip((self.t - self.tstart) / self.tdur, 0.0, 1.0)
        s = u * u * (3 - 2 * u)
        a = self.c0 + s * (self.c1 - self.c0)
        self.t += DT_CTRL
        return a.astype(np.float32)


class SpotTorqueEnv:
    """Torque-controlled Spot: stance PD + feedforward, fall detection + reset."""

    def __init__(self, rng: np.random.Generator):
        xml = open(SCENE_PATH).read()
        xml = xml.replace(
            '<position class="spot"',
            f'<motor class="spot" gear="1" ctrlrange="-{TAU_LIMIT} {TAU_LIMIT}"',
        )
        cwd = os.getcwd()
        os.chdir(MODEL_DIR)  # resolve <include>s relative to the model dir
        try:
            self.model = mujoco.MjModel.from_xml_string(xml)
        finally:
            os.chdir(cwd)
        self.data = mujoco.MjData(self.model)
        self.rng = rng
        self.q0 = None
        self.ff = np.zeros(ACT_DIM)
        self.falls = 0
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.q0 = self.data.qpos[7:].copy()

    def reset(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.qpos[7:] += self.rng.uniform(-0.05, 0.05, ACT_DIM)

    def settle_feedforward(self, duration: float = 3.0) -> None:
        """Hold stance with PD only; freeze mean actuator forces as gravity compensation."""
        acc = np.zeros(ACT_DIM)
        n = 0
        for i in range(int(duration / self.model.opt.timestep)):
            tau = np.clip(KP * (self.q0 - self.data.qpos[7:]) - KV * self.data.qvel[6:],
                          -TAU_LIMIT, TAU_LIMIT)
            self.data.ctrl = tau
            mujoco.mj_step(self.model, self.data)
            if i >= int(0.5 / self.model.opt.timestep):
                acc += self.data.actuator_force
                n += 1
        self.ff = acc / n

    def stance(self) -> np.ndarray:
        return self.ff + KP * (self.q0 - self.data.qpos[7:]) - KV * self.data.qvel[6:]

    def state(self) -> np.ndarray:
        q, v = self.data.qpos, self.data.qvel
        return np.concatenate([q[3:7], v[0:3], v[3:6], q[7:19], v[6:18]]).astype(np.float32)

    def step(self, tau: np.ndarray) -> tuple[np.ndarray, bool]:
        tau = np.clip(np.asarray(tau, dtype=float), -EXPL_LIMIT, EXPL_LIMIT)
        fell = False
        for _ in range(SUBSTEPS):
            ctrl = np.clip(self.stance() + tau, -TAU_LIMIT, TAU_LIMIT)
            self.data.ctrl = ctrl
            mujoco.mj_step(self.model, self.data)
            if not np.isfinite(self.data.qpos).all():
                fell = True
                break
        if not fell and self.data.qpos[2] < FALL_HEIGHT:
            fell = True
        if fell:
            self.falls += 1
            self.reset()
        return self.state(), fell


def build_estimator(condition: str, seed: int):
    if condition == "entropy":
        return EntropySeekingEstimator()
    if condition == "eig":
        return BatchedDisagreementEstimator()
    if condition == "eig_cf":
        return EIGPlusCounterfactualEstimator(
            n_counterfactuals=8, action_low=-PLAN_BOX, action_high=PLAN_BOX, seed=seed,
        )
    raise ValueError(f"unknown condition {condition!r}")


def batch_metrics(members, ss: np.ndarray, aa: np.ndarray):
    """(disagreement, mixture entropy) for a batch of (state, action) pairs."""
    st = torch.tensor(ss, dtype=torch.float32, device=members[0].device)
    at = torch.tensor(aa, dtype=torch.float32, device=members[0].device)
    means, vars_ = [], []
    for m in members:
        mu, va = m.predict_torch(st, at)
        means.append(mu)
        vars_.append(va)
    between = torch.stack(means).var(dim=0)
    within = torch.stack(vars_).mean(dim=0)
    disagreement = float(between.mean())
    entropy = float(0.5 * torch.log(2 * np.pi * np.e * (between + within + 1e-12)).mean())
    return disagreement, entropy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["entropy", "eig", "eig_cf"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--duration", type=float, default=1800.0)
    ap.add_argument("--warmup", type=float, default=60.0)
    ap.add_argument("--retrain-every", type=float, default=30.0)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    seed = args.seed
    n_trans = int(round(args.duration / DT_CTRL))
    out_dir = os.path.join(args.out, args.condition, f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "run_log.jsonl")
    np.random.seed(seed)
    torch.manual_seed(seed)

    rng = np.random.default_rng(1000 + seed)
    env_rng = np.random.default_rng(2000 + seed)
    plan_rng = np.random.default_rng(3000 + seed)
    act_rng = np.random.default_rng(4000 + seed)
    fit_rng = np.random.default_rng(5000 + seed)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"[{args.condition} seed{seed}] device={device} n_trans={n_trans} "
          f"scene={SCENE_PATH}", flush=True)

    env = SpotTorqueEnv(env_rng)
    env.settle_feedforward()
    print(f"[{args.condition} seed{seed}] feedforward settled "
          f"max|ff|={np.abs(env.ff).max():.1f} Nm", flush=True)

    # ---- buffer (warmup transitions included for ensemble training only) ----
    buf_s = np.zeros((n_trans, STATE_DIM), dtype=np.float32)
    buf_a = np.zeros((n_trans, ACT_DIM), dtype=np.float32)
    buf_s2 = np.zeros((n_trans, STATE_DIM), dtype=np.float32)
    n_buf = 0

    # ---- warmup: torque babble ----
    babbler = TorqueBabbler(rng, amp=WARMUP_AMP)
    t0 = time.time()
    for _ in range(int(round(args.warmup / DT_CTRL))):
        s = env.state()
        a = babbler.sample()
        s2, fell = env.step(a)
        if fell:
            babbler.reset()
        if n_buf < n_trans:
            buf_s[n_buf], buf_a[n_buf], buf_s2[n_buf] = s, a, s2
            n_buf += 1
    print(f"[{args.condition} seed{seed}] warmup done "
          f"({n_buf} transitions, falls={env.falls}) in {time.time()-t0:.1f}s", flush=True)

    # ---- ensemble ----
    ctx = Ctx()
    members = [MLPWorldModel(seed=seed * 100 + k, ctx=ctx, device=str(device),
                             hidden=HIDDEN_WIDTHS[k % len(HIDDEN_WIDTHS)])
               for k in range(K_ENSEMBLE)]
    for k, m in enumerate(members):
        loss = m.fit(buf_s[:n_buf], buf_a[:n_buf], buf_s2[:n_buf],
                     epochs=WARMUP_EPOCHS, bootstrap=True, rng=fit_rng)
        print(f"[{args.condition} seed{seed}] warmup fit k={k} loss={loss:.4f}", flush=True)
    posterior = EnsemblePosterior(members=members)
    estimator = build_estimator(args.condition, seed)
    planner = CEMPlanner(
        action_dim=ACT_DIM, horizon=PLAN_HORIZON, n_samples=96, n_iters=3, elite_frac=0.1,
        action_low=-PLAN_BOX, action_high=PLAN_BOX,
        init_mean=np.zeros((PLAN_HORIZON, ACT_DIM)),
        init_log_std=np.full((PLAN_HORIZON, ACT_DIM), np.log(45.0)),
        rng=plan_rng,
    )
    wm_ctx = ctx  # passed as world_model to the planner/estimators
    bawm_eig = EnsembleDisagreementEstimator(n_rollouts=1, aggregate="mean")

    # ---- main exploration loop (1800 s sim time) ----
    data_s = np.zeros((n_trans, STATE_DIM), dtype=np.float32)
    data_a = np.zeros((n_trans, ACT_DIM), dtype=np.float32)
    data_s2 = np.zeros((n_trans, STATE_DIM), dtype=np.float32)
    logf = open(log_path, "w")
    retrain_steps = int(round(args.retrain_every / DT_CTRL))
    a = np.zeros(ACT_DIM, dtype=np.float32)
    t0 = time.time()
    last_plan = None

    for step in range(n_trans):
        sim_t = step * DT_CTRL
        s = env.state()
        if step % DECISION_EVERY == 0:
            ctx.state = s
            last_plan = planner.plan(posterior, wm_ctx, estimator, s)
            planner._log_std[:] = np.maximum(planner._log_std, np.log(PLAN_STD_FLOOR))
            a = np.clip(last_plan + act_rng.normal(0.0, ACTION_NOISE, ACT_DIM),
                        -EXPL_LIMIT, EXPL_LIMIT)
        s2, fell = env.step(a)
        data_s[step], data_a[step], data_s2[step] = s, a, s2
        buf_s[n_buf % n_trans], buf_a[n_buf % n_trans], buf_s2[n_buf % n_trans] = s, a, s2
        n_buf = min(n_buf + 1, n_trans)

        if step > 0 and step % retrain_steps == 0:
            n_used = n_buf
            losses = []
            for k, m in enumerate(members):
                losses.append(m.fit(buf_s[:n_used], buf_a[:n_used], buf_s2[:n_used],
                                    epochs=RETRAIN_EPOCHS, bootstrap=True,
                                    max_samples=RETRAIN_SAMPLES, rng=fit_rng))
            posterior.refresh(members)
            n_probe = 256
            idx = fit_rng.integers(0, n_used, size=n_probe)
            disag, ent = batch_metrics(members, buf_s[idx], buf_a[idx])
            big = fit_rng.uniform(-PLAN_BOX, PLAN_BOX, size=(n_probe, ACT_DIM)).astype(np.float32)
            disag_big, _ = batch_metrics(members, buf_s[idx], big)
            logf.write(json.dumps({
                "event": "retrain", "t": sim_t, "falls": env.falls,
                "train_loss": float(np.mean(losses)), "disagreement": disag,
                "disag_big": disag_big, "entropy": ent,
                "beta": getattr(estimator, "beta", None),
                "wall": time.time() - t0,
            }) + "\n")
            logf.flush()
            print(f"[{args.condition} seed{seed}] t={sim_t:6.0f}s falls={env.falls} "
                  f"loss={np.mean(losses):.4f} disag={disag:.4f} disag_big={disag_big:.4f} "
                  f"ent={ent:.2f} beta={getattr(estimator, 'beta', None)}", flush=True)

        if step % 1000 == 0:
            eig_ref = float(bawm_eig.estimate(posterior, wm_ctx, [a], horizon=1))
            logf.write(json.dumps({
                "event": "tick", "t": sim_t, "falls": env.falls, "height": float(env.data.qpos[2]),
                "mean_abs_a": float(np.abs(a).mean()), "eig_bawm": eig_ref,
                "wall": time.time() - t0,
            }) + "\n")
            logf.flush()
            print(f"[{args.condition} seed{seed}] t={sim_t:6.0f}s h={env.data.qpos[2]:.3f} "
                  f"|a|={np.abs(a).mean():6.1f} eig_bawm={eig_ref:.4f}", flush=True)

    wall = time.time() - t0
    np.savez_compressed(
        os.path.join(out_dir, "data.npz"),
        states=data_s, actions=data_a, next_states=data_s2,
        condition=args.condition, seed=seed, duration=args.duration,
    )
    logf.write(json.dumps({
        "event": "done", "falls": env.falls, "wall": wall,
        "mean_abs_a": float(np.abs(data_a).mean()),
    }) + "\n")
    logf.close()
    print(f"[{args.condition} seed{seed}] DONE {n_trans} transitions, {args.duration}s sim "
          f"in {wall:.1f}s wall, falls={env.falls} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
