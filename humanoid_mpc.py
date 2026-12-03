#!/usr/bin/env python3
"""Reach target IMU values with MPC through the learned IMU world model.

The controller only sees IMU readings and the target IMU orientations; it has
no access to joint angles, kinematics or the simulator. Planning: CEM over
held joint-target knots (warm-started), then Adam refinement of the best
elites by backpropagating through the differentiable ensemble rollout.

``main`` evaluates reaching on random collision-free target poses and compares
to two privileged baselines that use ground-truth joint angles of the target:
  - joint command:  command the exact target joint angles (suffers gravity sag)
  - gravity-comp:   target angles + true-model gravity torque / kp (inverse statics)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from humanoid_env import (ACT_DIM, DT_CTRL, IMU_DIM, IMUS, JOINTS, N_IMU, G1GantryEnv,
                          imu_errors_deg, q_to_action)
from humanoid_testset import sample_pose
from imu_worldmodel import StackedIMUEnsemble, project_r6

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_humanoid")


def pose(**joints: float) -> np.ndarray:
    q = G1GantryEnv.home_q()
    for name, val in joints.items():
        q[JOINTS.index(f"{name}_joint")] = val
    return q


POSES = {
    "Left knee raise": pose(left_hip_pitch=-1.45, left_knee=1.75, left_ankle_pitch=-0.3,
                            right_hip_pitch=0.25, right_knee=0.35,
                            left_shoulder_pitch=0.55, left_elbow=1.2,
                            right_shoulder_pitch=-0.8, right_elbow=1.3),
    "Right front kick": pose(right_hip_pitch=-1.35, right_knee=0.1, right_ankle_pitch=0.3,
                             left_hip_pitch=0.3, left_knee=0.6,
                             left_shoulder_roll=1.25, right_shoulder_roll=-1.25,
                             left_elbow=0.2, right_elbow=0.2),
    "Arms up, split": pose(left_shoulder_pitch=-2.35, right_shoulder_pitch=-2.35,
                           left_shoulder_roll=0.35, right_shoulder_roll=-0.35,
                           left_elbow=0.05, right_elbow=0.05,
                           left_hip_pitch=-0.7, right_hip_pitch=0.45, right_knee=0.2),
    "Star jump": pose(left_hip_roll=0.75, right_hip_roll=-0.75,
                      left_shoulder_roll=1.55, right_shoulder_roll=-1.55,
                      left_shoulder_pitch=-0.6, right_shoulder_pitch=-0.6,
                      left_elbow=0.1, right_elbow=0.1, left_knee=0.15, right_knee=0.15),
    "Tuck": pose(left_hip_pitch=-1.55, right_hip_pitch=-1.55, left_knee=2.05, right_knee=2.05,
                 left_ankle_pitch=0.3, right_ankle_pitch=0.3,
                 left_shoulder_pitch=-1.1, right_shoulder_pitch=-1.1,
                 left_shoulder_roll=0.3, right_shoulder_roll=-0.3,
                 left_elbow=1.5, right_elbow=1.5),
    "Running stride": pose(left_hip_pitch=-1.05, left_knee=1.3, right_hip_pitch=0.5,
                           right_knee=1.1, right_ankle_pitch=0.35,
                           left_shoulder_pitch=0.7, left_elbow=1.45,
                           right_shoulder_pitch=-1.0, right_elbow=1.6),
    "Pike reach": pose(left_hip_pitch=-1.6, right_hip_pitch=-1.6, left_knee=0.05, right_knee=0.05,
                       left_shoulder_pitch=-1.55, right_shoulder_pitch=-1.55,
                       left_elbow=0.0, right_elbow=0.0),
    "Hurdle": pose(left_hip_pitch=-1.25, left_knee=0.25, left_hip_yaw=-0.2,
                   right_hip_pitch=0.6, right_hip_roll=-0.55, right_knee=1.7,
                   left_shoulder_pitch=-1.3, right_shoulder_pitch=0.5,
                   right_shoulder_roll=-0.6, left_elbow=0.3, right_elbow=0.9),
}


class IMUTargetMPC:
    def __init__(self, ens: StackedIMUEnsemble, horizon: int = 12, hold: int = 2,
                 n_samples: int = 128, n_iters: int = 3, n_elite: int = 16,
                 refine_top: int = 4, grad_steps: int = 6, lr: float = 0.06,
                 w_gyro: float = 0.02, w_smooth: float = 0.05, init_std: float = 0.35,
                 offset_free: bool = True, dist_alpha: float = 0.15, seed: int = 0):
        assert horizon % hold == 0
        self.ens = ens
        self.H, self.hold, self.knots = horizon, hold, horizon // hold
        self.n_samples, self.n_iters, self.n_elite = n_samples, n_iters, n_elite
        self.refine_top, self.grad_steps, self.lr = refine_top, grad_steps, lr
        self.w_gyro, self.w_smooth, self.init_std = w_gyro, w_smooth, init_std
        self.gen = torch.Generator().manual_seed(seed)
        w = torch.linspace(0.35, 1.0, horizon)
        self.w_step = w / w.sum()
        self.mean: torch.Tensor | None = None
        self.last_pred: np.ndarray | None = None
        # offset-free MPC: additive per-step disturbance estimated from IMU residuals
        self.offset_free, self.dist_alpha = offset_free, dist_alpha
        self.dist = torch.zeros(ens.x_mean.shape[0] - ACT_DIM)

    @torch.no_grad()
    def observe(self, s_prev: np.ndarray, a_prev: np.ndarray, s_now: np.ndarray) -> None:
        """Update the disturbance estimate with the model's one-step residual on real data."""
        if not self.offset_free:
            return
        pred = self.ens.step(torch.from_numpy(np.asarray(s_prev, np.float32)).expand(self.ens.K, 1, -1),
                             torch.from_numpy(np.asarray(a_prev, np.float32))[None]).mean(0)[0]
        resid = torch.from_numpy(np.asarray(s_now, np.float32)) - pred
        self.dist = (1 - self.dist_alpha) * self.dist + self.dist_alpha * resid

    def reset(self, a0: np.ndarray | None = None) -> None:
        self.mean = None if a0 is None else torch.tensor(a0, dtype=torch.float32).repeat(self.knots, 1)

    def cost(self, s0: torch.Tensor, target: torch.Tensor, a_prev: torch.Tensor,
             U: torch.Tensor, keep_traj: bool = False):
        """U (N, knots, 20) -> cost (N,) averaged over ensemble members."""
        N = U.shape[0]
        ens = self.ens
        cur = s0.expand(ens.K, N, -1)
        tgt = target.reshape(N_IMU, IMU_DIM)[:, :6]
        acts = U.repeat_interleave(self.hold, dim=1)
        c = torch.zeros(ens.K, N)
        traj = []
        settle_from = self.H - self.H // 3
        w_gyro = self.w_gyro / (self.H - settle_from)
        for h in range(self.H):
            cur = ens.step(cur, acts[:, h])
            if self.offset_free:
                cur = project_r6(cur + self.dist)
            x = cur.reshape(ens.K, N, N_IMU, IMU_DIM)
            c = c + self.w_step[h] * ((x[..., :6] - tgt) ** 2).sum((-1, -2))
            if h >= settle_from:
                c = c + w_gyro * (x[..., 6:] ** 2).sum((-1, -2))
            if keep_traj:
                traj.append(cur.mean(0))
        dU = torch.diff(torch.cat([a_prev.expand(N, 1, -1), U], dim=1), dim=1)
        c = c.mean(0) + self.w_smooth * (dU ** 2).sum((1, 2)) / self.knots
        return c, (torch.stack(traj, 1) if keep_traj else None)

    def plan(self, s: np.ndarray, target: np.ndarray, a_prev: np.ndarray) -> np.ndarray:
        """Returns the knot sequence (knots, 20); execute knot 0 for ``hold`` steps."""
        s0 = torch.from_numpy(np.asarray(s, np.float32))
        tgt = torch.from_numpy(np.asarray(target, np.float32))
        ap = torch.from_numpy(np.asarray(a_prev, np.float32))
        if self.mean is None:
            self.mean = ap.repeat(self.knots, 1)
        else:
            self.mean = torch.cat([self.mean[1:], self.mean[-1:]], dim=0)
        mean = self.mean.clone()
        std = torch.full_like(mean, self.init_std)
        with torch.no_grad():
            for it in range(self.n_iters):
                n = self.n_samples
                eps = torch.randn(n, self.knots, ACT_DIM, generator=self.gen)
                common = torch.randn(n, 1, ACT_DIM, generator=self.gen)
                U = mean + std * (0.6 * eps + 0.8 * common)
                U[0] = mean
                U[1] = ap.expand(self.knots, -1)
                U = U.clamp(-1.0, 1.0)
                c, _ = self.cost(s0, tgt, ap, U)
                elite = U[torch.argsort(c)[: self.n_elite]]
                mean = elite.mean(0)
                std = elite.std(0).clamp(min=0.04)
        top = elite[: self.refine_top].clone().requires_grad_(True)
        opt = torch.optim.Adam([top], lr=self.lr)
        for _ in range(self.grad_steps):
            c, _ = self.cost(s0, tgt, ap, top)
            opt.zero_grad()
            c.sum().backward()
            opt.step()
            with torch.no_grad():
                top.clamp_(-1.0, 1.0)
        with torch.no_grad():
            c, traj = self.cost(s0, tgt, ap, top, keep_traj=True)
            best = int(torch.argmin(c))
            self.mean = top[best].detach().clone()
            self.last_pred = traj[best].numpy()
            self.last_cost = float(c[best])
        return self.mean.numpy().copy()


def gravity_comp_command(env: G1GantryEnv, q_target: np.ndarray, scratch: mujoco.MjData) -> np.ndarray:
    """Privileged: exact target angles + true gravity torque / kp (inverse statics)."""
    scratch.qpos[:] = q_target
    scratch.qvel[:] = 0.0
    mujoco.mj_forward(env.model, scratch)
    kp = env.model.actuator_gainprm[:, 0]
    return q_to_action(q_target + scratch.qfrc_bias / kp)


def run_episode(env: G1GantryEnv, controller: str, target_q: np.ndarray, steps: int,
                mpc: IMUTargetMPC | None, scratch: mujoco.MjData, a_prev: np.ndarray):
    target = env.imu_from_q(target_q, scratch)
    errs = np.zeros((steps, N_IMU))
    a = a_prev.copy()
    plan_t = 0.0
    knots = None
    s_prev = None
    for i in range(steps):
        s = env.state()
        if mpc is not None and s_prev is not None:
            mpc.observe(s_prev, a, s)
        s_prev = s
        if controller.startswith("wm_mpc"):
            if i % mpc.hold == 0:
                t0 = time.time()
                knots = mpc.plan(s, target, a)
                plan_t += time.time() - t0
            a = knots[0].astype(np.float32)
        elif controller == "joint_cmd":
            a = q_to_action(target_q).astype(np.float32)
        elif controller == "grav_comp":
            a = gravity_comp_command(env, target_q, scratch).astype(np.float32)
        env.step(a)
        errs[i] = imu_errors_deg(env.state(), target)
    return errs, a, plan_t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(RESULTS, "imu_wm.pt"))
    ap.add_argument("--n-random", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=2.4)
    ap.add_argument("--threads", type=int, default=1, help="1 is fastest on a loaded CPU")
    ap.add_argument("--controllers", default="wm_mpc,wm_mpc_raw,joint_cmd,grav_comp",
                    help="comma list, or 'none' to only merge per-controller results")
    ap.add_argument("--out", default=RESULTS)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    ens = StackedIMUEnsemble.load(args.model)
    env = G1GantryEnv()
    scratch = mujoco.MjData(env.model)
    rng = np.random.default_rng(2024)
    targets = list(POSES.items()) + [(f"random {i}", sample_pose(env, rng, scratch, margin=0.2))
                                     for i in range(args.n_random)]
    steps = int(round(args.seconds / DT_CTRL))
    settle = int(round(0.4 / DT_CTRL))
    controllers = [] if args.controllers == "none" else args.controllers.split(",")
    for controller in controllers:
        env.reset()
        mpc = (IMUTargetMPC(ens, offset_free=(controller == "wm_mpc"))
               if controller.startswith("wm_mpc") else None)
        a = q_to_action(env.home_q()).astype(np.float32)
        final, t_within, plan_total = [], [], 0.0
        for name, q in targets:
            errs, a, pt = run_episode(env, controller, q, steps, mpc, scratch, a)
            plan_total += pt
            mean_err = errs.mean(1)
            final.append(errs[-settle:].mean(0))
            below = np.nonzero(mean_err < 10.0)[0]
            t_within.append(float(below[0] + 1) * DT_CTRL if len(below) else float("nan"))
            print(f"[{controller:10s}] {name:18s} final mean err {final[-1].mean():5.2f} deg "
                  f"max {final[-1].max():5.2f}  t<10deg {t_within[-1]:.2f}s", flush=True)
        final = np.array(final)
        res = {
            "targets": [n for n, _ in targets],
            "final_err_per_target": final.mean(1).tolist(),
            "final_err_mean_deg": float(final.mean()),
            "final_err_per_imu_deg": final.mean(0).tolist(),
            "time_to_10deg_s": t_within,
            "plan_wall_s": plan_total,
        }
        with open(os.path.join(args.out, f"reach_{controller}.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(f"== {controller}: mean final IMU error {final.mean():.2f} deg", flush=True)

    # merge whatever per-controller results exist (runs may be split across processes)
    results = {}
    for controller in ("wm_mpc", "wm_mpc_raw", "joint_cmd", "grav_comp"):
        path = os.path.join(args.out, f"reach_{controller}.json")
        if os.path.exists(path):
            results[controller] = json.load(open(path))
    if not results:
        return
    results["targets"] = next(iter(results.values()))["targets"]
    with open(os.path.join(args.out, "reach_metrics.json"), "w") as f:
        json.dump(results, f, indent=1)

    labels = {"wm_mpc": "World-model MPC\n(IMU only, learned)",
              "wm_mpc_raw": "World-model MPC\nno offset estimate",
              "joint_cmd": "Joint command\n(privileged angles)",
              "grav_comp": "Gravity-comp command\n(privileged model)"}
    colors = {"wm_mpc": "#00c2a8", "wm_mpc_raw": "#7fd8cc", "joint_cmd": "#9aa0a6", "grav_comp": "#5b7cfa"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    keys = [k for k in labels if k in results]
    axes[0].bar(range(len(keys)), [results[k]["final_err_mean_deg"] for k in keys],
                color=[colors[k] for k in keys])
    axes[0].set_xticks(range(len(keys)), [labels[k] for k in keys], fontsize=8)
    axes[0].set_ylabel("final IMU orientation error (deg)")
    axes[0].set_title(f"Reaching {len(targets)} target IMU configurations")
    x = np.arange(N_IMU)
    bw = 0.8 / len(keys)
    for j, k in enumerate(keys):
        axes[1].bar(x + (j - (len(keys) - 1) / 2) * bw, results[k]["final_err_per_imu_deg"], bw,
                    color=colors[k], label=labels[k].replace("\n", " "))
    axes[1].set_xticks(x, [n for n, _, _ in IMUS], rotation=35, ha="right")
    axes[1].set_ylabel("final error (deg)")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_reach.png"), dpi=130)


if __name__ == "__main__":
    main()
