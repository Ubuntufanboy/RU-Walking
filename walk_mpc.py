#!/usr/bin/env python3
"""MPC through the ``walk_worldmodel`` ensemble, with AdaJEPA-style online adaptation.

Plans an action sequence by CEM (warm-started over held knots) + Adam-refinement of the best
elites through the differentiable ensemble rollout -- the same shape as ``humanoid_mpc.py``'s
``IMUTargetMPC``, but for walking (compact hand-built cost, not IMU target tracking) and in JAX
(matching ``walk_worldmodel``'s ensemble) instead of torch.

AdaJEPA (arXiv 2606.32026, MPC-only, no RL policy in it) adapts its model with a gradient step on
each real transition observed after execution, before replanning. Ours does the same: after each
control step, ``WalkMPC.observe`` takes one gradient step on the LAST LAYER only of every ensemble
member (MSE on the normalized mean delta, not NLL -- a single-sample NLL step moves logvar too
much) using a small FIFO of recent real transitions, then the next ``plan()`` call uses the
adapted weights.

Unlike ``WalkImaginedEnv`` (branches from a babble buffer row, drives a *trained PPO policy*),
this plans from the real current state every control step and never touches the babble buffer at
deploy time -- it doesn't need ``walk_imagine_env`` at all, only ``walk_worldmodel``'s ensemble and
``walk_model``'s terrain/joint constants.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jp
import numpy as np
import optax

from mujoco_playground._src import gait

import walk_babble as wb
import walk_model as wm
import walk_mjx_env as we
import walk_worldmodel as wwm

NU = wm.NU
CORE_DIM = wwm.CORE_DIM
FOOT_SOLE = -wm.SOLE_Z


# ------------------------------------------------------------------ CPU core-signal twin
def projected_gravity_np(R: np.ndarray) -> np.ndarray:
    return R.T @ np.array([0.0, 0.0, -1.0])


def core_signals_cpu(m, d, idx, terrain, default_q: np.ndarray, feet_site_ids: np.ndarray) -> dict:
    """Numpy twin of ``WalkEnv.core_signals``, for the CPU-MuJoCo deployment sim (``walk_rollout.py``
    runs raw mujoco, not MJX). Verified to match MJX's version on an identical state (see this
    session's scratchpad ``core_signals_cpu_test.py``) to float precision, except taxel forces,
    which differ by ~0.01% -- ordinary CPU-vs-Warp-solver noise, same tolerance rung6a already uses."""
    from walk_sensors import taxel_forces
    R = d.site_xmat[idx.imu_site].reshape(3, 3)
    gyro = d.sensor("imu_gyro").data.copy()
    gravity = projected_gravity_np(R)
    q, qd = d.qpos[idx.qadr].copy(), d.qvel[idx.vadr].copy()
    base = d.qpos[0:3].copy()
    yaw = 2 * np.arctan2(d.qpos[6], d.qpos[3])
    linvel = R.T @ d.qvel[0:3]
    height = base[2] - terrain.height(base[0], base[1])
    F = taxel_forces(m, d, idx)
    foot_load = F.reshape(2, -1).sum(1)
    pf = d.site_xpos[feet_site_ids]
    clear = pf[:, 2] - terrain.height(pf[:, 0], pf[:, 1]) - FOOT_SOLE
    return {"height": np.array([height]), "gyro": gyro, "gravity": gravity, "linvel": linvel,
            "q": q - default_q, "qd": qd, "foot_load": foot_load, "clear": clear,
            "xy": base[:2], "yaw": yaw, "base_z": base[2], "F": F}


def core_vec_np(cs: dict) -> np.ndarray:
    return np.concatenate([cs["height"], cs["gyro"], cs["gravity"], cs["linvel"], cs["q"], cs["qd"],
                           cs["foot_load"], cs["clear"]])


# ------------------------------------------------------------------ batched (K, n) rollout
def _patch_batched(H, res, cx, cy, xy, yaw, base_z):
    """xy (K,n,2), yaw (K,n), base_z (K,n) -> patch (K,n,N_PATCH), vmapped over the flattened batch."""
    K, n = xy.shape[0], xy.shape[1]
    flat = jax.vmap(lambda xy_, yaw_, bz_: wwm.patch_from_terrain(H, res, cx, cy, xy_, yaw_, bz_, jp))(
        xy.reshape(K * n, 2), yaw.reshape(K * n), base_z.reshape(K * n))
    return flat.reshape(K, n, wwm.N_PATCH)


def mpc_step(params, stats, H, res, cx, cy, core, xy, yaw, action):
    """One imagined step for all (K members, n candidates). core (K,n,CORE_DIM), xy (K,n,2),
    yaw (K,n), action (n,NU) shared across members -> core_next, xy_next, yaw_next (K,n,...),
    raw_delta (K,n,RAW_OUT_DIM) (for the disagreement penalty)."""
    K, n = core.shape[0], core.shape[1]
    terr_z = jax.vmap(lambda xy_: we.terrain_height(H, res, cx, cy, xy_[0], xy_[1], jp))(xy.reshape(K * n, 2))
    base_z = (core[..., 0:1].reshape(K * n) + terr_z).reshape(K, n)
    patch = _patch_batched(H, res, cx, cy, xy, yaw, base_z)

    action_b = jp.broadcast_to(action[None], (K, n, NU))
    x = jp.concatenate([core, action_b, patch], axis=-1)
    mean_n, _ = wwm.predict_batch(params, stats, x)
    raw = mean_n * stats["d_std"] + stats["d_mean"]
    core_delta, pose_delta = raw[..., :CORE_DIM], raw[..., CORE_DIM:]
    core_next = core + core_delta

    foot_load = jp.clip(core_next[..., wwm.CORE_SLICE["foot_load"]], 0.0, None)
    gravity = core_next[..., wwm.CORE_SLICE["gravity"]]
    gravity = gravity / (jp.linalg.norm(gravity, axis=-1, keepdims=True) + 1e-6)
    core_next = core_next.at[..., wwm.CORE_SLICE["foot_load"]].set(foot_load)
    core_next = core_next.at[..., wwm.CORE_SLICE["gravity"]].set(gravity)

    dxh, dyh, dyaw = pose_delta[..., 0], pose_delta[..., 1], pose_delta[..., 2]
    cw, sw = jp.cos(yaw), jp.sin(yaw)
    xy_next = xy + jp.stack([cw * dxh - sw * dyh, sw * dxh + cw * dyh], -1)
    yaw_next = jp.mod(yaw + dyaw + jp.pi, 2 * jp.pi) - jp.pi
    return core_next, xy_next, yaw_next, raw


# ------------------------------------------------------------------ cost
def step_cost(core, phase, command, action, last_action, default_q, force_lo, force_hi, kp, kd,
             action_scale, w_lin, w_ang, w_orient, w_height, w_smooth, w_feet_phase, height_target,
             max_foot_height=0.10):
    """Compact hand-built cost (NOT ``we.compute_reward`` wholesale -- its -100 termination term
    would dominate, ``feet_air_time``/``first_contact`` need bookkeeping the plan doesn't carry,
    and ``stand_still``/``pose`` fight a gait). core (K,n,CORE_DIM) -> cost (K,n).

    ``w_feet_phase`` (new): without it, cost-weight tuning alone hits a local-optimum trap between
    "fall forward for free velocity" (w_lin dominant) and "stand still, ignore the command"
    (w_orient/w_height dominant) -- traced and confirmed empirically (see walk_mpc project memory)
    -- because nothing rewards the *act* of stepping, only the net outcome. This reuses
    ``we.compute_reward``'s own ``feet_phase`` formula (target swing-foot clearance from
    ``gait.get_rz``, matched against the actual predicted ``clear``) so taking a step during swing
    phase is itself rewarded, the same signal the real-physics-trained PPO policy learns from."""
    height = core[..., 0]
    gyro = core[..., wwm.CORE_SLICE["gyro"]]
    gravity = core[..., wwm.CORE_SLICE["gravity"]]
    linvel = core[..., wwm.CORE_SLICE["linvel"]]
    clear = core[..., wwm.CORE_SLICE["clear"]]
    q = core[..., wwm.CORE_SLICE["q"]] + default_q
    qd = core[..., wwm.CORE_SLICE["qd"]]
    target = default_q + action * action_scale
    tau = jp.clip(kp * (target - q) - kd * qd, force_lo, force_hi)

    c = w_lin * jp.sum((linvel[..., :2] - command[:2]) ** 2, -1)
    c += w_ang * (gyro[..., 2] - command[2]) ** 2
    c += w_orient * jp.sum(gravity[..., :2] ** 2, -1)
    c += w_height * (height - height_target) ** 2
    c += w_smooth * jp.sum((action - last_action) ** 2, -1)
    c += 1e-5 * jp.sum(tau ** 2, -1)

    rz = gait.get_rz(phase, swing_height=max_foot_height)
    moving = jp.linalg.norm(command[:2]) > 0.01
    feet_phase_reward = jp.exp(-jp.sum((clear - rz) ** 2, -1) / 0.01) * moving
    c -= w_feet_phase * feet_phase_reward
    return c


def terminal_penalty(core, fall_penalty):
    """compute_termination-equivalent, as a soft (differentiable) penalty rather than a hard done."""
    gravity_z = core[..., wwm.CORE_SLICE["gravity"]][..., 2]
    height = core[..., 0]
    fallen = jp.clip(gravity_z + 0.5, 0.0, None) + jp.clip(0.45 - height, 0.0, None)
    return fall_penalty * fallen




# ------------------------------------------------------------------ planner
class WalkMPC:
    def __init__(self, wm_path: str, horizon: int = 32, hold: int = 4, n_samples: int = 128,
                n_iters: int = 3, n_elite: int = 16, refine_top: int = 4, grad_steps: int = 6,
                lr: float = 0.05, init_std: float = 0.4, w_lin: float = 3.0, w_ang: float = 1.0,
                w_orient: float = 2.0, w_height: float = 4.0, w_smooth: float = 0.05,
                w_feet_phase: float = 0.0, phase_freq: float = 1.375, w_disagree: float = 0.3,
                fall_penalty: float = 50.0, height_target: float = 0.75, adapt: bool = True,
                adapt_lr: float = 2e-4, adapt_buffer: int = 32, seed: int = 0):
        assert horizon % hold == 0
        self.params, self.stats, meta, profile, piezo_gain = wwm.load(wm_path)
        self.K = meta["K"]
        self.horizon, self.hold, self.knots = horizon, hold, horizon // hold
        self.n_samples, self.n_iters, self.n_elite = n_samples, n_iters, n_elite
        self.refine_top, self.grad_steps, self.lr, self.init_std = refine_top, grad_steps, lr, init_std
        self.cost_kw = dict(w_lin=w_lin, w_ang=w_ang, w_orient=w_orient, w_height=w_height,
                            w_smooth=w_smooth, w_feet_phase=w_feet_phase, height_target=height_target)
        self.phase_dt = float(2 * np.pi * 0.02 * phase_freq)
        self.w_disagree, self.fall_penalty = w_disagree, fall_penalty
        self.default_q = jp.asarray(wm.DEFAULT_Q)
        self.KP, self.KD = jp.asarray(wm.KP), jp.asarray(wm.KD)
        self.action_scale = 0.25
        self.adapt = adapt
        self.adapt_lr, self.adapt_buffer = adapt_lr, adapt_buffer
        self.rng = np.random.default_rng(seed)
        self._terrain = None
        self._H = self._res = self._cx = self._cy = None
        self._force_lo = self._force_hi = None
        self._init_params = jax.tree.map(lambda x: x, self.params)   # for reset() between episodes
        self._adapt_opt = optax.sgd(adapt_lr)
        self._plan_fn = None    # built lazily in set_terrain, once force_lo/hi are known
        self._adapt_step_fn = jax.jit(self._adapt_step)
        self.reset()

    def set_terrain(self, terrain, force_lo, force_hi) -> None:
        self._terrain = terrain
        self._H = jp.asarray(terrain.H, dtype=jp.float32)
        self._res, self._cx, self._cy = terrain.res, terrain.cx, terrain.cy
        self._force_lo, self._force_hi = jp.asarray(force_lo), jp.asarray(force_hi)
        self._plan_fn = jax.jit(self._make_plan_fn())

    def reset(self, keep_adaptation: bool = False) -> None:
        self.mean = None
        self.phase = np.array([0.0, np.pi])
        self._buf_core = jp.zeros((self.adapt_buffer, CORE_DIM))
        self._buf_action = jp.zeros((self.adapt_buffer, NU))
        self._buf_patch = jp.zeros((self.adapt_buffer, wwm.N_PATCH))
        self._buf_target = jp.zeros((self.adapt_buffer, wwm.RAW_OUT_DIM))
        self._buf_n = 0
        self._buf_i = 0
        if not keep_adaptation:
            self.params = jax.tree.map(lambda x: x, self._init_params)
            self._opt_state = self._adapt_opt.init(self._last_layer(self.params))

    def _last_layer(self, params):
        return {"W": params["W"][-1], "b": params["b"][-1]}

    def _with_last_layer(self, params, last):
        W = list(params["W"]); b = list(params["b"])
        W[-1], b[-1] = last["W"], last["b"]
        return {"W": W, "b": b}

    # -------------------------------------------------------------- rollout cost (pure fn of params)
    def _rollout_cost(self, params, core0, xy0, yaw0, phase0, a_prev, command, U):
        """U (n, knots, NU) -> cost (n,), averaged over ensemble members."""
        K, n = self.K, U.shape[0]
        acts = jp.repeat(U, self.hold, axis=1)                               # (n, horizon, NU)
        core = jp.broadcast_to(core0, (K, n, CORE_DIM))
        xy = jp.broadcast_to(xy0, (K, n, 2))
        yaw = jp.broadcast_to(yaw0, (K, n))
        phase = jp.broadcast_to(phase0, (K, n, 2))
        last_action = jp.broadcast_to(a_prev, (n, NU))

        def scan_step(carry, action_h):
            core, xy, yaw, phase, last_action, cost = carry
            core_next, xy_next, yaw_next, raw = mpc_step(params, self.stats, self._H, self._res,
                                                          self._cx, self._cy, core, xy, yaw, action_h)
            step_c = step_cost(core_next, phase, command, action_h, last_action, self.default_q,
                               self._force_lo, self._force_hi, self.KP, self.KD, self.action_scale,
                               **self.cost_kw)
            step_c = step_c + terminal_penalty(core_next, self.fall_penalty)
            core_delta_norm = raw[..., :CORE_DIM] / self.stats["d_std"][:CORE_DIM]
            disagree = jp.var(core_delta_norm, axis=0).mean(-1)              # (n,), var over K
            cost = cost + step_c.mean(0) + self.w_disagree * disagree
            phase_next = jp.mod(phase + self.phase_dt + jp.pi, 2 * jp.pi) - jp.pi
            return (core_next, xy_next, yaw_next, phase_next, action_h, cost), None

        init = (core, xy, yaw, phase, last_action, jp.zeros(n))
        (*_,  cost), _ = jax.lax.scan(scan_step, init, acts.transpose(1, 0, 2))
        a_prev_tiled = jp.broadcast_to(a_prev, (n, 1, NU))
        dU = jp.diff(jp.concatenate([a_prev_tiled, U], axis=1), axis=1)
        cost = cost + 0.02 * jp.sum(dU ** 2, axis=(1, 2))
        return cost

    # -------------------------------------------------------------- planning (one jitted call)
    def _make_plan_fn(self):
        def plan_fn(params, core0, xy0, yaw0, phase0, a_prev, command, mean_init, key):
            def cem_body(carry, key):
                mean, std = carry
                k1, k2 = jax.random.split(key)
                eps = jax.random.normal(k1, (self.n_samples, self.knots, NU))
                common = jax.random.normal(k2, (1, self.knots, NU))
                U = jp.clip(mean[None] + std[None] * (0.7 * eps + 0.7 * common), -1.0, 1.0)
                U = U.at[0].set(mean)
                cost = self._rollout_cost(params, core0, xy0, yaw0, phase0, a_prev, command, U)
                order = jp.argsort(cost)
                elite = U[order[: self.n_elite]]
                new_mean = elite.mean(0)
                new_std = jp.clip(elite.std(0), 0.05, None)
                return (new_mean, new_std), elite

            keys = jax.random.split(key, self.n_iters)
            (mean, std), elites = jax.lax.scan(
                cem_body, (mean_init, jp.full((self.knots, NU), self.init_std)), keys)
            top = elites[-1][: self.refine_top]                              # last iter's best elites

            opt = optax.adam(self.lr)
            opt_state = opt.init(top)

            def refine_body(carry, _):
                top, opt_state = carry

                def loss_fn(top):
                    c = self._rollout_cost(params, core0, xy0, yaw0, phase0, a_prev, command, top)
                    return c.sum(), c

                (_, c), grads = jax.value_and_grad(loss_fn, has_aux=True)(top)
                updates, opt_state = opt.update(grads, opt_state, top)
                top = jp.clip(optax.apply_updates(top, updates), -1.0, 1.0)
                return (top, opt_state), None

            (top, _), _ = jax.lax.scan(refine_body, (top, opt_state), None, length=self.grad_steps)
            final_cost = self._rollout_cost(params, core0, xy0, yaw0, phase0, a_prev, command, top)
            best = jp.argmin(final_cost)
            return top[best], final_cost[best]

        return plan_fn

    def plan(self, core: np.ndarray, xy: np.ndarray, yaw: float, command: np.ndarray,
            a_prev: np.ndarray) -> np.ndarray:
        """Returns the knot sequence (knots, NU); execute knot 0 for ``hold`` steps. Advances
        ``self.phase`` by one control step (matching the real deployment loop's decimation)."""
        assert self._plan_fn is not None, "call set_terrain() before plan()"
        core0, xy0, yaw0 = jp.asarray(core), jp.asarray(xy), jp.asarray(yaw)
        ap, cmd, phase0 = jp.asarray(a_prev), jp.asarray(command), jp.asarray(self.phase)
        mean_init = jp.broadcast_to(ap, (self.knots, NU)) if self.mean is None else \
            jp.concatenate([self.mean[1:], self.mean[-1:]], axis=0)
        seed = int(self.rng.integers(0, 2**31 - 1))
        best_seq, best_cost = self._plan_fn(self.params, core0, xy0, yaw0, phase0, ap, cmd, mean_init,
                                            jax.random.PRNGKey(seed))
        self.mean = best_seq
        self.phase = ((self.phase + self.phase_dt + np.pi) % (2 * np.pi)) - np.pi
        self.last_cost = float(best_cost)
        return np.asarray(self.mean)

    # -------------------------------------------------------------- adaptation (AdaJEPA-style)
    def observe(self, core_prev: np.ndarray, xy_prev: np.ndarray, yaw_prev: float,
               action: np.ndarray, core_now: np.ndarray, xy_now: np.ndarray, yaw_now: float) -> float:
        """One real transition -> FIFO buffer + (if adapt) one gradient step on the last layer of
        every member. Returns the prequential (predict-before-adapt) one-step MSE, for reporting."""
        base_z = float(core_prev[0]) + float(we.terrain_height(self._H, self._res, self._cx, self._cy,
                                                                xy_prev[0], xy_prev[1], jp))
        patch = wwm.patch_from_terrain(self._H, self._res, self._cx, self._cy, jp.asarray(xy_prev),
                                       float(yaw_prev), base_z, jp)
        dxy = xy_now - xy_prev
        c, s = np.cos(yaw_prev), np.sin(yaw_prev)
        dxh, dyh = c * dxy[0] + s * dxy[1], -s * dxy[0] + c * dxy[1]
        dyaw = (yaw_now - yaw_prev + np.pi) % (2 * np.pi) - np.pi
        target_raw = np.concatenate([core_now - core_prev, [dxh, dyh, dyaw]])
        target_norm = (target_raw - np.asarray(self.stats["d_mean"])) / np.asarray(self.stats["d_std"])

        x = jp.concatenate([jp.asarray(core_prev), jp.asarray(action), patch])
        mean_n, _ = wwm.forward_step(self.params, self.stats, x)
        prequential_err = float(jp.mean((mean_n - jp.asarray(target_norm)[None]) ** 2))

        i = self._buf_i % self.adapt_buffer
        self._buf_core = self._buf_core.at[i].set(jp.asarray(core_prev))
        self._buf_action = self._buf_action.at[i].set(jp.asarray(action))
        self._buf_patch = self._buf_patch.at[i].set(patch)
        self._buf_target = self._buf_target.at[i].set(jp.asarray(target_norm))
        self._buf_i += 1
        self._buf_n = min(self._buf_n + 1, self.adapt_buffer)

        if self.adapt and self._buf_n >= 4:
            # Always the FULL adapt_buffer shape (masked, not sliced to _buf_n) so this jitted step
            # compiles once instead of retracing at every distinct buffer-fill count.
            mask = (jp.arange(self.adapt_buffer) < self._buf_n).astype(jp.float32)
            last = self._last_layer(self.params)
            last, self._opt_state = self._adapt_step_fn(
                last, self._opt_state, self.params, self._buf_core, self._buf_action, self._buf_patch,
                self._buf_target, mask)
            self.params = self._with_last_layer(self.params, last)
        return prequential_err

    def _adapt_step(self, last_layer, opt_state, params, core_buf, action_buf, patch_buf, target_buf, mask):
        def loss(last_layer):
            p = self._with_last_layer(params, last_layer)
            x = jp.concatenate([core_buf, action_buf, patch_buf], axis=-1)          # (B, in_dim)
            x = jp.broadcast_to(x, (self.K,) + x.shape)
            mean_n, _ = wwm.predict_batch(p, self.stats, x)                          # (K, B, out_dim)
            err = jp.sum((mean_n - target_buf[None]) ** 2, axis=-1)                  # (K, B)
            return jp.sum(err * mask[None]) / (self.K * jp.maximum(mask.sum(), 1.0))

        grads = jax.grad(loss)(last_layer)
        updates, opt_state = self._adapt_opt.update(grads, opt_state, last_layer)
        return optax.apply_updates(last_layer, updates), opt_state


# ------------------------------------------------------------------ structured-action MPC
# Raw per-joint-per-knot MPC (WalkMPC above) couldn't even stand (falls ~1.4s, barely past a
# zero-action policy's ~1s): tuning cost weights, the disagreement penalty, gradient-refine vs.
# CEM-only, and horizon length all left the outcome unchanged, and tracing the closed loop showed
# a slow, un-recovered drift rather than a single bad decision -- a raw 12-DoF-times-knots search
# space is just hard for CEM to search well. Fall back to a STRUCTURED action space: the same
# gait_bias (phase-keyed amplitudes) + balance_feedback (gravity/gyro PD) formulas walk_babble.py
# already uses, but with the amplitudes/gains as the thing CEM searches over (7 scalars, applied
# reactively every imagined step using that step's own predicted gravity/gyro/phase) instead of
# raw 12-times-knots joint targets. This also directly answers whether the open-loop knot-hold
# window (no correction between replans) was the problem: this action is closed-loop even *within*
# one planning horizon, reacting every model step, not just at replan boundaries.
GAIT_P_DIM = 7   # hip_amp, knee_amp, ankle_amp, kp_pitch, kd_pitch, kp_roll, kd_roll
# kp_pitch/kp_roll have a nonzero floor: tracing a walking failure showed CEM driving kp_pitch to 0
# exactly as the robot pitched forward and accelerated away (linvel ran to 2 m/s, gravity[0] to
# 0.74 -- an uncontrolled forward fall, not a walk) -- the model's belief apparently doesn't
# sufficiently penalize "no pitch correction while already leaning," so nothing stopped the
# optimizer from disabling it. A floor keeps balance correction always at least partly active.
GAIT_P_LO = jp.array([-1.2, -1.2, -1.2, 2.0, 0.0, 2.0, 0.0])
GAIT_P_HI = jp.array([1.2, 1.2, 1.2, 15.0, 1.5, 15.0, 1.5])
GAIT_P_INIT_STD = jp.array([0.3, 0.3, 0.3, 2.0, 0.2, 2.0, 0.2])


def structured_action(gravity, gyro, phase, gait_p):
    hip_amp, knee_amp, ankle_amp, kp_pitch, kd_pitch, kp_roll, kd_roll = gait_p
    a = wb.gait_bias(phase, hip_amp, knee_amp, ankle_amp) + wb.balance_feedback(
        gravity, gyro, kp_pitch, kd_pitch, kp_roll, kd_roll)
    return jp.clip(a, -1.0, 1.0)


class StructuredMPC:
    def __init__(self, wm_path: str, horizon: int = 36, hold: int = 36, n_samples: int = 128,
                n_iters: int = 3, n_elite: int = 16, refine_top: int = 4, grad_steps: int = 6,
                lr: float = 0.05, w_lin: float = 1.0, w_ang: float = 1.0, w_orient: float = 20.0,
                w_height: float = 15.0, w_smooth: float = 0.0, w_feet_phase: float = 10.0,
                w_disagree: float = 0.0, fall_penalty: float = 50.0, height_target: float = 0.75,
                phase_freq: float = 1.375, adapt: bool = True, adapt_lr: float = 2e-4,
                adapt_buffer: int = 32, seed: int = 0):
        """``gait_p`` can be per-KNOT (``horizon // hold`` of them, each held for ``hold`` control
        steps within the plan) instead of one constant set for the whole horizon -- tried on the
        hypothesis that CEM could plan e.g. a conservative opening knot then more committed
        stepping, now that horizon spans a full gait cycle. Tested at knots=6 (hold=6) and knots=2
        (hold=18) against the knots=1 baseline, same seeds, same search budget (n_samples=128,
        n_iters=3): both were worse on 5/6 and 6/6 seeds respectively (survival dropped to ~1-2s
        vs. ~3-5s) -- the larger search space needs more samples/iterations than this budget gives
        it, and the ACTION itself is already reactive every step (recomputed from that step's own
        gravity/gyro, not open-loop), so there was less to gain from knot-level scheduling than
        hoped. Default ``hold=horizon`` (knots=1) accordingly; raise it to explore per-knot again
        with a larger search budget if that trade later looks worth it."""
        assert horizon % hold == 0
        self.params, self.stats, meta, profile, piezo_gain = wwm.load(wm_path)
        self.K = meta["K"]
        self.horizon, self.hold, self.knots = horizon, hold, horizon // hold
        self.n_samples, self.n_iters, self.n_elite = n_samples, n_iters, n_elite
        self.refine_top, self.grad_steps, self.lr = refine_top, grad_steps, lr
        self.cost_kw = dict(w_lin=w_lin, w_ang=w_ang, w_orient=w_orient, w_height=w_height,
                            w_smooth=w_smooth, w_feet_phase=w_feet_phase, height_target=height_target)
        self.w_disagree, self.fall_penalty = w_disagree, fall_penalty
        self.default_q = jp.asarray(wm.DEFAULT_Q)
        self.KP, self.KD = jp.asarray(wm.KP), jp.asarray(wm.KD)
        self.action_scale = 0.25
        self.phase_dt = float(2 * np.pi * 0.02 * phase_freq)
        self.adapt = adapt
        self.adapt_lr, self.adapt_buffer = adapt_lr, adapt_buffer
        self.rng = np.random.default_rng(seed)
        self._H = self._res = self._cx = self._cy = None
        self._force_lo = self._force_hi = None
        self._init_params = jax.tree.map(lambda x: x, self.params)
        self._adapt_opt = optax.sgd(adapt_lr)
        self._plan_fn = None
        self._adapt_step_fn = jax.jit(self._adapt_step)
        self.reset()

    def set_terrain(self, terrain, force_lo, force_hi) -> None:
        self._terrain = terrain
        self._H = jp.asarray(terrain.H, dtype=jp.float32)
        self._res, self._cx, self._cy = terrain.res, terrain.cx, terrain.cy
        self._force_lo, self._force_hi = jp.asarray(force_lo), jp.asarray(force_hi)
        self._plan_fn = jax.jit(self._make_plan_fn())

    def reset(self, keep_adaptation: bool = False) -> None:
        self.mean = None
        self.phase = np.array([0.0, np.pi])
        self._act_step = 0     # real control steps since the last plan() call, for knot selection
        self._buf_core = jp.zeros((self.adapt_buffer, CORE_DIM))
        self._buf_action = jp.zeros((self.adapt_buffer, NU))
        self._buf_patch = jp.zeros((self.adapt_buffer, wwm.N_PATCH))
        self._buf_target = jp.zeros((self.adapt_buffer, wwm.RAW_OUT_DIM))
        self._buf_n = 0
        self._buf_i = 0
        if not keep_adaptation:
            self.params = jax.tree.map(lambda x: x, self._init_params)
            self._opt_state = self._adapt_opt.init(self._last_layer(self.params))

    def _last_layer(self, params):
        return {"W": params["W"][-1], "b": params["b"][-1]}

    def _with_last_layer(self, params, last):
        W = list(params["W"]); b = list(params["b"])
        W[-1], b[-1] = last["W"], last["b"]
        return {"W": W, "b": b}

    def _rollout_cost(self, params, core0, xy0, yaw0, phase0, a_prev, command, P):
        """P (n, knots, GAIT_P_DIM) -> cost (n,). Action is recomputed every step from that step's
        own predicted gravity/gyro/phase (closed-loop within the horizon), not held open-loop;
        which knot's gait_p is in force advances every ``hold`` steps."""
        K, n = self.K, P.shape[0]
        P_steps = jp.repeat(P, self.hold, axis=1)                            # (n, horizon, GAIT_P_DIM)
        core = jp.broadcast_to(core0, (K, n, CORE_DIM))
        xy = jp.broadcast_to(xy0, (K, n, 2))
        yaw = jp.broadcast_to(yaw0, (K, n))
        phase = jp.broadcast_to(phase0, (K, n, 2))
        last_action = jp.broadcast_to(a_prev, (n, NU))

        def action_of(core_kn, phase_kn, P_h):
            """core_kn (K,n,CORE_DIM), phase_kn (K,n,2), P_h (n,GAIT_P_DIM) -> action (n,NU), using
            the ENSEMBLE-MEAN gravity/gyro (members agreeing on a single reactive action, matching
            how a real controller would only see one, best-estimate state)."""
            gravity = core_kn[..., wwm.CORE_SLICE["gravity"]].mean(0)   # (n,3)
            gyro = core_kn[..., wwm.CORE_SLICE["gyro"]].mean(0)        # (n,3)
            ph = phase_kn.mean(0)                                     # (n,2)
            return jax.vmap(structured_action)(gravity, gyro, ph, P_h)

        def scan_step(carry, P_h):
            core, xy, yaw, phase, last_action, cost = carry
            action_h = action_of(core, phase, P_h)
            core_next, xy_next, yaw_next, raw = mpc_step(params, self.stats, self._H, self._res,
                                                          self._cx, self._cy, core, xy, yaw, action_h)
            phase_next = jp.mod(phase + self.phase_dt + jp.pi, 2 * jp.pi) - jp.pi
            step_c = step_cost(core_next, phase_next, command, action_h, last_action, self.default_q,
                               self._force_lo, self._force_hi, self.KP, self.KD, self.action_scale,
                               **self.cost_kw)
            step_c = step_c + terminal_penalty(core_next, self.fall_penalty)
            core_delta_norm = raw[..., :CORE_DIM] / self.stats["d_std"][:CORE_DIM]
            disagree = jp.var(core_delta_norm, axis=0).mean(-1)
            cost = cost + step_c.mean(0) + self.w_disagree * disagree
            return (core_next, xy_next, yaw_next, phase_next, action_h, cost), None

        init = (core, xy, yaw, phase, last_action, jp.zeros(n))
        (*_, cost), _ = jax.lax.scan(scan_step, init, P_steps.transpose(1, 0, 2))
        return cost

    def _make_plan_fn(self):
        def plan_fn(params, core0, xy0, yaw0, phase0, a_prev, command, mean_init, key):
            def cem_body(carry, key):
                mean, std = carry
                k1, k2 = jax.random.split(key)
                eps = jax.random.normal(k1, (self.n_samples, self.knots, GAIT_P_DIM))
                common = jax.random.normal(k2, (1, self.knots, GAIT_P_DIM))
                P = jp.clip(mean[None] + std[None] * (0.7 * eps + 0.7 * common), GAIT_P_LO, GAIT_P_HI)
                P = P.at[0].set(mean)
                cost = self._rollout_cost(params, core0, xy0, yaw0, phase0, a_prev, command, P)
                order = jp.argsort(cost)
                elite = P[order[: self.n_elite]]
                new_mean = elite.mean(0)
                new_std = jp.clip(elite.std(0), 0.03, None)
                return (new_mean, new_std), elite

            keys = jax.random.split(key, self.n_iters)
            init_std = jp.broadcast_to(GAIT_P_INIT_STD, (self.knots, GAIT_P_DIM))
            (mean, std), elites = jax.lax.scan(cem_body, (mean_init, init_std), keys)
            top = elites[-1][: self.refine_top]

            opt = optax.adam(self.lr)
            opt_state = opt.init(top)

            def refine_body(carry, _):
                top, opt_state = carry

                def loss_fn(top):
                    c = self._rollout_cost(params, core0, xy0, yaw0, phase0, a_prev, command, top)
                    return c.sum(), c

                (_, c), grads = jax.value_and_grad(loss_fn, has_aux=True)(top)
                updates, opt_state = opt.update(grads, opt_state, top)
                top = jp.clip(optax.apply_updates(top, updates), GAIT_P_LO, GAIT_P_HI)
                return (top, opt_state), None

            (top, _), _ = jax.lax.scan(refine_body, (top, opt_state), None, length=self.grad_steps)
            final_cost = self._rollout_cost(params, core0, xy0, yaw0, phase0, a_prev, command, top)
            best = jp.argmin(final_cost)
            return top[best], final_cost[best]

        return plan_fn

    def plan(self, core: np.ndarray, xy: np.ndarray, yaw: float, command: np.ndarray,
            a_prev: np.ndarray) -> np.ndarray:
        """Returns gait_p (knots, GAIT_P_DIM) and advances ``self.phase`` by one control step;
        resets the knot-selection counter ``act()`` uses. ``act()`` turns (the current knot's
        gait_p, current gravity/gyro/phase) into the actual 12-DoF action."""
        core0, xy0, yaw0 = jp.asarray(core), jp.asarray(xy), jp.asarray(yaw)
        ap, cmd, phase0 = jp.asarray(a_prev), jp.asarray(command), jp.asarray(self.phase)
        mean_init = self.mean if self.mean is not None else \
            jp.broadcast_to((GAIT_P_LO + GAIT_P_HI) / 2, (self.knots, GAIT_P_DIM))
        seed = int(self.rng.integers(0, 2**31 - 1))
        gait_p, cost = self._plan_fn(self.params, core0, xy0, yaw0, phase0, ap, cmd, mean_init,
                                     jax.random.PRNGKey(seed))
        self.mean = gait_p
        self.last_cost = float(cost)
        self._act_step = 0
        return np.asarray(gait_p)

    def act(self, gravity: np.ndarray, gyro: np.ndarray, gait_p: np.ndarray) -> np.ndarray:
        """``gait_p``: the full (knots, GAIT_P_DIM) plan from the last ``plan()`` call -- selects
        the knot for however many control steps have elapsed since then."""
        knot = min(self._act_step // self.hold, self.knots - 1)
        self._act_step += 1
        gait_p_now = gait_p[knot]
        a = np.asarray(structured_action(jp.asarray(gravity), jp.asarray(gyro), jp.asarray(self.phase),
                                         jp.asarray(gait_p_now)))
        self.phase = ((self.phase + self.phase_dt + np.pi) % (2 * np.pi)) - np.pi
        return a

    def observe(self, core_prev: np.ndarray, xy_prev: np.ndarray, yaw_prev: float,
               action: np.ndarray, core_now: np.ndarray, xy_now: np.ndarray, yaw_now: float) -> float:
        """Identical to ``WalkMPC.observe`` -- AdaJEPA-style last-layer adaptation on the real
        transition (see there for the design rationale)."""
        base_z = float(core_prev[0]) + float(we.terrain_height(self._H, self._res, self._cx, self._cy,
                                                                xy_prev[0], xy_prev[1], jp))
        patch = wwm.patch_from_terrain(self._H, self._res, self._cx, self._cy, jp.asarray(xy_prev),
                                       float(yaw_prev), base_z, jp)
        dxy = xy_now - xy_prev
        c, s = np.cos(yaw_prev), np.sin(yaw_prev)
        dxh, dyh = c * dxy[0] + s * dxy[1], -s * dxy[0] + c * dxy[1]
        dyaw = (yaw_now - yaw_prev + np.pi) % (2 * np.pi) - np.pi
        target_raw = np.concatenate([core_now - core_prev, [dxh, dyh, dyaw]])
        target_norm = (target_raw - np.asarray(self.stats["d_mean"])) / np.asarray(self.stats["d_std"])

        x = jp.concatenate([jp.asarray(core_prev), jp.asarray(action), patch])
        mean_n, _ = wwm.forward_step(self.params, self.stats, x)
        prequential_err = float(jp.mean((mean_n - jp.asarray(target_norm)[None]) ** 2))

        i = self._buf_i % self.adapt_buffer
        self._buf_core = self._buf_core.at[i].set(jp.asarray(core_prev))
        self._buf_action = self._buf_action.at[i].set(jp.asarray(action))
        self._buf_patch = self._buf_patch.at[i].set(patch)
        self._buf_target = self._buf_target.at[i].set(jp.asarray(target_norm))
        self._buf_i += 1
        self._buf_n = min(self._buf_n + 1, self.adapt_buffer)

        if self.adapt and self._buf_n >= 4:
            mask = (jp.arange(self.adapt_buffer) < self._buf_n).astype(jp.float32)
            last = self._last_layer(self.params)
            last, self._opt_state = self._adapt_step_fn(
                last, self._opt_state, self.params, self._buf_core, self._buf_action, self._buf_patch,
                self._buf_target, mask)
            self.params = self._with_last_layer(self.params, last)
        return prequential_err

    def _adapt_step(self, last_layer, opt_state, params, core_buf, action_buf, patch_buf, target_buf, mask):
        def loss(last_layer):
            p = self._with_last_layer(params, last_layer)
            x = jp.concatenate([core_buf, action_buf, patch_buf], axis=-1)
            x = jp.broadcast_to(x, (self.K,) + x.shape)
            mean_n, _ = wwm.predict_batch(p, self.stats, x)
            err = jp.sum((mean_n - target_buf[None]) ** 2, axis=-1)
            return jp.sum(err * mask[None]) / (self.K * jp.maximum(mask.sum(), 1.0))

        grads = jax.grad(loss)(last_layer)
        updates, opt_state = self._adapt_opt.update(grads, opt_state, last_layer)
        return optax.apply_updates(last_layer, updates), opt_state


# ------------------------------------------------------------------ deployment
class MPCWalker:
    """``StructuredMPC`` on the CPU deployment sim, matching ``PPOWalker``/``UnitreeWalker``'s
    ``reset``/``start``/``after_physics_step`` interface for ``walk_rollout.py``. Unlike those,
    doesn't use ``sense`` (piezo/height-map) at all -- MPC plans directly against the compact core
    state (computed via ``core_signals_cpu``) and the *known* terrain (a local patch, not the
    LiDAR-built map the PPO policy's observation used -- a caveat worth repeating alongside any
    result: MPC gets ground-truth terrain, the PPO baseline only gets what its LiDAR map built).

    Best config found this session (see project-walk-imagine memory): defaults below, replanning
    every 6 control steps regardless of the planning horizon/knot structure (those are internal to
    one ``plan()`` call, not the deployment replan rate) -- survives ~3-5s of real walking, well
    short of the real-physics PPO baseline's 32s but a large improvement over an untuned first
    attempt (~1s)."""

    REPLAN_EVERY_CTRL_STEPS = 6

    def __init__(self, wm_path: str, m, idx, terrain, adapt: bool = False, **mpc_kwargs):
        self.mpc = StructuredMPC(wm_path, adapt=adapt, **mpc_kwargs)
        force_lo, force_hi = m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1]
        self.mpc.set_terrain(terrain, force_lo, force_hi)
        self.terrain = terrain
        self.feet_site_ids = np.array([m.site("left_foot").id, m.site("right_foot").id])
        self.m = m
        self.reset()

    def reset(self) -> None:
        self.mpc.reset()
        self.action = np.zeros(NU)
        self.target = wm.DEFAULT_Q.copy()
        self.gait_p = np.broadcast_to((GAIT_P_LO + GAIT_P_HI) / 2, (self.mpc.knots, GAIT_P_DIM))
        self.physics_steps = 0
        self._cs_prev_for_adapt = None
        self._last_a_prev = np.zeros(NU)

    def start(self, data, idx, cmd: np.ndarray, sense: dict | None = None) -> np.ndarray:
        cs = core_signals_cpu(self.m, data, idx, self.terrain, wm.DEFAULT_Q, self.feet_site_ids)
        core = core_vec_np(cs)
        self.gait_p = self.mpc.plan(core, cs["xy"], cs["yaw"], cmd, self._last_a_prev)
        self._cs_prev_for_adapt = (core, cs["xy"], cs["yaw"], self._last_a_prev)
        self.action = self.mpc.act(cs["gravity"], cs["gyro"], self.gait_p)
        self._last_a_prev = self.action
        self.target = wm.DEFAULT_Q + self.action * self.mpc.action_scale
        return self.target

    def after_physics_step(self, data, idx, cmd: np.ndarray, sense: dict | None = None) -> np.ndarray:
        self.physics_steps += 1
        if self.physics_steps % wm.POLICY_DECIMATION != 0:
            return self.target
        cs = core_signals_cpu(self.m, data, idx, self.terrain, wm.DEFAULT_Q, self.feet_site_ids)
        ctrl_step = self.physics_steps // wm.POLICY_DECIMATION
        if ctrl_step % self.REPLAN_EVERY_CTRL_STEPS == 0:
            core = core_vec_np(cs)
            if self.mpc.adapt and self._cs_prev_for_adapt is not None:
                cp, xp_, yp, ap = self._cs_prev_for_adapt
                self.mpc.observe(cp, xp_, yp, ap, core, cs["xy"], cs["yaw"])
            self.gait_p = self.mpc.plan(core, cs["xy"], cs["yaw"], cmd, self._last_a_prev)
            self._cs_prev_for_adapt = (core, cs["xy"], cs["yaw"], self._last_a_prev)
        self.action = self.mpc.act(cs["gravity"], cs["gyro"], self.gait_p)
        self._last_a_prev = self.action
        self.target = wm.DEFAULT_Q + self.action * self.mpc.action_scale
        return self.target
