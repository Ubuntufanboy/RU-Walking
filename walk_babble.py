#!/usr/bin/env python3
"""Real-physics transition collector for ``walk_worldmodel.py``.

Batched ``WalkEnv`` (real MJX physics, same bumpy terrain as the direct-physics PPO
baseline) rollouts under a gait-biased babbling policy, logged as
``(core_prev, action, patch_prev) -> (core_next, pose_delta)`` transitions plus the
bookkeeping ``walk_imagine_env.WalkImaginedEnv.reset`` needs to branch an imagined
episode from any row.

Hand-rolled ``jax.lax.scan`` over ``WalkEnv.step`` with a *manual* masked reset --
not ``wrapper.wrap_for_brax_training``'s ``BraxAutoResetWrapper``, which overwrites
``state.data``/``state.obs`` with a cached reset state before a transition can be
read, destroying exactly the ``s'`` this script needs.

Babble policy (single round, per the approved plan): not zero-mean noise around the
standing pose -- on bumpy terrain that falls almost immediately and yields almost no
stepping/contact data. Instead a mild open-loop stepping bias (hip-pitch/knee/ankle
offsets keyed to the same gait-phase clock the reward uses) plus smooth low-pass
noise on top, so the robot actually steps, contacts, and sometimes falls/recovers.
"""
from __future__ import annotations

import argparse
import os
import time

import jax
import jax.numpy as jp
import numpy as np

import walk_model as wm
import walk_mjx_env as we
import walk_worldmodel as wwm

HERE = wm.HERE
_LI = {name: i for i, name in enumerate(wm.LEG_JOINTS)}
_HIP = jp.array([_LI["left_hip_pitch_joint"], _LI["right_hip_pitch_joint"]])
_HIP_ROLL = jp.array([_LI["left_hip_roll_joint"], _LI["right_hip_roll_joint"]])
_HIP_YAW = jp.array([_LI["left_hip_yaw_joint"], _LI["right_hip_yaw_joint"]])
_KNEE = jp.array([_LI["left_knee_joint"], _LI["right_knee_joint"]])
_ANKLE = jp.array([_LI["left_ankle_pitch_joint"], _LI["right_ankle_pitch_joint"]])
_ANKLE_ROLL = jp.array([_LI["left_ankle_roll_joint"], _LI["right_ankle_roll_joint"]])
# hip_yaw gets no gait_bias/balance_feedback term at all, and knee only a modest half-sine, so both
# reduce to (near-)pure low-pass noise -- whose steady-state std is sigma*sqrt((1-alpha)/(1+alpha)),
# ~0.12 at the default sigma=0.45. The real trained policy uses both at std ~0.58-0.71 (see
# balance_feedback's docstring for how this was diagnosed); boost their noise sigma to ~2.5 (steady-
# state std ~0.62) so the world model sees this part of action-space explored at all.
_BOOSTED_NOISE = jp.array([_LI["left_hip_yaw_joint"], _LI["right_hip_yaw_joint"],
                           _LI["left_knee_joint"], _LI["right_knee_joint"]])


def gait_bias(phase, hip_amp: float, knee_amp: float, ankle_amp: float):
    """phase (2,) [left, right] -> action-space joint-target bias (NU,)."""
    s = jp.sin(phase)
    b = jp.zeros(wm.NU)
    b = b.at[_HIP].set(hip_amp * s)
    b = b.at[_KNEE].set(knee_amp * jp.clip(s, 0.0, None))
    b = b.at[_ANKLE].set(-ankle_amp * s)
    return b


def balance_feedback(gravity, gyro, kp_pitch: float = 2.0, kd_pitch: float = 0.2,
                     kp_roll: float = 4.5, kd_roll: float = 0.4):
    """Ankle/hip PD on projected gravity + gyro (both legs, no contact gating -- a simple whole-
    body correction, not the real per-stance-foot ankle/hip strategy). A first-attempt dry run
    with pure open-loop gait bias showed a ~0.9 s mean segment length (most envs toppling well
    under the ~1.5 s budget useful stepping data would want). A raw-MuJoCo CPU sweep (no Amarel
    time needed) found this whole-body correction plateaus around kp~10 (mean ~1.1-1.2 s either
    way) with no further gain from higher kp or a lighter open-loop gait -- consistent with
    applying the same correction to the swing leg as the stance leg (real ankle/hip strategies
    only correct through the stance foot) being the structural limit, not the gain.

    But kp=10 turned out to matter for a different reason: the first full-scale gate run FAILED
    (a real, good policy scored *worse* than a zero-action policy inside the fitted world model),
    and the diagnosis was an action-distribution mismatch, not a state-distribution one -- babble's
    actions were 43% saturated at the +/-1 clip (real policy: 3.7%), because kp=10*gravity easily
    exceeds 1 even for a mild lean, so ankle/hip pitch-roll spent most of their time slammed to the
    rails instead of exploring the moderate, continuously-varying range the real policy uses
    (std ~0.45-0.55 there, vs babble's 0.74-0.92). kp=3 was chosen to land in that range without
    re-running the local survival sweep (which showed no significant survival difference between
    kp=1.2 and kp=10 to begin with, so there's no known survival cost to paying here).

    Signs verified empirically (a from-first-principles guess for roll was wrong): from UnitreeWalker's
    settled stand, perturbing the ankle_pitch ctrl by +/-0.15/+/-0.3 and stepping 25-100 ms gives a
    clean, consistent dG0/d(ankle_pitch) > 0 and dG1/d(ankle_roll) < 0 -- so the restoring feedback is
    -kp*g0 for pitch (already the sign here) but +kp*g1 for roll (not -kp*g1)."""
    pitch = -kp_pitch * gravity[0] - kd_pitch * gyro[1]
    roll = kp_roll * gravity[1] - kd_roll * gyro[0]
    b = jp.zeros(wm.NU)
    b = b.at[_ANKLE].add(pitch)
    b = b.at[_HIP].add(0.5 * pitch)
    # Roll is hip-weighted, opposite of pitch's ankle-weighting: the real trained policy's action
    # std is *higher* on hip_roll (0.73-0.76) than ankle_roll (0.43-0.44) (see this function's
    # docstring), the reverse of what an even or ankle-heavy split produces.
    b = b.at[_ANKLE_ROLL].add(0.5 * roll)
    b = b.at[_HIP_ROLL].add(roll)
    return b


def collect(env: we.WalkEnv, n_envs: int, chunk_steps: int, seed: int, sigma: float = 0.45,
           boosted_sigma: float = 2.5, noise_tau: float = 0.15, hip_amp: float = 0.55,
           knee_amp: float = 0.5, ankle_amp: float = 0.25) -> dict:
    """One self-contained chunk: fresh ``n_envs`` reset, ``chunk_steps`` of masked-reset scan.

    Chunks don't carry state into each other (see ``collect_to_parts``) -- each is its own babble
    collection, small enough that a Warp OOM (known to happen every ~5-35 min of MJX/Warp
    stepping on Amarel) loses only the in-flight chunk, and cheap enough to redo on a resume.
    """
    alpha = float(np.exp(-env.dt / noise_tau))
    sigma_vec = jp.full(wm.NU, sigma).at[_BOOSTED_NOISE].set(boosted_sigma)
    H, res, cx, cy = env._H, env._tres, env._tcx, env._tcy

    def core_vec(cs):
        return wwm.pack_core(cs["height"], cs["gyro"], cs["gravity"], cs["linvel"], cs["q"], cs["qd"],
                             cs["foot_load"], cs["clear"], jp)

    def one_step(carry, key):
        state, noise = carry
        k_eps, k_reset = jax.random.split(key)
        eps = jax.random.normal(k_eps, (wm.NU,))
        noise = alpha * noise + (1 - alpha) * sigma_vec * eps

        cs_prev = env.core_signals(state.data)
        fb = balance_feedback(cs_prev["gravity"], cs_prev["gyro"])
        action = jp.clip(gait_bias(state.info["phase"], hip_amp, knee_amp, ankle_amp) + fb + noise, -1.0, 1.0)
        patch_prev = wwm.patch_from_terrain(H, res, cx, cy, cs_prev["xy"], cs_prev["yaw"], cs_prev["base_z"], jp)

        next_state = env.step(state, action)
        cs_next = env.core_signals(next_state.data)

        dxy = cs_next["xy"] - cs_prev["xy"]
        c, s = jp.cos(cs_prev["yaw"]), jp.sin(cs_prev["yaw"])
        dxh, dyh = c * dxy[0] + s * dxy[1], -s * dxy[0] + c * dxy[1]
        dyaw = jp.mod(cs_next["yaw"] - cs_prev["yaw"] + jp.pi, 2 * jp.pi) - jp.pi

        row = dict(
            core_prev=core_vec(cs_prev), action=action, patch_prev=patch_prev, core_next=core_vec(cs_next),
            pose_delta=jp.stack([dxh, dyh, dyaw]), xy_prev=cs_prev["xy"], yaw_prev=cs_prev["yaw"],
            xy_next=cs_next["xy"], yaw_next=cs_next["yaw"], phase_next=next_state.info["phase"],
            phase_dt=next_state.info["phase_dt"], feet_air_time_next=next_state.info["feet_air_time"],
            last_contact_next=next_state.info["last_contact"].astype(jp.float32),
            swing_peak_next=next_state.info["swing_peak"], last_act_next=action,
            done_next=next_state.done, taxel_F=cs_next["F"], piezo_v_next=next_state.info["piezo_v"],
        )

        reset_state = env.reset(k_reset)
        done = next_state.done > 0.5
        # mjx.Data.where, not a plain tree_map: MJX-Warp pools some fields (e.g. contact scratch)
        # across the whole vmapped batch rather than per env, and Data.where knows which of its
        # fields are and aren't meant to be masked per env (see the DATA_NON_VMAP-driven branch in
        # mjx.Data.where) -- a naive jax.tree.map(where, ...) mismatches their leading dim under Warp.
        merged_data = next_state.data.where(done, reset_state.data)
        merged_obs = jax.tree.map(lambda a, b: jp.where(done, a, b), reset_state.obs, next_state.obs)
        merged_info = jax.tree.map(lambda a, b: jp.where(done, a, b), reset_state.info, next_state.info)
        merged = next_state.replace(data=merged_data, obs=merged_obs, info=merged_info)
        noise = jp.where(done, jp.zeros(wm.NU), noise)
        return (merged, noise), row

    collect_v = jax.jit(jax.vmap(lambda rk, sk: jax.lax.scan(one_step, (env.reset(rk), jp.zeros(wm.NU)), sk)))

    rng = jax.random.PRNGKey(seed)
    r_reset, r_steps = jax.random.split(rng)
    reset_keys = jax.random.split(r_reset, n_envs)
    step_keys = jax.random.split(r_steps, n_envs * chunk_steps).reshape(n_envs, chunk_steps, 2)
    _, rows = collect_v(reset_keys, step_keys)
    rows = jax.tree.map(lambda x: np.asarray(x), rows)

    flat = {k: v.reshape(n_envs * chunk_steps, *v.shape[2:]) for k, v in rows.items()}
    done = flat.pop("done_next")
    seg_local = np.concatenate(
        [np.zeros((n_envs, 1), np.int32), np.cumsum(done.reshape(n_envs, chunk_steps)[:, :-1] > 0.5, axis=1)],
        axis=1)
    flat["seg_id"] = (np.arange(n_envs)[:, None] * (chunk_steps + 1) + seg_local).reshape(-1).astype(np.int32)
    flat["done_next"] = done
    return flat


def collect_to_parts(env: we.WalkEnv, n_envs: int, n_steps: int, chunk_steps: int, seed: int,
                     part_dir: str, **kw) -> list[str]:
    """Run enough independent ``collect`` chunks to cover ``n_steps`` total, each written straight
    to its own part file as soon as it finishes -- so a Warp OOM partway through a full 4096x500
    collection loses at most the in-flight chunk, not the whole run, and a re-submitted job skips
    every part that already exists on disk instead of recomputing it."""
    os.makedirs(part_dir, exist_ok=True)
    n_chunks = -(-n_steps // chunk_steps)          # ceil div
    part_paths, t0 = [], time.time()
    for c in range(n_chunks):
        cs = min(chunk_steps, n_steps - c * chunk_steps)
        part_path = os.path.join(part_dir, f"data.part{c:04d}.npz")
        part_paths.append(part_path)
        if os.path.exists(part_path):
            print(f"  chunk {c + 1}/{n_chunks}: {part_path} exists, skipping", flush=True)
            continue
        data = collect(env, n_envs, cs, seed=seed * 1_000_003 + c, **kw)
        np.savez_compressed(part_path, **data)
        print(f"  chunk {c + 1}/{n_chunks}: {cs} steps -> {part_path} ({time.time() - t0:.0f}s elapsed)", flush=True)
    return part_paths


def merge_parts(part_paths: list[str]) -> dict:
    """Concatenate part files into one buffer, offsetting each part's ``seg_id`` so segments from
    different (independent) chunks never collide."""
    merged, offset = None, 0
    for path in part_paths:
        part = dict(np.load(path))
        local_max = int(part["seg_id"].max())      # before offsetting -- offset must grow by the
        part["seg_id"] = part["seg_id"] + offset    # part's own span, not span-plus-running-offset
        offset += local_max + 1
        if merged is None:
            merged = {k: [v] for k, v in part.items()}
        else:
            for k, v in part.items():
                merged[k].append(v)
    return {k: np.concatenate(v, axis=0) for k, v in merged.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=4096)
    ap.add_argument("--n-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--impl", default="warp", choices=["jax", "warp"])
    ap.add_argument("--chunk-steps", type=int, default=50)
    ap.add_argument("--out", default=os.path.join(HERE, "results_walk", "babble", "run0", "data.npz"))
    args = ap.parse_args()

    if args.impl == "warp":
        import warp as wp
        wp.init()
        wp.set_mempool_release_threshold("cuda:0", 0)

    cfg = we.default_config()
    cfg.impl = args.impl
    cfg.naconmax, cfg.naccdmax = args.n_envs * 256, args.n_envs * 192
    env = we.WalkEnv(cfg)

    part_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "parts")
    part_paths = collect_to_parts(env, args.n_envs, args.n_steps, args.chunk_steps, args.seed, part_dir)
    data = merge_parts(part_paths)
    n = len(data["seg_id"])
    n_falls = int(data["done_next"].sum())
    print(f"rows={n}  falls={n_falls} ({100 * n_falls / n:.1f}%)  "
          f"mean |linvel_xy|={np.linalg.norm(data['core_next'][:, wwm.CORE_SLICE['linvel']][:, :2], axis=1).mean():.3f} "
          f"mean foot_load={data['core_next'][:, wwm.CORE_SLICE['foot_load']].mean():.1f} N", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **data)
    print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
