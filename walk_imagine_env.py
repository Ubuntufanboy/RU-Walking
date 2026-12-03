#!/usr/bin/env python3
"""``WalkImaginedEnv``: the same G1-walking MjxEnv interface as ``walk_mjx_env.WalkEnv``, but
stepped by a learned ``walk_worldmodel`` ensemble instead of real MuJoCo/MJX physics.

Reuses ``WalkEnv``'s exact, already-proven reward/termination/obs-noise/obs-assembly free
functions (``walk_mjx_env.compute_reward`` etc.) rather than learning a second approximation on
top of the dynamics model: only physics is imagined, everything else is reconstructed
analytically from the compact ``wm_state`` (see ``walk_worldmodel``) plus exogenous bookkeeping
carried in ``info``, exactly as ``WalkEnv.step`` carries it. This keeps ``OBS_LAYOUT``/
``OBS_SIZE`` byte-identical to real training, so a policy trained here loads through
``walk_policy.PPOWalker`` unmodified for deployment on real physics.

Episodes start by branching from a random row of a ``walk_babble.py`` replay buffer (a stand-in
for ``env.reset``, since the world model has no notion of the true reset distribution) and pick
one ensemble member as that episode's "hypothesis" of the dynamics. Cross-member disagreement is
a reward penalty (MOPO-style), not a done/truncation signal -- ``mujoco_playground``'s
``EpisodeWrapper`` unconditionally overwrites truncation, and an env-raised ``done`` triggers the
hard termination reward, so a disagreement-triggered ``done`` would silently corrupt training.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx
from mujoco_playground._src import mjx_env

import walk_model as wm
import walk_mjx_env as we
import walk_worldmodel as wwm
from walk_sensors import PIEZO_TAU, piezo_step_jax


def load_buffer(path: str, max_rows: int = 150_000, seed: int = 0, upright_only: bool = True) -> dict:
    """Branch points for ``reset``: post-transition rows of a babble buffer, falls excluded.

    ``upright_only`` (default True, departs from the approved plan's "uniform over the buffer"
    reset): babble is mostly toppling on this terrain (see [[project-walk-imagine]] memory --
    roughly 37% of rows are upright), so a uniform reset would start most PPO episodes already
    falling, regardless of policy, filling the batch with termination penalties and little
    learning signal. Both the real ``WalkEnv.reset`` and the replay-check gate already start
    upright; PPO branching should match rather than be the odd one out."""
    z = np.load(path)
    keep = z["done_next"] < 0.5
    if upright_only:
        keep = keep & _upright_mask(z["core_next"])
    fields = ["core_next", "xy_next", "yaw_next", "phase_next", "phase_dt", "feet_air_time_next",
              "last_contact_next", "swing_peak_next", "last_act_next"]
    data = {k: z[k][keep] for k in fields}
    n = len(data["core_next"])
    print(f"replay buffer: {n} rows kept from {len(z['done_next'])} "
          f"({'upright, non-fall' if upright_only else 'non-fall'})", flush=True)
    if n > max_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_rows, replace=False)
        data = {k: v[idx] for k, v in data.items()}
    return {k: jp.asarray(v) for k, v in data.items()}


class WalkImaginedEnv(mjx_env.MjxEnv):
    def __init__(self, wm_path: str, buffer_path: str, config=None, config_overrides=None,
                lambda_disagree: float = 0.05, buffer_max_rows: int = 150_000, buffer_seed: int = 0,
                buffer_upright_only: bool = True):
        config = we.default_config() if config is None else config
        super().__init__(config, config_overrides)
        c = self._config
        self._lambda_disagree = float(lambda_disagree)

        self._params, self._stats, meta, profile, piezo_gain = wwm.load(wm_path)
        self.K = meta["K"]
        self._profile = jp.asarray(profile)
        self._piezo_gain = jp.asarray(piezo_gain)

        self._terrain = wm.training_terrain(amp_max=c.terrain.amp_max, seed=c.terrain.seed, res=c.terrain.res,
                                            half=c.terrain.half, flat_radius=c.terrain.flat_radius)
        self._H = jp.asarray(self._terrain.H, dtype=jp.float32)
        self._tres, self._tcx, self._tcy = self._terrain.res, self._terrain.cx, self._terrain.cy

        spec = wm.build_walk_spec(self._terrain, collisions="feet", obstacles=False, studio=False)
        self._mj_model = spec.compile()
        self._mjx_model = mjx.put_model(self._mj_model)
        m = self._mj_model
        lo, hi = m.jnt_range[1:].T
        mid, rng_ = (lo + hi) / 2, hi - lo
        self._soft_lo, self._soft_hi = jp.asarray(mid - 0.475 * rng_), jp.asarray(mid + 0.475 * rng_)
        self._force_lo, self._force_hi = jp.asarray(m.actuator_forcerange[:, 0]), jp.asarray(m.actuator_forcerange[:, 1])

        self._default = jp.asarray(wm.DEFAULT_Q)
        self._KP, self._KD = jp.asarray(wm.KP), jp.asarray(wm.KD)
        self._piezo_alpha = float(np.exp(-c.ctrl_dt / PIEZO_TAU))
        self._buffer = load_buffer(buffer_path, max_rows=buffer_max_rows, seed=buffer_seed,
                                   upright_only=buffer_upright_only)
        self._n_buffer = self._buffer["core_next"].shape[0]
        self._xml_path = f"walk_imagine_env.WalkImaginedEnv({wm_path})"

    # ------------------------------------------------------------ accessors
    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return wm.NU

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    def sample_command(self, rng):
        return we.sample_command(rng, self._config.command)

    def _tau(self, q_raw, qd, action):
        target = self._default + action * self._config.action_scale
        tau = self._KP * (target - q_raw) - self._KD * qd
        return jp.clip(tau, self._force_lo, self._force_hi)

    # ------------------------------------------------------------ reset / step
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k1, k2, k3 = jax.random.split(rng, 4)
        idx = jax.random.randint(k1, (), 0, self._n_buffer)
        row = jax.tree.map(lambda v: v[idx], self._buffer)
        core, xy, yaw = row["core_next"], row["xy_next"], row["yaw_next"]
        member = jax.random.randint(k2, (), 0, self.K)

        cs = wwm.unpack_core(core)
        piezo = wwm.split_foot_load(cs["foot_load"], self._profile, jp)
        info = {
            "rng": rng, "step": 0, "command": self.sample_command(k3), "last_act": row["last_act_next"],
            "xy": xy, "yaw": yaw, "wm_member": member, "piezo_v": jp.zeros_like(piezo), "piezo_F": piezo,
            "feet_air_time": row["feet_air_time_next"], "last_contact": row["last_contact_next"] > 0.5,
            "swing_peak": row["swing_peak_next"], "phase": row["phase_next"], "phase_dt": row["phase_dt"],
        }
        metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.reward.scales.keys()}
        metrics["disagreement"] = jp.zeros(())
        obs = self._get_obs(core, xy, yaw, info)
        return mjx_env.State(core, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        core_next, xy_next, yaw_next, disagreement, oob = self._predict(
            state.data, state.info["xy"], state.info["yaw"], action, state.info["wm_member"])
        return self._advance(state, action, core_next, xy_next, yaw_next, disagreement, oob)

    def _predict(self, core_prev, xy_prev, yaw_prev, action, member):
        """World-model half of a step: dynamics only, no obs/reward/termination/bookkeeping.

        Split out from ``_advance`` so ``walk_checks.py``'s rung 8a can call ``_advance``
        directly with a known real-physics next state, isolating wiring bugs from model error.
        """
        cs_prev = wwm.unpack_core(core_prev)
        terrain_z_prev = we.terrain_height(self._H, self._tres, self._tcx, self._tcy, xy_prev[0], xy_prev[1], jp)
        base_z_prev = cs_prev["height"][0] + terrain_z_prev
        patch_prev = wwm.patch_from_terrain(self._H, self._tres, self._tcx, self._tcy, xy_prev, yaw_prev,
                                            base_z_prev, jp)

        core_delta_all, pose_delta_all = wwm.step_members(self._params, self._stats, core_prev, action, patch_prev)
        core_delta_norm = core_delta_all / self._stats["d_std"][:wwm.CORE_DIM]
        disagreement = jp.var(core_delta_norm, axis=0).mean()
        core_next = core_prev + core_delta_all[member]
        dxh, dyh, dyaw = pose_delta_all[member]

        # An off-support silu MLP is roughly linear, so a rollout that drifts off the training
        # distribution can grow its own predicted delta without bound -- clip to the input stats'
        # range (this is the *input* normalization, so x_mean/x_std's core slice is exactly "core
        # values the model was trained on") and flag it as its own termination condition, rather
        # than let inf/nan reach the reward/obs math or, worse, brax's running-stat normalizer.
        mu, sd = self._stats["x_mean"][:wwm.CORE_DIM], self._stats["x_std"][:wwm.CORE_DIM]
        oob = (jp.abs(core_next - mu) > 8 * sd).any() | ~jp.isfinite(core_next).all()
        core_next = jp.clip(jp.nan_to_num(core_next), mu - 8 * sd, mu + 8 * sd)

        cs_next = wwm.unpack_core(core_next)
        foot_load = jp.clip(cs_next["foot_load"], 0.0, None)
        gravity = cs_next["gravity"] / (jp.linalg.norm(cs_next["gravity"]) + 1e-6)
        core_next = wwm.pack_core(cs_next["height"], cs_next["gyro"], gravity, cs_next["linvel"],
                                  cs_next["q"], cs_next["qd"], foot_load, cs_next["clear"], jp)

        cw, sw = jp.cos(yaw_prev), jp.sin(yaw_prev)
        xy_next = xy_prev + jp.array([cw * dxh - sw * dyh, sw * dxh + cw * dyh])
        yaw_next = jp.mod(yaw_prev + dyaw + jp.pi, 2 * jp.pi) - jp.pi
        return core_next, xy_next, yaw_next, disagreement, oob

    def _advance(self, state, action, core_next, xy_next, yaw_next, disagreement, oob=False):
        """Obs/reward/termination/bookkeeping half of a step, given a next ``(core, xy, yaw)``
        from either ``_predict`` (real use, ``oob`` set) or ground truth (rung 8a, ``oob`` default
        False -- there's nothing to bound when the next state is real physics, not a prediction)."""
        info = dict(state.info)
        c = self._config
        info["rng"], noise_rng, k_cmd = jax.random.split(info["rng"], 3)

        cs_next = wwm.unpack_core(core_next)
        foot_load, gravity, clear = cs_next["foot_load"], cs_next["gravity"], cs_next["clear"]
        q_raw, qd, height, gyro, linvel = (cs_next["q"] + self._default, cs_next["qd"], cs_next["height"][0],
                                           cs_next["gyro"], cs_next["linvel"])

        contact = foot_load > 10.0
        contact_filt = contact | info["last_contact"]
        first_contact = (info["feet_air_time"] > 0.0) * contact_filt
        feet_air_time = info["feet_air_time"] + self.dt
        swing_peak = jp.maximum(info["swing_peak"], clear)
        tau = self._tau(q_raw, qd, action)

        terrain_z_next = we.terrain_height(self._H, self._tres, self._tcx, self._tcy, xy_next[0], xy_next[1], jp)
        base_z_next = height + terrain_z_next
        taxel_load = wwm.split_foot_load(foot_load, self._profile, jp)
        piezo_v = piezo_step_jax(info["piezo_v"], info["piezo_F"], taxel_load, self._piezo_alpha)
        info["piezo_v"], info["piezo_F"] = piezo_v, taxel_load

        cells = we.hmap_cells(xy_next, yaw_next, jp)
        cell_z = we.terrain_height(self._H, self._tres, self._tcx, self._tcy, cells[:, 0], cells[:, 1], jp)
        foot_z = terrain_z_next + (-wm.SOLE_Z) + clear
        # Gain corrects scale only (fit from real vs. reconstructed std); the filter state above
        # stays unscaled so it keeps integrating in physically-meaningful (uncorrected) units.
        gyro_n, gravity_n, q_n, qd_n, cell_z_n, piezo_n = we.apply_obs_noise(
            noise_rng, gyro, gravity, q_raw, qd, cell_z, foot_z, piezo_v * self._piezo_gain, c.noise)
        obs_state = we.assemble_obs(gyro_n, gravity_n, info["command"], q_n, qd_n, info["last_act"], info["phase"],
                                    piezo_n, base_z_next, cell_z_n, jp)
        priv = we.build_privileged(obs_state, gyro, gravity, linvel, height, base_z_next, cell_z, taxel_load, tau,
                                   feet_air_time, jp)
        obs = {"state": obs_state, "privileged_state": priv}

        done = we.compute_termination(gravity[2], height, jp.isnan(core_next).any(),
                                      jp.isnan(jp.array([xy_next[0], xy_next[1], yaw_next])).any()) | oob
        rewards = we.compute_reward(gyro, gravity, q_raw, qd, height, linvel, info["command"], action,
                                    info["last_act"], info["phase"], contact, clear, first_contact, feet_air_time,
                                    tau, done, self._default, self._soft_lo, self._soft_hi, c.reward, jp)
        rewards = {k: v_ * c.reward.scales[k] for k, v_ in rewards.items()}
        rewards["impact"] = jp.zeros(())        # needs the real sub-step peak force; scale is negligible (-2e-4)
        reward = (sum(rewards.values()) - self._lambda_disagree * disagreement) * self.dt

        info["step"] += 1
        info["phase"] = jp.fmod(info["phase"] + info["phase_dt"] + jp.pi, 2 * jp.pi) - jp.pi
        info["last_act"] = action
        info["command"] = jp.where(info["step"] > c.command.resample_steps, self.sample_command(k_cmd),
                                   info["command"])
        info["step"] = jp.where(done | (info["step"] > c.command.resample_steps), 0, info["step"])
        info["feet_air_time"] = feet_air_time * ~contact
        info["last_contact"] = contact
        info["swing_peak"] = swing_peak * ~contact
        info["xy"], info["yaw"] = xy_next, yaw_next

        metrics = dict(state.metrics)
        for k, v_ in rewards.items():
            metrics[f"reward/{k}"] = v_
        metrics["disagreement"] = disagreement
        return state.replace(data=core_next, obs=obs, reward=reward, done=done.astype(reward.dtype),
                             metrics=metrics, info=info)

    def _get_obs(self, core, xy, yaw, info) -> dict[str, jax.Array]:
        """Used only by reset (step inlines the same sequence around the world-model call)."""
        info["rng"], noise_rng = jax.random.split(info["rng"])
        cs = wwm.unpack_core(core)
        terrain_z = we.terrain_height(self._H, self._tres, self._tcx, self._tcy, xy[0], xy[1], jp)
        base_z = cs["height"][0] + terrain_z
        gravity = cs["gravity"] / (jp.linalg.norm(cs["gravity"]) + 1e-6)
        q_raw = cs["q"] + self._default
        cells = we.hmap_cells(xy, yaw, jp)
        cell_z = we.terrain_height(self._H, self._tres, self._tcx, self._tcy, cells[:, 0], cells[:, 1], jp)
        foot_z = terrain_z + (-wm.SOLE_Z) + cs["clear"]
        gyro_n, gravity_n, q_n, qd_n, cell_z_n, piezo_n = we.apply_obs_noise(
            noise_rng, cs["gyro"], gravity, q_raw, cs["qd"], cell_z, foot_z,
            info["piezo_v"] * self._piezo_gain, self._config.noise)
        state = we.assemble_obs(gyro_n, gravity_n, info["command"], q_n, qd_n, info["last_act"], info["phase"],
                                piezo_n, base_z, cell_z_n, jp)
        tau = self._tau(q_raw, cs["qd"], jp.zeros(wm.NU))
        priv = we.build_privileged(state, cs["gyro"], gravity, cs["linvel"], cs["height"][0], base_z, cell_z,
                                   info["piezo_F"], tau, info["feet_air_time"], jp)
        return {"state": state, "privileged_state": priv}


# ------------------------------------------------------------------ replay-check CLI
def _upright_mask(core_batch) -> np.ndarray:
    """Rows worth starting a replay-check episode from: standing, not mid-fall.

    ``load_buffer`` keeps every non-``done`` babble row as a possible branch point, including ones
    a split second before a topple; scoring the known-good policy from those isn't a fair test of
    the world model (it would fall in real physics too), so both the good and null policy in
    ``replay_check`` start from the same upright subset instead of ``WalkImaginedEnv``'s full buffer."""
    cs = wwm.unpack_core(core_batch)
    gravity_z = np.asarray(cs["gravity"])[:, 2]
    height = np.asarray(cs["height"])[:, 0]
    gyro = np.asarray(cs["gyro"])
    return (gravity_z < -0.9) & (height > 0.65) & (np.linalg.norm(gyro, axis=-1) < 2.0)


def replay_check(wm_path: str, buffer_path: str, policy_dir: str, n_envs: int = 256,
                 episode_length: int = 200, seed: int = 0, lambda_disagree: float = 0.0,
                 ppo_horizon: int = 48) -> bool:
    """Does the fitted world model support the known-good real-physics policy?

    Runs ``policy_dir`` (a ``walk_train.py`` checkpoint, e.g. ``results_walk/ppo/gpu_61749857_5``)
    inside ``WalkImaginedEnv`` for ``episode_length`` steps from upright babble branch points, and
    contrasts it against a zero-action ("null") policy from the *same* starts -- rung 1 shows the
    G1 cannot stand on passive PD alone, so a faithful model must make the null policy fall within
    about 1-2 s. Survival alone isn't enough: an under-trained, over-stable model (little
    disagreement, no learned falling) can pass a survival-only check while being useless for RL,
    exactly the failure mode a toy smoke-scale model showed in testing. This is the cheapest check
    that says whether imagined PPO can work at all -- if the good policy doesn't clearly outlast
    the null policy here, the problem is the model or the data, not PPO hyperparameters, and
    training would just waste GPU hours.
    """
    import json

    from brax.io import model as brax_model
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    env = WalkImaginedEnv(wm_path, buffer_path, lambda_disagree=lambda_disagree)
    cfg = json.load(open(os.path.join(policy_dir, "config.json")))
    layout = [[name, n] for name, n in we.OBS_LAYOUT]
    if cfg["obs_layout"] != layout:
        raise ValueError(f"{policy_dir} was trained with obs layout {cfg['obs_layout']}, code has {layout}")
    net = ppo_networks.make_ppo_networks(
        {k: tuple(v) for k, v in cfg["observation_size"].items()}, wm.NU,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(cfg["network"]["policy_hidden_layer_sizes"]),
        value_hidden_layer_sizes=tuple(cfg["network"]["value_hidden_layer_sizes"]),
        policy_obs_key="state", value_obs_key="privileged_state")
    params = brax_model.load_params(os.path.join(policy_dir, "params.pkl"))
    good_policy = jax.jit(ppo_networks.make_inference_fn(net)(params, deterministic=True))
    null_policy = jax.jit(lambda obs, key: (jp.zeros(wm.NU), None))

    upright = _upright_mask(env._buffer["core_next"])
    if upright.sum() < n_envs:
        raise RuntimeError(f"only {int(upright.sum())} upright babble rows, need >= {n_envs}; "
                           "babble may not contain a real standing phase")
    upright_idx = jp.asarray(np.flatnonzero(upright))

    def rollout(rng, policy):
        r0, r1, r2 = jax.random.split(rng, 3)
        buf_idx = upright_idx[jax.random.randint(r0, (), 0, upright_idx.shape[0])]
        row = jax.tree.map(lambda v: v[buf_idx], env._buffer)
        cs = wwm.unpack_core(row["core_next"])
        member = jax.random.randint(r1, (), 0, env.K)
        piezo = wwm.split_foot_load(cs["foot_load"], env._profile, jp)
        info = {"rng": r2, "step": 0, "command": env.sample_command(r2), "last_act": row["last_act_next"],
               "xy": row["xy_next"], "yaw": row["yaw_next"], "wm_member": member, "piezo_v": jp.zeros_like(piezo),
               "piezo_F": piezo, "feet_air_time": row["feet_air_time_next"],
               "last_contact": row["last_contact_next"] > 0.5, "swing_peak": row["swing_peak_next"],
               "phase": row["phase_next"], "phase_dt": row["phase_dt"]}
        metrics = {f"reward/{k}": jp.zeros(()) for k in env._config.reward.scales.keys()}
        metrics["disagreement"] = jp.zeros(())
        obs0 = env._get_obs(row["core_next"], row["xy_next"], row["yaw_next"], info)
        state0 = mjx_env.State(row["core_next"], obs0, jp.zeros(()), jp.zeros(()), metrics, info)

        def body(carry, key):
            state, alive, surv, trk_sum, dis_sum = carry
            action, _ = policy(state.obs, key)
            state2 = env.step(state, action)
            still_alive = alive.astype(jp.int32)
            surv2 = surv + still_alive
            # tracking_lin_vel + tracking_ang_vel, both already scaled by their reward.scales weight
            # -- unlike net reward (dominated by negative pose/orientation/stand_still terms, can be
            # negative even for a good walk), this is a positive quantity to calibrate lambda against.
            trk = state2.metrics["reward/tracking_lin_vel"] + state2.metrics["reward/tracking_ang_vel"]
            # jp.where, not `* still_alive`: an OOB-clipped-but-still-huge imagined state could make
            # trk/disagreement inf on the step it dies; inf * 0 is nan, which would poison the sum.
            trk_sum2 = trk_sum + jp.where(alive, trk, 0.0)
            dis_sum2 = dis_sum + jp.where(alive, state2.metrics["disagreement"], 0.0)
            alive2 = alive & (~state2.done.astype(bool))
            return (state2, alive2, surv2, trk_sum2, dis_sum2), None

        keys = jax.random.split(r1, episode_length)
        init = (state0, jp.asarray(True), jp.zeros((), jp.int32), jp.zeros(()), jp.zeros(()))
        (_, _, surv, trk_sum, dis_sum), _ = jax.lax.scan(body, init, keys)
        surv_f = jp.maximum(surv, 1)
        return surv, trk_sum / surv_f, dis_sum / surv_f

    rngs = jax.random.split(jax.random.PRNGKey(seed), n_envs)
    surv_g, trk_g, dis_g = jax.jit(jax.vmap(lambda r: rollout(r, good_policy)))(rngs)
    surv_n, *_ = jax.jit(jax.vmap(lambda r: rollout(r, null_policy)))(rngs)
    surv_g, trk_g, dis_g = (np.asarray(x) for x in (surv_g, trk_g, dis_g))
    surv_n = np.asarray(surv_n)
    frac_g, frac_n = surv_g / episode_length, surv_n / episode_length

    margin = frac_g.mean() - frac_n.mean()
    ok = bool(frac_g.mean() >= 0.6 and margin >= 0.3)
    print(f"replay-check: good-policy survival {frac_g.mean() * 100:.1f}% of {episode_length} steps "
          f"(median {np.median(frac_g) * 100:.1f}%), null-policy survival {frac_n.mean() * 100:.1f}%, "
          f"margin {margin * 100:.1f} pts", flush=True)
    horiz_g, horiz_n = (surv_g >= ppo_horizon).mean(), (surv_n >= ppo_horizon).mean()
    print(f"  at the PPO branch horizon ({ppo_horizon} steps, stricter than the {episode_length}-step "
          f"gate above): good-policy survival {horiz_g * 100:.1f}%, null-policy {horiz_n * 100:.1f}% "
          f"-- if the gate above FAILs but this margin is clear, that matters for what to report", flush=True)
    suggested_lambda = 0.2 * trk_g.mean() / max(float(dis_g.mean()), 1e-6)
    print(f"  good-policy alive-step means: tracking_lin_vel+tracking_ang_vel/step {trk_g.mean():.3f}, "
          f"normalized disagreement {dis_g.mean():.4f} -- suggested --lambda-disagree ~= "
          f"{suggested_lambda:.3f} (targets penalty ~= 20% of the tracking reward; net reward can be "
          f"negative even for a good walk, so don't calibrate against it)", flush=True)
    print("PASS" if ok else "FAIL", flush=True)
    return ok


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--babble", required=True)
    ap.add_argument("--policy", required=True, help="walk_train.py checkpoint dir, e.g. results_walk/ppo/gpu_.../")
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--episode-length", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ok = replay_check(args.wm, args.babble, args.policy, args.n_envs, args.episode_length, args.seed)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
