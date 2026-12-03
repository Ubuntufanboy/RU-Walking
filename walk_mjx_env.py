#!/usr/bin/env python3
"""MJX/Playground training env: G1 joystick walking on rough terrain with piezo soles + LiDAR height map.

Same robot as the CPU sim (``walk_model.build_walk_spec``, feet-only collisions),
12 leg PD targets at 50 Hz, 10 physics substeps of 2 ms. The piezo charge-amp
filter runs inside the substep scan at 500 Hz, exactly like ``walk_sensors.PiezoSole``.

Policy observation ("state", 300):
  pelvis gyro 3 | projected gravity 3 | command 3 | q - q0 12 | qdot 12 |
  last action 12 | gait phase cos/sin 4 | piezo taxel volts 64 | height map 187
The height map is what the CPU sim builds from LiDAR (``walk_sensors.ElevationMap``);
in training it is the exact terrain at the same cells plus noise and dropout.
The critic additionally sees privileged terms ("privileged_state").

Rewards and the gait-phase clock are adapted from Playground's G1 joystick task.
The terrain is one large field whose roughness grows with distance from the
centre; random spawn points act as a curriculum.
"""
from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import gait, mjx_env

import walk_model as wm
from walk_sensors import (HMAP_NOMINAL, HMAP_X, HMAP_Y, N_HMAP, PIEZO_LSB, PIEZO_NOISE, PIEZO_TAU, PIEZO_VMAX,
                          piezo_step_jax, taxel_load_from_sensors)

N_PIEZO = 2 * wm.N_TAXEL
OBS_LAYOUT = [("gyro", 3), ("gravity", 3), ("command", 3), ("q", wm.NU), ("qd", wm.NU), ("last_act", wm.NU),
              ("phase", 4), ("piezo", N_PIEZO), ("hmap", N_HMAP)]
OBS_SIZE = sum(n for _, n in OBS_LAYOUT)      # 300
FOOT_SOLE = -wm.SOLE_Z                        # ankle_roll_link origin height above the ground (flat foot)


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=wm.SIM_DT,
        episode_length=1000,
        action_repeat=1,
        action_scale=0.25,
        impl="jax",
        naconmax=8 * 8192,       # contacts, summed over all envs (Warp); walk_train sets it per env count
        naccdmax=4 * 8192,       # convex/heightfield collision scratch, summed over all envs (Warp)
        njmax=1700,
        solver_iterations=10,
        ls_iterations=20,
        terrain=config_dict.create(amp_max=0.10, half=15.0, res=0.05, seed=0, flat_radius=2.0),
        noise=config_dict.create(level=1.0, gyro=0.2, gravity=0.05, joint_pos=0.03, joint_vel=1.5,
                                 hmap=0.02, hmap_dropout=0.1),
        reward=config_dict.create(
            scales=config_dict.create(
                tracking_lin_vel=1.0, tracking_ang_vel=0.75, ang_vel_xy=-0.15, orientation=-2.0,
                base_height=-5.0, action_rate=-0.01, torques=-1e-5, feet_air_time=2.0, feet_slip=-0.25,
                feet_phase=1.0, stand_still=-1.0, termination=-100.0, pose=-0.1, dof_pos_limits=-1.0,
                impact=-2e-4),
            tracking_sigma=0.25, max_foot_height=0.12, base_height_target=0.75, max_impact=700.0),
        push=config_dict.create(enable=True, interval_range=[5.0, 10.0], magnitude_range=[0.1, 1.0]),
        command=config_dict.create(lin_vel_x=[-0.5, 1.0], lin_vel_y=[-0.4, 0.4], ang_vel_yaw=[-0.8, 0.8],
                                   zero_prob=0.1, resample_steps=500),
    )


# --------------------------------------------------------------- shared helpers (numpy or jax)
def hmap_cells(base_xy, yaw, xp):
    """World xy of the height-map cells (N_HMAP, 2); same ordering as walk_sensors.hmap_points."""
    gx, gy = np.meshgrid(HMAP_X, HMAP_Y, indexing="ij")
    gx, gy = xp.asarray(gx.ravel()), xp.asarray(gy.ravel())
    c, s = xp.cos(yaw), xp.sin(yaw)
    return xp.stack([base_xy[0] + c * gx - s * gy, base_xy[1] + s * gx + c * gy], -1)


def terrain_height(H, res, cx, cy, x, y, xp):
    """Bilinear lookup, same as walk_model.Terrain.height."""
    nrow, ncol = H.shape
    hx, hy = 0.5 * (ncol - 1) * res, 0.5 * (nrow - 1) * res
    u = xp.clip((x - cx + hx) / res, 0, ncol - 1.000001)
    v = xp.clip((y - cy + hy) / res, 0, nrow - 1.000001)
    c0, r0 = xp.floor(u).astype(int), xp.floor(v).astype(int)
    fu, fv = u - c0, v - r0
    return ((1 - fu) * (1 - fv) * H[r0, c0] + fu * (1 - fv) * H[r0, c0 + 1]
            + (1 - fu) * fv * H[r0 + 1, c0] + fu * fv * H[r0 + 1, c0 + 1])


def yaw_of(quat, xp):
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]
    return xp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def projected_gravity(xmat_pelvis_site, xp):
    return xmat_pelvis_site.T @ xp.array([0.0, 0.0, -1.0])


def ground_fallback(foot_z, xp):
    """Ground height guess for unmapped height-map cells: under the feet."""
    return xp.mean(foot_z) - FOOT_SOLE


def assemble_obs(gyro, gravity, command, q, qd, last_act, phase, piezo, base_z, cell_z, xp):
    """Policy observation vector, identical for training (jax) and deployment (numpy)."""
    hm = xp.clip(base_z - cell_z - HMAP_NOMINAL, -1.0, 1.0)
    ph = xp.concatenate([xp.cos(phase), xp.sin(phase)])
    return xp.concatenate([gyro, gravity, command, q - wm.DEFAULT_Q, qd, last_act, ph, piezo, hm])


def build_privileged(state, gyro, gravity, linvel, height, base_z, cell_z, F, actuator_force, feet_air_time, xp):
    """Critic observation ("privileged_state"): state plus raw/ground-truth terms. Shared by WalkEnv and
    walk_imagine_env.WalkImaginedEnv (which passes reconstructed F/actuator_force instead of real ones)."""
    return xp.concatenate([state, gyro, gravity, linvel, xp.array([height]),
                           xp.clip(base_z - cell_z - HMAP_NOMINAL, -1, 1), F / 100.0,
                           actuator_force / 50.0, feet_air_time,
                           (F.reshape(2, -1).sum(1) > 10.0).astype(xp.float32)])


def sample_command(rng, cmd_cfg):
    """Uniform-random joystick command, zeroed with probability cmd_cfg.zero_prob (jax only)."""
    k1, k2, k3, k4 = jax.random.split(rng, 4)
    cmd = jp.array([jax.random.uniform(k1, minval=cmd_cfg.lin_vel_x[0], maxval=cmd_cfg.lin_vel_x[1]),
                    jax.random.uniform(k2, minval=cmd_cfg.lin_vel_y[0], maxval=cmd_cfg.lin_vel_y[1]),
                    jax.random.uniform(k3, minval=cmd_cfg.ang_vel_yaw[0], maxval=cmd_cfg.ang_vel_yaw[1])])
    return jp.where(jax.random.bernoulli(k4, cmd_cfg.zero_prob), jp.zeros(3), cmd)


def apply_obs_noise(rng, gyro, gravity, q, qd, cell_z, foot_z, piezo_v, noise_cfg):
    """Sensor noise applied before assembling the policy observation (jax only, MJX training path)."""
    c = noise_cfg
    ks = jax.random.split(rng, 7)
    u = lambda k, x, s: x + (2 * jax.random.uniform(k, x.shape) - 1) * c.level * s
    noisy_z = cell_z + c.hmap * c.level * jax.random.normal(ks[4], cell_z.shape)
    drop = jax.random.bernoulli(ks[5], c.hmap_dropout * c.level, cell_z.shape)
    noisy_z = jp.where(drop, ground_fallback(foot_z, jp), noisy_z)
    v = piezo_v + PIEZO_NOISE * jax.random.normal(ks[6], (N_PIEZO,))
    piezo = jp.clip(jp.round(v / PIEZO_LSB) * PIEZO_LSB, -PIEZO_VMAX, PIEZO_VMAX)
    return (u(ks[0], gyro, c.gyro), u(ks[1], gravity, c.gravity), u(ks[2], q, c.joint_pos),
            u(ks[3], qd, c.joint_vel), noisy_z, piezo)


def compute_termination(gravity_z, height, qpos_isnan, qvel_isnan):
    """Episode-ending condition: fallen, buried, or diverged. Shared by WalkEnv and WalkImaginedEnv."""
    return (gravity_z > -0.5) | (height < 0.45) | qpos_isnan | qvel_isnan


def compute_reward(gyro, gravity, q, qd, height, linvel, cmd, action, last_act, phase, contact, clear,
                   first_contact, feet_air_time, tau, done, default_q, soft_lo, soft_hi, r_cfg, xp):
    """Unscaled reward terms -- identical formulas to WalkEnv's real-physics reward, minus "impact"
    (needs the sub-step peak contact force, which isn't part of the compact world-model state).
    Shared by WalkEnv (real physics) and WalkImaginedEnv (world-model rollouts)."""
    rz = gait.get_rz(phase, swing_height=r_cfg.max_foot_height)
    moving = (xp.linalg.norm(cmd) > 0.01) | (xp.linalg.norm(linvel[:2]) > 0.1)
    air = xp.clip((feet_air_time - 0.2) * first_contact, max=0.3)
    return {
        "tracking_lin_vel": xp.exp(-xp.sum(xp.square(cmd[:2] - linvel[:2])) / r_cfg.tracking_sigma),
        "tracking_ang_vel": xp.exp(-xp.square(cmd[2] - gyro[2]) / r_cfg.tracking_sigma),
        "ang_vel_xy": xp.sum(xp.square(gyro[:2])),
        "orientation": xp.sum(xp.square(gravity[:2])),
        "base_height": xp.square(height - r_cfg.base_height_target),
        "action_rate": xp.sum(xp.square(action - last_act)),
        "torques": xp.sum(xp.square(tau)),
        "feet_air_time": xp.sum(air),
        "feet_slip": xp.linalg.norm(linvel[:2]) * xp.sum(contact),
        "feet_phase": xp.exp(-xp.sum(xp.square(clear - rz)) / 0.01) * moving,
        "stand_still": xp.sum(xp.abs(q - default_q)) * (xp.linalg.norm(cmd) < 0.01),
        "termination": done,
        "pose": xp.sum(xp.square(q - default_q)),
        "dof_pos_limits": xp.sum(xp.clip(soft_lo - q, 0.0) + xp.clip(q - soft_hi, 0.0)),
    }


# --------------------------------------------------------------- env
class WalkEnv(mjx_env.MjxEnv):
    def __init__(self, config: config_dict.ConfigDict | None = None, config_overrides=None):
        config = default_config() if config is None else config
        super().__init__(config, config_overrides)
        c = self._config
        self._terrain = wm.training_terrain(amp_max=c.terrain.amp_max, seed=c.terrain.seed, res=c.terrain.res,
                                            half=c.terrain.half, flat_radius=c.terrain.flat_radius)
        spec = wm.build_walk_spec(self._terrain, collisions="feet", obstacles=False, studio=False)
        spec.option.iterations = c.solver_iterations
        spec.option.ls_iterations = c.ls_iterations
        self._mj_model = spec.compile()
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=c.impl)
        if c.impl == "warp":
            # Keep contact/collision overflow warnings (they mean dropped contacts), but not the solver and
            # linesearch iteration-limit ones, which print a line per step per env.
            from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType as O
            o = self._mjx_model.opt
            quiet = int(O.ALL) & ~(int(O.ITERATIONS) | int(O.LS_ITERATIONS))
            self._mjx_model = self._mjx_model.replace(opt=o.replace(_impl=o._impl.replace(warn_overflow=quiet)))
        self._idx = wm.index(self._mj_model)
        i = self._idx
        self._H = jp.asarray(self._terrain.H, dtype=jp.float32)
        self._tres, self._tcx, self._tcy = self._terrain.res, self._terrain.cx, self._terrain.cy
        self._taxel_adr = jp.asarray(i.taxel_sensor_adr)
        self._foot_bodies = jp.asarray(i.foot_bodies)
        self._qadr, self._vadr = jp.asarray(i.qadr), jp.asarray(i.vadr)
        m = self._mj_model
        self._gyro_adr = int(m.sensor_adr[m.sensor("imu_gyro").id])
        self._imu_site = i.imu_site
        self._feet_site = jp.asarray([m.site("left_foot").id, m.site("right_foot").id])
        lo, hi = m.jnt_range[1:].T
        mid, rng_ = (lo + hi) / 2, hi - lo
        self._soft_lo, self._soft_hi = jp.asarray(mid - 0.475 * rng_), jp.asarray(mid + 0.475 * rng_)
        self._alpha = float(np.exp(-self.sim_dt / PIEZO_TAU))
        self._default = jp.asarray(wm.DEFAULT_Q)
        self._spawn_half = c.terrain.half - 2.0
        self._xml_path = "walk_model.build_walk_spec"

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

    # ------------------------------------------------------------ helpers
    def _theight(self, x, y):
        return terrain_height(self._H, self._tres, self._tcx, self._tcy, x, y, jp)

    def _taxel_loads(self, data):
        return taxel_load_from_sensors(data.sensordata, self._taxel_adr,
                                       data.xmat[self._foot_bodies], wm.N_TAXEL, jp)

    def sample_command(self, rng):
        return sample_command(rng, self._config.command)

    # ------------------------------------------------------------ reset / step
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k1, k2, k3, k4, k5 = jax.random.split(rng, 6)
        xy = jax.random.uniform(k1, (2,), minval=-self._spawn_half, maxval=self._spawn_half)
        yaw = jax.random.uniform(k2, minval=-jp.pi, maxval=jp.pi)
        q = self._default * jax.random.uniform(k3, (wm.NU,), minval=0.9, maxval=1.1)
        qpos = jp.zeros(self._mj_model.nq)
        z0 = self._theight(xy[0], xy[1]) + wm.SPAWN_Z + 0.02
        qpos = qpos.at[0:3].set(jp.array([xy[0], xy[1], z0]))
        qpos = qpos.at[3:7].set(jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)]))
        qpos = qpos.at[self._qadr].set(q)
        qvel = jp.zeros(self._mj_model.nv).at[0:6].set(jax.random.uniform(k4, (6,), minval=-0.3, maxval=0.3))
        data = mjx_env.make_data(self._mj_model, qpos=qpos, qvel=qvel, ctrl=q, impl=self._mjx_model.impl.value,
                                 naconmax=self._config.naconmax, naccdmax=self._config.naccdmax,
                                 njmax=self._config.njmax)
        data = mjx.forward(self._mjx_model, data)
        F = self._taxel_loads(data)
        rng, kf = jax.random.split(rng)
        freq = jax.random.uniform(kf, minval=1.25, maxval=1.5)
        rng, kp = jax.random.split(rng)
        push_iv = jax.random.uniform(kp, minval=self._config.push.interval_range[0],
                                     maxval=self._config.push.interval_range[1])
        info = {
            "rng": rng, "step": 0, "command": self.sample_command(k5),
            "last_act": jp.zeros(wm.NU), "piezo_v": jp.zeros(N_PIEZO), "piezo_F": F,
            "feet_air_time": jp.zeros(2), "last_contact": jp.zeros(2, dtype=bool), "swing_peak": jp.zeros(2),
            "phase_dt": 2 * jp.pi * self.dt * freq, "phase": jp.array([0.0, jp.pi]),
            "push_step": 0, "push_interval_steps": jp.round(push_iv / self.dt).astype(jp.int32),
        }
        metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.reward.scales.keys()}
        obs = self._get_obs(data, info, F)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def _physics(self, data, targets, v, F_prev):
        """n_substeps of physics with the 500 Hz piezo filter; returns data, v, F."""
        def sub(carry, _):
            d, v, Fp = carry
            d = mjx.step(self._mjx_model, d.replace(ctrl=targets))
            F = self._taxel_loads(d)
            v = piezo_step_jax(v, Fp, F, self._alpha)
            return (d, v, F), jp.max(F.reshape(2, -1).sum(1))
        (data, v, F), peak = jax.lax.scan(sub, (data, v, F_prev), (), self.n_substeps)
        return data, v, F, jp.max(peak)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = dict(state.info)
        c = self._config
        info["rng"], k1, k2, k3 = jax.random.split(info["rng"], 4)
        theta = jax.random.uniform(k1, maxval=2 * jp.pi)
        mag = jax.random.uniform(k2, minval=c.push.magnitude_range[0], maxval=c.push.magnitude_range[1])
        push = jp.array([jp.cos(theta), jp.sin(theta)]) * mag * c.push.enable
        push *= jp.mod(info["push_step"] + 1, info["push_interval_steps"]) == 0
        data = state.data.replace(qvel=state.data.qvel.at[:2].add(push))

        targets = self._default + action * c.action_scale
        data, v, F, peak = self._physics(data, targets, info["piezo_v"], info["piezo_F"])
        info["piezo_v"], info["piezo_F"] = v, F

        foot_load = F.reshape(2, -1).sum(1)
        contact = foot_load > 10.0
        contact_filt = contact | info["last_contact"]
        first_contact = (info["feet_air_time"] > 0.0) * contact_filt
        info["feet_air_time"] = info["feet_air_time"] + self.dt
        pf = data.site_xpos[self._feet_site]
        clear = pf[:, 2] - self._theight(pf[:, 0], pf[:, 1]) - FOOT_SOLE
        info["swing_peak"] = jp.maximum(info["swing_peak"], clear)

        obs = self._get_obs(data, info, F)
        done = self._get_termination(data)
        rewards = self._get_reward(data, action, info, done, first_contact, contact, clear, peak)
        rewards = {k: v_ * c.reward.scales[k] for k, v_ in rewards.items()}
        reward = sum(rewards.values()) * self.dt

        info["step"] += 1
        info["push_step"] += 1
        info["phase"] = jp.fmod(info["phase"] + info["phase_dt"] + jp.pi, 2 * jp.pi) - jp.pi
        info["last_act"] = action
        info["command"] = jp.where(info["step"] > c.command.resample_steps, self.sample_command(k3), info["command"])
        info["step"] = jp.where(done | (info["step"] > c.command.resample_steps), 0, info["step"])
        info["feet_air_time"] = info["feet_air_time"] * ~contact
        info["last_contact"] = contact
        info["swing_peak"] = info["swing_peak"] * ~contact
        metrics = dict(state.metrics)
        for k, v_ in rewards.items():
            metrics[f"reward/{k}"] = v_
        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(reward.dtype),
                             metrics=metrics, info=info)

    # ------------------------------------------------------------ world-model core signal
    def core_signals(self, data) -> dict[str, jax.Array]:
        """Ground-truth ``walk_worldmodel`` core signal (real physics), for ``walk_babble.py``
        and the rung-8 analytic-reconstruction check. ``q`` is offset by ``DEFAULT_Q`` (network
        input convention); reward/obs/termination free functions above expect raw q, so callers
        add ``self._default`` back."""
        gyro, gravity, q, qd, base, yaw, linvel = self._signals(data)
        height = base[2] - self._theight(base[0], base[1])
        F = self._taxel_loads(data)
        foot_load = F.reshape(2, -1).sum(1)
        pf = data.site_xpos[self._feet_site]
        clear = pf[:, 2] - self._theight(pf[:, 0], pf[:, 1]) - FOOT_SOLE
        return {"height": height[None], "gyro": gyro, "gravity": gravity, "linvel": linvel,
                "q": q - self._default, "qd": qd, "foot_load": foot_load, "clear": clear,
                "xy": base[:2], "yaw": yaw, "base_z": base[2], "F": F}

    # ------------------------------------------------------------ obs / termination / reward
    def _signals(self, data):
        R = data.site_xmat[self._imu_site]
        gyro = data.sensordata[self._gyro_adr:self._gyro_adr + 3]
        gravity = projected_gravity(R, jp)
        q, qd = data.qpos[self._qadr], data.qvel[self._vadr]
        base = data.qpos[0:3]
        yaw = yaw_of(data.qpos[3:7], jp)
        linvel = R.T @ data.qvel[0:3]
        return gyro, gravity, q, qd, base, yaw, linvel

    def _get_obs(self, data, info, F) -> dict[str, jax.Array]:
        gyro, gravity, q, qd, base, yaw, linvel = self._signals(data)
        info["rng"], noise_rng = jax.random.split(info["rng"])
        cells = hmap_cells(base[:2], yaw, jp)
        cell_z = self._theight(cells[:, 0], cells[:, 1])
        foot_z = data.xpos[self._foot_bodies][:, 2]
        gyro_n, gravity_n, q_n, qd_n, cell_z_n, piezo = apply_obs_noise(
            noise_rng, gyro, gravity, q, qd, cell_z, foot_z, info["piezo_v"], self._config.noise)
        state = assemble_obs(gyro_n, gravity_n, info["command"], q_n, qd_n, info["last_act"],
                             info["phase"], piezo, base[2], cell_z_n, jp)
        height = base[2] - self._theight(base[0], base[1])
        priv = build_privileged(state, gyro, gravity, linvel, height, base[2], cell_z, F,
                                data.actuator_force, info["feet_air_time"], jp)
        return {"state": state, "privileged_state": priv}

    def _get_termination(self, data):
        gravity = projected_gravity(data.site_xmat[self._imu_site], jp)
        height = data.qpos[2] - self._theight(data.qpos[0], data.qpos[1])
        return compute_termination(gravity[2], height, jp.isnan(data.qpos).any(), jp.isnan(data.qvel).any())

    def _get_reward(self, data, action, info, done, first_contact, contact, clear, peak) -> dict[str, Any]:
        r = self._config.reward
        gyro, gravity, q, qd, base, yaw, linvel = self._signals(data)
        height = base[2] - self._theight(base[0], base[1])
        rewards = compute_reward(gyro, gravity, q, qd, height, linvel, info["command"], action, info["last_act"],
                                 info["phase"], contact, clear, first_contact, info["feet_air_time"],
                                 data.actuator_force, done, self._default, self._soft_lo, self._soft_hi, r, jp)
        rewards["impact"] = jp.clip(peak - r.max_impact, 0.0)
        return rewards


def domain_randomize(model: mjx.Model, rng: jax.Array, taxel_geoms: np.ndarray, pelvis: int):
    """Per-env friction, joint friction/armature, link masses and payload (after Playground's G1)."""
    tg = jp.asarray(taxel_geoms.ravel())

    @jax.vmap
    def rand(rng):
        k = jax.random.split(rng, 5)
        fr = jax.random.uniform(k[0], minval=0.4, maxval=1.2)
        geom_friction = model.geom_friction.at[tg, 0].set(fr)
        floss = model.dof_frictionloss.at[6:].multiply(jax.random.uniform(k[1], (wm.NU,), minval=0.5, maxval=2.0))
        arm = model.dof_armature.at[6:].multiply(jax.random.uniform(k[2], (wm.NU,), minval=1.0, maxval=1.05))
        mass = model.body_mass * jax.random.uniform(k[3], (model.nbody,), minval=0.9, maxval=1.1)
        mass = mass.at[pelvis].add(jax.random.uniform(k[4], minval=-1.0, maxval=3.0))
        return geom_friction, floss, arm, mass

    geom_friction, floss, arm, mass = rand(rng)
    in_axes = jax.tree_util.tree_map(lambda x: None, model)
    in_axes = in_axes.tree_replace({"geom_friction": 0, "dof_frictionloss": 0, "dof_armature": 0, "body_mass": 0})
    model = model.tree_replace({"geom_friction": geom_friction, "dof_frictionloss": floss,
                                "dof_armature": arm, "body_mass": mass})
    return model, in_axes
