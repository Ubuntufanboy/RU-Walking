#!/usr/bin/env python3
"""Walking controllers for the CPU sim.

UnitreeWalker runs Unitree's pretrained G1 locomotion policy
(unitree_rl_gym ``deploy/pre_train/g1/motion.pt``, BSD-3; see assets/README).
The observation is rebuilt exactly as in their ``deploy/deploy_mujoco/deploy_mujoco.py``
with ``configs/g1.yaml``: 47 numbers, updated every 10 physics steps (50 Hz).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from walk_model import DEFAULT_Q, HERE, NU, POLICY_DECIMATION, SIM_DT, WalkIndex

UNITREE_POLICY = os.path.join(HERE, "assets", "g1_motion.pt")


def projected_gravity(quat: np.ndarray) -> np.ndarray:
    """Gravity direction in the base frame, as ``get_gravity_orientation`` in deploy_mujoco.py."""
    qw, qx, qy, qz = quat
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])


class UnitreeWalker:
    ANG_VEL_SCALE, DOF_POS_SCALE, DOF_VEL_SCALE = 0.25, 1.0, 0.05
    ACTION_SCALE = 0.25
    CMD_SCALE = np.array([2.0, 2.0, 0.25])
    PERIOD = 0.8

    def __init__(self, path: str = UNITREE_POLICY):
        torch.set_num_threads(1)
        self.policy = torch.jit.load(path)
        self.policy.eval()
        self.reset()

    def reset(self) -> None:
        """Zero the LSTM state (mutated in place by forward) and the phase counter."""
        with torch.no_grad():
            self.policy.hidden_state.zero_()
            self.policy.cell_state.zero_()
        self.action = np.zeros(NU, dtype=np.float32)
        self.target = DEFAULT_Q.copy()
        self.physics_steps = 0

    def start(self, data, idx: WalkIndex, cmd: np.ndarray, sense: dict | None = None) -> np.ndarray:
        return self.target            # deploy_mujoco.py holds the default pose for the first 10 steps

    def after_physics_step(self, data, idx: WalkIndex, cmd: np.ndarray, sense: dict | None = None) -> np.ndarray:
        """Call once after every mj_step; returns the PD joint target for the next step."""
        self.physics_steps += 1
        if self.physics_steps % POLICY_DECIMATION == 0:
            self.target = self._act(data, idx, cmd)
        return self.target

    def _act(self, data, idx: WalkIndex, cmd: np.ndarray) -> np.ndarray:
        t = self.physics_steps * SIM_DT
        phase = t % self.PERIOD / self.PERIOD
        obs = np.zeros(47, dtype=np.float32)
        obs[0:3] = data.qvel[3:6] * self.ANG_VEL_SCALE
        obs[3:6] = projected_gravity(data.qpos[3:7])
        obs[6:9] = cmd * self.CMD_SCALE
        obs[9:21] = (data.qpos[idx.qadr] - DEFAULT_Q) * self.DOF_POS_SCALE
        obs[21:33] = data.qvel[idx.vadr] * self.DOF_VEL_SCALE
        obs[33:45] = self.action
        obs[45:47] = np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)
        with torch.no_grad():
            self.action = self.policy(torch.from_numpy(obs).unsqueeze(0)).numpy().squeeze().astype(np.float32)
        return self.action * self.ACTION_SCALE + DEFAULT_Q


class PPOWalker:
    """Our PPO policy (walk_train.py) on the CPU sim.

    Builds the observation with ``walk_mjx_env.assemble_obs`` -- the same code the
    MJX env uses -- from the CPU sensors: IMU gyro, joint encoders, piezo taxel
    voltages and the LiDAR elevation map (``sense`` from walk_rollout).
    """

    PHASE_FREQ = 1.375            # Hz, middle of the training range U(1.25, 1.5)

    def __init__(self, run_dir: str):
        import json

        import jax
        from brax.io import model as brax_model
        from brax.training.acme import running_statistics
        from brax.training.agents.ppo import networks as ppo_networks

        import walk_mjx_env as we
        self.we, self.jax = we, jax
        cfg = json.load(open(os.path.join(run_dir, "config.json")))
        layout = [[name, n] for name, n in we.OBS_LAYOUT]
        if cfg["obs_layout"] != layout:
            raise ValueError(f"{run_dir} was trained with obs layout {cfg['obs_layout']}, code has {layout}")
        self.cfg = cfg
        net = ppo_networks.make_ppo_networks(
            {k: tuple(v) for k, v in cfg["observation_size"].items()}, NU,
            preprocess_observations_fn=running_statistics.normalize,
            policy_hidden_layer_sizes=tuple(cfg["network"]["policy_hidden_layer_sizes"]),
            value_hidden_layer_sizes=tuple(cfg["network"]["value_hidden_layer_sizes"]),
            policy_obs_key="state", value_obs_key="privileged_state")
        params = brax_model.load_params(os.path.join(run_dir, "params.pkl"))
        self.policy = jax.jit(ppo_networks.make_inference_fn(net)(params, deterministic=True))
        self.priv = np.zeros(cfg["observation_size"]["privileged_state"][0], np.float32)
        self.action_scale = cfg["env"]["action_scale"]
        self.phase_dt = 2 * np.pi * 0.02 * self.PHASE_FREQ
        self.key = jax.random.PRNGKey(0)
        self.reset()

    def reset(self) -> None:
        self.action = np.zeros(NU, dtype=np.float32)
        self.target = DEFAULT_Q.copy()
        self.phase = np.array([0.0, np.pi])
        self.ticks = 0
        self.physics_steps = 0

    def start(self, data, idx: WalkIndex, cmd: np.ndarray, sense: dict) -> np.ndarray:
        self.target = self._act(data, idx, cmd, sense)
        return self.target

    def after_physics_step(self, data, idx: WalkIndex, cmd: np.ndarray, sense: dict | None = None) -> np.ndarray:
        self.physics_steps += 1
        if self.physics_steps % POLICY_DECIMATION == 0:
            self.target = self._act(data, idx, cmd, sense)
        return self.target

    def observe(self, data, idx: WalkIndex, cmd, sense) -> np.ndarray:
        we = self.we
        gyro = data.sensor("imu_gyro").data.copy()
        gravity = we.projected_gravity(data.site_xmat[idx.imu_site].reshape(3, 3), np)
        return we.assemble_obs(gyro, gravity, np.asarray(cmd, float), data.qpos[idx.qadr], data.qvel[idx.vadr],
                               self.action, self.phase, sense["piezo"], data.qpos[2], sense["cell_z"], np)

    def _act(self, data, idx: WalkIndex, cmd, sense) -> np.ndarray:
        obs = self.observe(data, idx, cmd, sense)
        a = self.policy({"state": obs.astype(np.float32), "privileged_state": self.priv}, self.key)[0]
        self.action = np.asarray(a, dtype=np.float32)
        if self.ticks > 0:           # the MJX env advances the phase after building each step's obs
            self.phase = np.fmod(self.phase + self.phase_dt + np.pi, 2 * np.pi) - np.pi
        self.ticks += 1
        return DEFAULT_Q + self.action * self.action_scale
