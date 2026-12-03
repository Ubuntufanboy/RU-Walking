#!/usr/bin/env python3
"""IMU-space world model: imu' ~ N(imu + mu_k(imu, a), sigma_k^2(imu, a)), k = 1..K.

The state is the 90-D limb IMU vector from ``humanoid_env`` (10 IMUs x
[6D orientation, 3D gyro]); the action is the 20-D normalized joint-target
command. Members predict normalized deltas, and predicted orientations are
projected back onto SO(3) (Gram-Schmidt) so long imagined rollouts stay valid.

The K members are stored as stacked weight tensors and evaluated with one
batched matmul per layer: on CPU this is ~10x faster than looping over
separate MLPs. ``members()`` returns per-member views implementing the bawm
``WorldModel`` protocol (and ``predict_torch`` like ``worldmodel.MLPWorldModel``),
so they plug into ``EnsemblePosterior`` and ``estimators.EntropySeekingEstimator``.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from humanoid_env import ACT_DIM, IMU_DIM, N_IMU, STATE_DIM
from worldmodel import Ctx

IN_DIM = STATE_DIM + ACT_DIM


def project_r6(s: torch.Tensor) -> torch.Tensor:
    """Re-orthonormalize the 6D orientation blocks of a (..., 90) IMU state."""
    shp = s.shape
    x = s.reshape(*shp[:-1], N_IMU, IMU_DIM)
    c0 = F.normalize(x[..., 0:3], dim=-1, eps=1e-8)
    c1 = x[..., 3:6]
    c1 = F.normalize(c1 - (c0 * c1).sum(-1, keepdim=True) * c0, dim=-1, eps=1e-8)
    return torch.cat([c0, c1, x[..., 6:9]], dim=-1).reshape(shp)


class StackedIMUEnsemble(nn.Module):
    def __init__(self, K: int = 5, hidden: int = 256, depth: int = 2, seed: int = 0):
        super().__init__()
        self.K, self.hidden, self.depth, self.seed = K, hidden, depth, seed
        dims = [IN_DIM] + [hidden] * depth + [2 * STATE_DIM]
        self.W = nn.ParameterList([nn.Parameter(torch.empty(K, dims[i + 1], dims[i]))
                                   for i in range(len(dims) - 1)])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(K, 1, dims[i + 1]))
                                   for i in range(len(dims) - 1)])
        for name in ("x_mean", "x_std", "d_mean", "d_std"):
            self.register_buffer(name, torch.zeros(IN_DIM if name[0] == "x" else STATE_DIM))
        self.logvar_floor = -6.0
        self.reinit()

    @property
    def device(self) -> torch.device:
        return self.W[0].device

    def reinit(self) -> None:
        g = torch.Generator().manual_seed(self.seed)
        with torch.no_grad():
            for W, b in zip(self.W, self.b):
                bound = math.sqrt(6.0 / (W.shape[1] + W.shape[2]))
                W.copy_(torch.rand(W.shape, generator=g) * 2 * bound - bound)
                b.zero_()

    def set_stats(self, s: np.ndarray, a: np.ndarray, s2: np.ndarray) -> None:
        xs = np.concatenate([s, a], axis=1)
        ds = s2 - s
        with torch.no_grad():
            self.x_mean.copy_(torch.from_numpy(xs.mean(0)))
            self.x_std.copy_(torch.from_numpy(xs.std(0) + 1e-3))
            self.d_mean.copy_(torch.from_numpy(ds.mean(0)))
            self.d_std.copy_(torch.from_numpy(ds.std(0) + 1e-4))

    # ------------------------------------------------------------- forward
    def forward_n(self, s: torch.Tensor, a: torch.Tensor):
        """s (K, n, 90), a (K, n, 20) -> normalized delta mean, clamped logvar."""
        x = (torch.cat([s, a], dim=-1) - self.x_mean) / self.x_std
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = torch.baddbmm(b, x, W.transpose(1, 2))
            if i < last:
                x = F.silu(x)
        return x[..., :STATE_DIM], torch.clamp(x[..., STATE_DIM:], min=self.logvar_floor)

    def step(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Differentiable mean next state. s (K, n, 90); a (n, 20) or (K, n, 20)."""
        if a.dim() == 2:
            a = a.unsqueeze(0).expand(self.K, -1, -1)
        mean_n, _ = self.forward_n(s, a)
        return project_r6(s + mean_n * self.d_std + self.d_mean)

    @torch.no_grad()
    def predict(self, s: torch.Tensor, a: torch.Tensor):
        """Mean and variance of next state per member. s (K|1, n, 90), a (n|K, n, 20)."""
        if s.dim() == 2:
            s = s.unsqueeze(0)
        if s.shape[0] == 1:
            s = s.expand(self.K, -1, -1)
        if a.dim() == 2:
            a = a.unsqueeze(0).expand(self.K, -1, -1)
        mean_n, logvar_n = self.forward_n(s, a)
        return project_r6(s + mean_n * self.d_std + self.d_mean), torch.exp(logvar_n) * self.d_std ** 2

    # ----------------------------------------------------------------- fit
    def fit(self, s: np.ndarray, a: np.ndarray, s2: np.ndarray, *, epochs: int = 8,
            batch_size: int = 256, lr: float = 1e-3, weight_decay: float = 1e-5,
            bootstrap: bool = True, max_samples: int | None = None,
            rng: np.random.Generator | None = None, reinit: bool = True,
            verbose: bool = False) -> float:
        """One-step Gaussian NLL on normalized deltas; each member sees its own bootstrap."""
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        n = len(s)
        if max_samples is not None and n > max_samples:
            keep = rng.choice(n, size=max_samples, replace=False)
            s, a, s2 = s[keep], a[keep], s2[keep]
            n = max_samples
        if reinit:
            self.set_stats(s, a, s2)
            self.reinit()
        S = torch.from_numpy(np.ascontiguousarray(s))
        A = torch.from_numpy(np.ascontiguousarray(a))
        D = (torch.from_numpy(np.ascontiguousarray(s2 - s)) - self.d_mean) / self.d_std
        idx = (rng.integers(0, n, size=(self.K, n)) if bootstrap
               else np.tile(np.arange(n), (self.K, 1)))
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        loss_ep = 0.0
        for ep in range(epochs):
            perm = torch.from_numpy(np.take_along_axis(idx, rng.permuted(np.tile(
                np.arange(n), (self.K, 1)), axis=1), axis=1))
            tot = 0.0
            for b0 in range(0, n, batch_size):
                bi = perm[:, b0:b0 + batch_size]                   # (K, B)
                mean_n, logvar_n = self.forward_n(S[bi], A[bi])
                err = D[bi] - mean_n
                loss = 0.5 * (logvar_n + err * err * torch.exp(-logvar_n)).sum(-1).mean(-1).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.detach()) / self.K * bi.shape[1]
            sched.step()
            loss_ep = tot / n
            if verbose:
                print(f"    epoch {ep + 1}/{epochs} nll={loss_ep:.3f}", flush=True)
        return loss_ep

    def fit_multistep(self, S_seq: np.ndarray, A_seq: np.ndarray, *, horizon: int = 10,
                      epochs: int = 10, batch_size: int = 128, lr: float = 3e-4,
                      weight_decay: float = 1e-5, rng: np.random.Generator | None = None,
                      verbose: bool = False) -> float:
        """Fine-tune on windows S_seq (n, H+1, 90), A_seq (n, H, 20).

        Loss per step: teacher-forced one-step NLL + squared error of the free-running
        open-loop rollout (in units of the delta std), averaged over the horizon.
        """
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        n = len(S_seq)
        S = torch.from_numpy(np.ascontiguousarray(S_seq[:, :horizon + 1]))
        A = torch.from_numpy(np.ascontiguousarray(A_seq[:, :horizon]))
        scale = 3.0 * self.d_std
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        loss_ep = 0.0
        for ep in range(epochs):
            perm = torch.from_numpy(rng.permuted(np.tile(np.arange(n), (self.K, 1)), axis=1))
            tot = 0.0
            for b0 in range(0, n, batch_size):
                bi = perm[:, b0:b0 + batch_size]
                s_true, a_b = S[bi], A[bi]                        # (K, B, H+1, 90)
                cur = s_true[:, :, 0]
                loss = 0.0
                for h in range(horizon):
                    mean_n, logvar_n = self.forward_n(s_true[:, :, h], a_b[:, :, h])
                    d_true = (s_true[:, :, h + 1] - s_true[:, :, h] - self.d_mean) / self.d_std
                    e = d_true - mean_n
                    nll = 0.5 * (logvar_n + e * e * torch.exp(-logvar_n)).sum(-1)
                    cur = self.step(cur, a_b[:, :, h])
                    roll = (((cur - s_true[:, :, h + 1]) / scale) ** 2).sum(-1)
                    loss = loss + (nll + roll).mean(-1).sum()
                loss = loss / horizon
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 10.0 * self.K)
                opt.step()
                tot += float(loss.detach()) / self.K * bi.shape[1]
            sched.step()
            loss_ep = tot / n
            if verbose:
                print(f"    multistep epoch {ep + 1}/{epochs} loss={loss_ep:.3f}", flush=True)
        return loss_ep

    # --------------------------------------------------------------- views
    def members(self, ctx: Ctx | None = None) -> list["IMUMemberView"]:
        ctx = ctx if ctx is not None else Ctx()
        return [IMUMemberView(self, k, ctx) for k in range(self.K)]

    def save(self, path: str) -> None:
        torch.save({"K": self.K, "hidden": self.hidden, "depth": self.depth, "seed": self.seed,
                    "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str) -> "StackedIMUEnsemble":
        ck = torch.load(path, map_location="cpu")
        ens = cls(K=ck["K"], hidden=ck["hidden"], depth=ck["depth"], seed=ck["seed"])
        ens.load_state_dict(ck["state"])
        return ens


class IMUMemberView:
    """Member k of a ``StackedIMUEnsemble`` exposed as a bawm ``WorldModel``."""

    parameter_shape = (0,)

    def __init__(self, ensemble: StackedIMUEnsemble, k: int, ctx: Ctx):
        self.ensemble = ensemble
        self.k = k
        self.ctx = ctx

    @property
    def device(self) -> torch.device:
        return self.ensemble.device

    @torch.no_grad()
    def predict_torch(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ens, k = self.ensemble, self.k
        x = (torch.cat([s, a], dim=-1) - ens.x_mean) / ens.x_std
        last = len(ens.W) - 1
        for i, (W, b) in enumerate(zip(ens.W, ens.b)):
            x = torch.addmm(b[k, 0], x, W[k].T)
            if i < last:
                x = F.silu(x)
        mean_n, logvar_n = x[:, :STATE_DIM], torch.clamp(x[:, STATE_DIM:], min=ens.logvar_floor)
        return (project_r6(s + mean_n * ens.d_std + ens.d_mean),
                torch.exp(logvar_n) * ens.d_std ** 2)

    def predict_mean(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        st = torch.tensor(np.asarray(s, dtype=np.float32).reshape(1, STATE_DIM))
        at = torch.tensor(np.asarray(a, dtype=np.float32).reshape(1, ACT_DIM))
        return self.predict_torch(st, at)[0][0].numpy()

    def predict_var(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        st = torch.tensor(np.asarray(s, dtype=np.float32).reshape(1, STATE_DIM))
        at = torch.tensor(np.asarray(a, dtype=np.float32).reshape(1, ACT_DIM))
        return self.predict_torch(st, at)[1][0].numpy()

    def sample_observation(self, theta, state, action) -> np.ndarray:
        if state is None:
            state = self.ctx.state
        if state is None:
            raise RuntimeError("no current state in context")
        return self.predict_mean(state, action)

    def log_likelihood(self, theta, traj) -> float:
        acts = getattr(traj, "actions", [])
        obs = getattr(traj, "observations", [])
        state = getattr(traj, "initial_observation", None)
        if not acts or state is None:
            return 0.0
        total = 0.0
        for a, y in zip(acts, obs):
            mean, var = self.predict_mean(state, a), self.predict_var(state, a)
            err = np.asarray(y, dtype=float) - mean
            total += float(-0.5 * np.sum(np.log(2 * np.pi * var) + err ** 2 / var))
            state = y
        return total

    def get_theta(self) -> np.ndarray:
        return np.array([self.k], dtype=float)
