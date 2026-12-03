#!/usr/bin/env python3
"""Ensemble member world model: s' ~ N(mu(s, tau), sigma^2(s, tau)).

Implements the bawm ``WorldModel`` protocol (``log_likelihood`` +
``sample_observation``) so ensemble members can be wrapped in
``EnsemblePosterior`` and scored/rolled out by bawm estimators.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

STATE_DIM = 34   # base quat(4) + base lin vel(3) + base ang vel(3) + joints(12) + joint vel(12)
ACT_DIM = 12     # joint torques
INPUT_DIM = STATE_DIM + ACT_DIM


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Ctx:
    """Shared planning context: holds the current state for estimators."""

    def __init__(self) -> None:
        self.ctx = self
        self.state: np.ndarray | None = None


class MLPWorldModel:
    """One ensemble member: MLP predicting mean + logvar of the next state.

    Inputs/outputs are normalized with dataset statistics computed at fit time.
    """

    parameter_shape = (0,)

    def __init__(self, seed: int = 0, hidden: int = 256, ctx: Ctx | None = None,
                 device: str | None = None):
        self.seed = seed
        self.ctx = ctx if ctx is not None else Ctx()
        self.device = torch.device(device) if device else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.mlp = _MLP(INPUT_DIM, hidden, 2 * STATE_DIM).to(self.device)
        self.x_mean: torch.Tensor | None = None
        self.x_std: torch.Tensor | None = None
        self.y_mean: torch.Tensor | None = None
        self.y_std: torch.Tensor | None = None
        self.logvar_floor = -4.0

    # ------------------------------------------------------------------ fit
    def fit(self, s: np.ndarray, a: np.ndarray, s2: np.ndarray, *,
            epochs: int = 8, batch_size: int = 256, lr: float = 1e-3,
            weight_decay: float = 1e-5, bootstrap: bool = True,
            max_samples: int | None = None, rng: np.random.Generator | None = None):
        """Train on (s, a, s2) transitions. ``bootstrap`` resamples with replacement."""
        if rng is None:
            rng = np.random.default_rng(self.seed)
        n = len(s)
        if max_samples is not None and n > max_samples:
            keep = rng.choice(n, size=max_samples, replace=False)
            s, a, s2 = s[keep], a[keep], s2[keep]
            n = len(s)
        idx = rng.integers(0, n, size=n) if bootstrap else np.arange(n)

        xs = np.concatenate([s[idx], a[idx]], axis=1)
        ys = s2[idx]
        self.x_mean = torch.tensor(xs.mean(axis=0), dtype=torch.float32, device=self.device)
        self.x_std = torch.tensor(xs.std(axis=0) + 1e-6, dtype=torch.float32, device=self.device)
        self.y_mean = torch.tensor(ys.mean(axis=0), dtype=torch.float32, device=self.device)
        self.y_std = torch.tensor(ys.std(axis=0) + 1e-6, dtype=torch.float32, device=self.device)

        xs_t = torch.tensor(xs, dtype=torch.float32, device=self.device)
        ys_t = torch.tensor(ys, dtype=torch.float32, device=self.device)
        torch.manual_seed(self.seed)
        for p in self.mlp.parameters():
            if p.dim() >= 2:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)
        opt = torch.optim.AdamW(self.mlp.parameters(), lr=lr, weight_decay=weight_decay)
        final_loss = 0.0
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for b in range(0, n, batch_size):
                bi = perm[b:b + batch_size]
                opt.zero_grad()
                loss = self._nll(xs_t[bi], ys_t[bi]).mean()
                loss.backward()
                opt.step()
            final_loss = float(loss.detach())
        return final_loss

    def _nll(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        xn = (x - self.x_mean) / self.x_std
        yn = (y - self.y_mean) / self.y_std
        out = self.mlp(xn)
        mean_n, logvar_n = out[:, :STATE_DIM], out[:, STATE_DIM:]
        logvar_n = torch.clamp(logvar_n, min=self.logvar_floor)
        err = yn - mean_n
        return 0.5 * (logvar_n + err * err * torch.exp(-logvar_n)).sum(dim=1)

    # ------------------------------------------------------------ prediction
    @torch.no_grad()
    def predict_torch(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched (s, a) -> (mean, var) in raw output scale. Torch tensors."""
        assert self.x_mean is not None, "call fit() before predict()"
        x = torch.cat([s, a], dim=-1).to(self.device)
        out = self.mlp((x - self.x_mean) / self.x_std)
        mean = out[:, :STATE_DIM] * self.y_std + self.y_mean
        var = torch.exp(torch.clamp(out[:, STATE_DIM:], min=self.logvar_floor)) * (self.y_std ** 2)
        return mean, var

    def predict_mean(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        st = torch.tensor(np.asarray(s, dtype=np.float32).reshape(1, STATE_DIM), device=self.device)
        at = torch.tensor(np.asarray(a, dtype=np.float32).reshape(1, ACT_DIM), device=self.device)
        mean, _ = self.predict_torch(st, at)
        return mean[0].cpu().numpy()

    def predict_var(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        st = torch.tensor(np.asarray(s, dtype=np.float32).reshape(1, STATE_DIM), device=self.device)
        at = torch.tensor(np.asarray(a, dtype=np.float32).reshape(1, ACT_DIM), device=self.device)
        _, var = self.predict_torch(st, at)
        return var[0].cpu().numpy()

    # ----------------------------------------------- bawm WorldModel protocol
    def sample_observation(self, theta, state, action) -> np.ndarray:
        """Deterministic member prediction (mean); ``state`` defaults to ctx.state."""
        if state is None:
            state = self.ctx.state
        if state is None:
            raise RuntimeError("no current state in context")
        return self.predict_mean(state, action)

    def log_likelihood(self, theta, traj) -> float:
        """Gaussian log-likelihood of a trajectory under this member's params."""
        acts = getattr(traj, "actions", [])
        obs = getattr(traj, "observations", [])
        if not acts:
            return 0.0
        state = getattr(traj, "initial_observation", None)
        if state is None:
            state = np.zeros(STATE_DIM)
        total = 0.0
        for a, y in zip(acts, obs):
            mean = self.predict_mean(state, a)
            var = self.predict_var(state, a)
            err = np.asarray(y, dtype=float) - mean
            total += float(-0.5 * np.sum(np.log(2 * np.pi * var) + err ** 2 / var))
            state = y
        return total

    def get_theta(self) -> np.ndarray:
        return np.array([self.seed], dtype=float)
