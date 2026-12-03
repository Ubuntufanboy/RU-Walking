#!/usr/bin/env python3
"""Exploration objectives as ``EIGEstimator``-protocol estimators.

All three implement ``estimate`` *and* ``estimate_batch`` (vectorized on GPU) so
the bawm ``CEMPlanner`` can score candidate action SEQUENCES in one pass.

Multi-step rollouts: each ensemble member rolls out its own imagined trajectory
for the candidate action sequence (Plan2Explore-style), and the score is the
cross-member disagreement / mixture entropy accumulated over the horizon.

- ``EntropySeekingEstimator``: predictive entropy of the ensemble mixture
  (between- + within-member variance), accumulated over the rollout.
- ``BatchedDisagreementEstimator``: variance of member means only (epistemic),
  accumulated over the rollout. Same per-step formula as bawm's
  ``EnsembleDisagreementEstimator`` with ``aggregate="mean"``.
- ``EIGPlusCounterfactualEstimator``: the EIG score plus an action-sensitivity
  bonus: how much the first-step predicted next state differs between the chosen
  torque and counterfactual torques drawn from the action box.
"""
from __future__ import annotations

import numpy as np
import torch

from worldmodel import ACT_DIM, STATE_DIM, MLPWorldModel


def _members(posterior):
    snap = posterior.snapshot()
    if snap.kind != "ensemble":
        raise TypeError(f"expected EnsemblePosterior, got kind '{snap.kind}'")
    return snap.payload["members"]


def _stack_seqs(action_seqs):
    """list of sequences (each a list/array of actions) -> (n, H, 12) np array."""
    seqs = [np.stack([np.asarray(a, dtype=np.float32) for a in seq]) for seq in action_seqs]
    return np.stack(seqs)


def _rollout(members, s0: np.ndarray, acts: np.ndarray):
    """Per-member imagined rollouts for n candidate sequences (n, H, 12).

    Returns (eig, entropy): per-candidate (n,) arrays.
    eig     = mean over steps of cross-member variance of predicted states
    entropy = mean over steps of mixture predictive entropy (Gaussian approx)
    """
    n, H, _ = acts.shape
    dev = members[0].device
    a_t = torch.tensor(acts, device=dev)
    s0 = np.asarray(s0, dtype=np.float32)
    ens = getattr(members[0], "ensemble", None)
    if ens is not None and all(getattr(m, "ensemble", None) is ens for m in members) \
            and [m.k for m in members] == list(range(ens.K)):
        return _rollout_stacked(ens, s0, a_t)
    states = [torch.tensor(np.broadcast_to(s0, (n, s0.shape[-1])), device=dev)
              for _ in members]
    eig_acc = torch.zeros(n, device=dev)
    ent_acc = torch.zeros(n, device=dev)
    for h in range(H):
        ah = a_t[:, h]
        means, vars_ = [], []
        for i, m in enumerate(members):
            mu, va = m.predict_torch(states[i], ah)
            states[i] = mu
            means.append(mu)
            vars_.append(va)
        stack_m = torch.stack(means)                       # (K, n, state_dim)
        eig_acc += stack_m.var(dim=0).mean(dim=1)
        between = stack_m.var(dim=0)
        within = torch.stack(vars_).mean(dim=0)
        ent_acc += 0.5 * torch.log(2 * np.pi * np.e * (between + within + 1e-12)).mean(dim=1)
    return (eig_acc / H).detach().cpu().numpy(), (ent_acc / H).detach().cpu().numpy()


@torch.no_grad()
def _rollout_stacked(ens, s0: np.ndarray, a_t: torch.Tensor):
    """``_rollout`` for members that are views of one stacked ensemble (same formulas)."""
    n, H, _ = a_t.shape
    states = torch.from_numpy(s0).to(a_t.device).expand(ens.K, n, -1)
    eig_acc = torch.zeros(n, device=a_t.device)
    ent_acc = torch.zeros(n, device=a_t.device)
    for h in range(H):
        states, vars_ = ens.predict(states, a_t[:, h])     # (K, n, state_dim)
        # unbiased variance over members; torch.var(dim=0) is ~18x slower on CPU here
        between = ((states - states.mean(dim=0)) ** 2).sum(dim=0) / (ens.K - 1)
        eig_acc += between.mean(dim=1)
        within = vars_.mean(dim=0)
        ent_acc += 0.5 * torch.log(2 * np.pi * np.e * (between + within + 1e-12)).mean(dim=1)
    return (eig_acc / H).cpu().numpy(), (ent_acc / H).cpu().numpy()


class EntropySeekingEstimator:
    """Maximize predictive entropy of the ensemble mixture over the rollout."""

    def estimate(self, posterior, world_model, action_seq, horizon):
        return self.estimate_batch(posterior, world_model, [list(action_seq)], horizon)[0]

    def estimate_batch(self, posterior, world_model, action_seqs, horizon):
        members = _members(posterior)
        acts = _stack_seqs(action_seqs)[:, :horizon]
        _, entropy = _rollout(members, world_model.ctx.state, acts)
        return entropy


class BatchedDisagreementEstimator:
    """Epistemic uncertainty only: cross-member variance over imagined rollouts."""

    def estimate(self, posterior, world_model, action_seq, horizon):
        return self.estimate_batch(posterior, world_model, [list(action_seq)], horizon)[0]

    def estimate_batch(self, posterior, world_model, action_seqs, horizon):
        members = _members(posterior)
        acts = _stack_seqs(action_seqs)[:, :horizon]
        eig, _ = _rollout(members, world_model.ctx.state, acts)
        return eig


class EIGPlusCounterfactualEstimator:
    """EIG over the rollout + beta * action-sensitivity of the first action.

    beta adapts as ema(EIG) / ema(counterfactual) so both terms stay comparable.
    """

    def __init__(self, n_counterfactuals: int = 8,
                 action_low: float = -100.0, action_high: float = 100.0,
                 seed: int = 0):
        self.n_cf = n_counterfactuals
        self.low, self.high = float(action_low), float(action_high)
        self.rng = np.random.default_rng(seed)
        self.ema_eig, self.ema_cf = 1.0, 1.0
        self.beta = 1.0
        self.updates = 0

    def estimate(self, posterior, world_model, action_seq, horizon):
        return self.estimate_batch(posterior, world_model, [list(action_seq)], horizon)[0]

    def estimate_batch(self, posterior, world_model, action_seqs, horizon):
        members = _members(posterior)
        s0 = world_model.ctx.state
        acts = _stack_seqs(action_seqs)[:, :horizon]
        eig, _ = _rollout(members, s0, acts)

        first = acts[:, 0]
        dev = members[0].device
        ref = members[0]
        a_t = torch.tensor(first, device=dev)
        s_t = torch.tensor(np.broadcast_to(np.asarray(s0, dtype=np.float32),
                                           (len(first), STATE_DIM)), device=dev)
        mean0, _ = ref.predict_torch(s_t, a_t)
        cf = torch.zeros(len(first), device=dev)
        for _ in range(self.n_cf):
            alt = self.rng.uniform(self.low, self.high, size=first.shape).astype(np.float32)
            alt_t = torch.tensor(alt, device=dev)
            alt_mean, _ = ref.predict_torch(s_t, alt_t)
            cf += ((mean0 - alt_mean) ** 2).mean(dim=1)
        cf /= self.n_cf

        with torch.no_grad():
            ema_eig = float(eig.mean())
            ema_cf = float(cf.mean())
        if self.updates > 30 and ema_cf > 1e-12:
            self.ema_eig = 0.95 * self.ema_eig + 0.05 * ema_eig
            self.ema_cf = 0.95 * self.ema_cf + 0.05 * ema_cf
            self.beta = float(np.clip(self.ema_eig / self.ema_cf, 0.05, 20.0))
        self.updates += 1

        return eig + self.beta * cf.detach().cpu().numpy()
