#!/usr/bin/env python3
"""Ensemble dynamics model for the G1 walking ``wm_state`` (see ``walk_imagine_env``).

``wm_state`` is a 38-D "core" (pelvis height above terrain, gyro, projected gravity,
body-frame linvel, ``q - DEFAULT_Q``, ``qd``, per-foot load, per-foot swing clearance)
plus a pose (xy, yaw) that is integrated outside the network rather than predicted
directly. Members predict a normalized core delta and a normalized *heading-frame*
pose delta (dx_h, dy_h, dyaw) -- heading-frame because the leg dynamics are
translation/yaw invariant, so the network never has to regress a discontinuous
absolute yaw; ``walk_imagine_env`` rotates the delta into world frame and integrates.

K members are stacked JAX arrays evaluated with one batched matmul per layer (the
``imu_worldmodel.StackedIMUEnsemble`` structure, ported from torch to JAX/optax so it
stays inside brax's jit/vmap when ``walk_imagine_ppo.py`` trains a policy against it).
Two-stage fit, same shape as ``humanoid_train.py``: one-step Gaussian NLL (bootstrapped
per member), then a multi-step free-running fine-tune on short windows. Also fits the
piezo calibration table used to reconstruct per-taxel loads/voltages from the core's
scalar per-foot load (see ``taxel_profile_from_data`` / ``split_foot_load``).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import jax
import jax.numpy as jp
import numpy as np
import optax

import walk_mjx_env as we
import walk_model as wm
from walk_sensors import HMAP_NOMINAL, PIEZO_GAIN, PIEZO_TAU, PIEZO_VMAX

HERE = wm.HERE
NU = wm.NU

# ------------------------------------------------------------------ wm_state layout
CORE_LAYOUT = [("height", 1), ("gyro", 3), ("gravity", 3), ("linvel", 3),
               ("q", NU), ("qd", NU), ("foot_load", 2), ("clear", 2)]
CORE_DIM = sum(n for _, n in CORE_LAYOUT)                    # 38
_OFF = np.cumsum([0] + [n for _, n in CORE_LAYOUT])
CORE_SLICE = {name: slice(int(_OFF[i]), int(_OFF[i + 1])) for i, (name, _) in enumerate(CORE_LAYOUT)}

POSE_DELTA_DIM = 3                                           # (dx_heading, dy_heading, dyaw)
RAW_OUT_DIM = CORE_DIM + POSE_DELTA_DIM                       # 41

# Local terrain patch fed to the dynamics network only (never predicted): robot-frame
# grid covering the stance/stride area, same analytic machinery as the policy's height map.
PATCH_X = np.array([-0.15, 0.15, 0.45, 0.75])                 # forward (m)
PATCH_Y = np.array([-0.3, -0.1, 0.1, 0.3])                    # left (m)
N_PATCH = len(PATCH_X) * len(PATCH_Y)                          # 16

ACT_DIM = NU
IN_DIM = CORE_DIM + ACT_DIM + N_PATCH                          # 66
LOGVAR_LO, LOGVAR_HI = -6.0, 4.0


def pack_core(height, gyro, gravity, linvel, q, qd, foot_load, clear, xp):
    """height: (..., 1); everything else (..., n) -> core (..., CORE_DIM)."""
    return xp.concatenate([height, gyro, gravity, linvel, q, qd, foot_load, clear], axis=-1)


def unpack_core(core):
    """core (..., CORE_DIM) -> dict of named slices (numpy or jax, no xp needed)."""
    return {name: core[..., sl] for name, sl in CORE_SLICE.items()}


def patch_cells(base_xy, yaw, xp):
    """World xy of the terrain-patch cell centres (N_PATCH, 2)."""
    gx, gy = np.meshgrid(PATCH_X, PATCH_Y, indexing="ij")
    gx, gy = xp.asarray(gx.ravel()), xp.asarray(gy.ravel())
    c, s = xp.cos(yaw), xp.sin(yaw)
    return xp.stack([base_xy[0] + c * gx - s * gy, base_xy[1] + s * gx + c * gy], -1)


def patch_from_terrain(H, res, cx, cy, base_xy, yaw, base_z, xp):
    """Terrain-patch input feature, encoded like the policy's height-map slice."""
    cells = patch_cells(base_xy, yaw, xp)
    z = we.terrain_height(H, res, cx, cy, cells[:, 0], cells[:, 1], xp)
    return xp.clip(base_z - z - HMAP_NOMINAL, -1.0, 1.0)


# ------------------------------------------------------------------ ensemble
def init(key: jax.Array, K: int = 5, hidden: int = 256, depth: int = 2,
        in_dim: int = IN_DIM, out_dim: int = RAW_OUT_DIM):
    dims = [in_dim] + [hidden] * depth + [2 * out_dim]
    keys = jax.random.split(key, len(dims) - 1)
    W, b = [], []
    for i, k in enumerate(keys):
        bound = float(np.sqrt(6.0 / (dims[i] + dims[i + 1])))
        W.append(jax.random.uniform(k, (K, dims[i + 1], dims[i]), minval=-bound, maxval=bound))
        b.append(jp.zeros((K, 1, dims[i + 1])))
    params = {"W": W, "b": b}
    stats = {"x_mean": jp.zeros(in_dim), "x_std": jp.ones(in_dim),
             "d_mean": jp.zeros(out_dim), "d_std": jp.ones(out_dim)}
    meta = dict(K=K, hidden=hidden, depth=depth, in_dim=in_dim, out_dim=out_dim)
    return params, stats, meta


def _mlp(params, x):
    """x (K, B, in_dim), already normalized -> mean, logvar each (K, B, out_dim)."""
    h = x
    last = len(params["W"]) - 1
    for i, (W, b) in enumerate(zip(params["W"], params["b"])):
        h = jp.einsum("kbi,koi->kbo", h, W) + b
        if i < last:
            h = jax.nn.silu(h)
    out_dim = h.shape[-1] // 2
    mean, logvar = h[..., :out_dim], h[..., out_dim:]
    return mean, jp.clip(logvar, LOGVAR_LO, LOGVAR_HI)


def predict_batch(params, stats, x):
    """x (K, B, in_dim) raw -> normalized mean/logvar (K, B, out_dim). Training path (bootstrap)."""
    xn = (x - stats["x_mean"]) / stats["x_std"]
    return _mlp(params, xn)


def forward_step(params, stats, x):
    """x (in_dim,) raw, shared across members -> mean, logvar each (K, out_dim). Rollout path."""
    K = params["W"][0].shape[0]
    xn = (x - stats["x_mean"]) / stats["x_std"]
    mean, logvar = _mlp(params, jp.broadcast_to(xn, (K, 1, xn.shape[-1])))
    return mean[:, 0], logvar[:, 0]


def step_members(params, stats, core, action, patch):
    """One imagined step for all K members, single env (vmapped externally by brax).

    Returns core_delta (K, CORE_DIM), pose_delta (K, POSE_DELTA_DIM), both denormalized.
    """
    x = jp.concatenate([core, action, patch], axis=-1)
    mean_n, _ = forward_step(params, stats, x)
    raw = mean_n * stats["d_std"] + stats["d_mean"]
    return raw[:, :CORE_DIM], raw[:, CORE_DIM:]


# ------------------------------------------------------------------ fit
def set_stats(x: np.ndarray, d: np.ndarray) -> dict:
    return {"x_mean": jp.asarray(x.mean(0)), "x_std": jp.asarray(x.std(0) + 1e-3),
            "d_mean": jp.asarray(d.mean(0)), "d_std": jp.asarray(d.std(0) + 1e-4)}


def fit(params, stats, x: np.ndarray, d: np.ndarray, *, epochs: int = 20, batch_size: int = 1024,
       lr: float = 2e-3, weight_decay: float = 1e-5, rng: np.random.Generator | None = None,
       verbose: bool = False):
    """One-step Gaussian NLL on normalized deltas; each member sees its own bootstrap.

    x: (n, IN_DIM) raw inputs. d: (n, RAW_OUT_DIM) raw targets (true core/pose delta).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    K = params["W"][0].shape[0]
    n = len(x)
    D_norm = jp.asarray((d - np.asarray(stats["d_mean"])) / np.asarray(stats["d_std"]))
    X = jp.asarray(x)
    # cosine_decay_schedule is evaluated at the optimizer UPDATE count, not the epoch count -- with
    # decay_steps=epochs (e.g. 20) but many minibatch updates per epoch, LR would hit ~0 within the
    # first epoch and the rest of training would be a no-op. decay_steps must be the total update count.
    n_updates = epochs * -(-n // batch_size)
    opt = optax.adamw(optax.cosine_decay_schedule(lr, max(1, n_updates)), weight_decay=weight_decay)
    opt_state = opt.init(params)

    def loss_fn(p, xb, db):
        mean_n, logvar_n = predict_batch(p, stats, xb)
        err = db - mean_n
        nll = 0.5 * (logvar_n + err * err * jp.exp(-logvar_n))
        return nll.sum(-1).mean(-1).sum()

    @jax.jit
    def update(p, opt_state, xb, db):
        loss, grads = jax.value_and_grad(loss_fn)(p, xb, db)
        updates, opt_state = opt.update(grads, opt_state, p)
        return optax.apply_updates(p, updates), opt_state, loss

    loss_ep = float("nan")
    for ep in range(epochs):
        idx = rng.integers(0, n, size=(K, n))
        perm = np.take_along_axis(idx, rng.permuted(np.tile(np.arange(n), (K, 1)), axis=1), axis=1)
        tot = 0.0
        for b0 in range(0, n, batch_size):
            bi = perm[:, b0:b0 + batch_size]
            xb, db = X[jp.asarray(bi)], D_norm[jp.asarray(bi)]
            params, opt_state, loss = update(params, opt_state, xb, db)
            tot += float(loss) / K * bi.shape[1]
        loss_ep = tot / n
        if verbose:
            print(f"    epoch {ep + 1}/{epochs} nll={loss_ep:.3f}", flush=True)
    return params, loss_ep


def fit_multistep(params, stats, terrain, core_seq: np.ndarray, action_seq: np.ndarray,
                  patch_seq: np.ndarray, xy_seq: np.ndarray, yaw_seq: np.ndarray, *, horizon: int = 8,
                  epochs: int = 4, batch_size: int = 256, lr: float = 5e-4, weight_decay: float = 1e-5,
                  rng: np.random.Generator | None = None, verbose: bool = False):
    """Fine-tune on windows: teacher-forced one-step NLL + free-running rollout error.

    core_seq (n, H+1, CORE_DIM), action_seq (n, H, ACT_DIM), patch_seq (n, H, N_PATCH)
    (patch is exogenous -- recomputed from the true xy/yaw trace, not predicted),
    xy_seq (n, H+1, 2), yaw_seq (n, H+1).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    K = params["W"][0].shape[0]
    n = len(core_seq)
    C = jp.asarray(core_seq[:, :horizon + 1])
    A = jp.asarray(action_seq[:, :horizon])
    P = jp.asarray(patch_seq[:, :horizon])
    XY = jp.asarray(xy_seq[:, :horizon + 1])
    YAW = jp.asarray(yaw_seq[:, :horizon + 1])
    d_mean, d_std = stats["d_mean"], stats["d_std"]
    scale = 3.0 * jp.concatenate([d_std[:CORE_DIM]])
    n_updates = epochs * -(-n // batch_size)      # see the matching comment in fit()
    opt = optax.chain(optax.clip_by_global_norm(10.0 * K),
                      optax.adamw(optax.cosine_decay_schedule(lr, max(1, n_updates)), weight_decay=weight_decay))
    opt_state = opt.init(params)

    def step_core(p, core, xy, yaw, act, patch):
        x = jp.concatenate([core, act, patch], axis=-1)                     # (K, B, in_dim)
        mean_n, logvar_n = predict_batch(p, stats, x)
        raw = mean_n * d_std + d_mean
        core_next = core + raw[..., :CORE_DIM]
        dxh, dyh, dyaw = raw[..., CORE_DIM], raw[..., CORE_DIM + 1], raw[..., CORE_DIM + 2]
        c, s = jp.cos(yaw), jp.sin(yaw)
        xy_next = xy + jp.stack([c * dxh - s * dyh, s * dxh + c * dyh], -1)
        yaw_next = yaw + dyaw
        return core_next, xy_next, yaw_next, mean_n, logvar_n

    def loss_fn(p, cb, ab, pb, xyb, yawb):
        cur, xy, yaw = cb[:, :, 0], xyb[:, :, 0], yawb[:, :, 0]
        loss = 0.0
        for h in range(horizon):
            x = jp.concatenate([cb[:, :, h], ab[:, :, h], pb[:, :, h]], axis=-1)
            mean_n, logvar_n = predict_batch(p, stats, x)
            true_core_d = cb[:, :, h + 1] - cb[:, :, h]
            dxy = xyb[:, :, h + 1] - xyb[:, :, h]
            c, s = jp.cos(yawb[:, :, h]), jp.sin(yawb[:, :, h])
            dxh_t = c * dxy[..., 0] + s * dxy[..., 1]
            dyh_t = -s * dxy[..., 0] + c * dxy[..., 1]
            dyaw_t = jp.mod(yawb[:, :, h + 1] - yawb[:, :, h] + jp.pi, 2 * jp.pi) - jp.pi
            d_true = (jp.concatenate([true_core_d, dxh_t[..., None], dyh_t[..., None],
                                      dyaw_t[..., None]], -1) - d_mean) / d_std
            err = d_true - mean_n
            nll = 0.5 * (logvar_n + err * err * jp.exp(-logvar_n)).sum(-1)
            cur, xy, yaw, _, _ = step_core(p, cur, xy, yaw, ab[:, :, h], pb[:, :, h])
            roll = (((cur - cb[:, :, h + 1]) / scale) ** 2).sum(-1)
            loss = loss + (nll + roll).mean(-1).sum()
        return loss / horizon

    @jax.jit
    def update(p, opt_state, cb, ab, pb, xyb, yawb):
        loss, grads = jax.value_and_grad(loss_fn)(p, cb, ab, pb, xyb, yawb)
        updates, opt_state = opt.update(grads, opt_state, p)
        return optax.apply_updates(p, updates), opt_state, loss

    loss_ep = float("nan")
    for ep in range(epochs):
        perm = rng.permuted(np.tile(np.arange(n), (K, 1)), axis=1)
        tot = 0.0
        for b0 in range(0, n, batch_size):
            bi = jp.asarray(perm[:, b0:b0 + batch_size])
            cb, ab, pb = C[bi], A[bi], P[bi]
            xyb, yawb = XY[bi], YAW[bi]
            params, opt_state, loss = update(params, opt_state, cb, ab, pb, xyb, yawb)
            tot += float(loss) / K * bi.shape[1]
        loss_ep = tot / n
        if verbose:
            print(f"    multistep epoch {ep + 1}/{epochs} loss={loss_ep:.3f}", flush=True)
    return params, loss_ep


# ------------------------------------------------------------------ piezo calibration
def taxel_profile_from_data(F_taxel: np.ndarray, foot_load: np.ndarray) -> np.ndarray:
    """Mean fraction of a foot's total load each taxel bears (n_taxel,), from stance samples.

    F_taxel: (n, 2 * n_taxel) real per-taxel loads. foot_load: (n, 2) real per-foot totals.
    Both feet share one profile (symmetric sole layout).
    """
    n_taxel = F_taxel.shape[1] // 2
    stance = foot_load > 20.0
    profs = []
    for foot in range(2):
        Ff = F_taxel[:, foot * n_taxel:(foot + 1) * n_taxel]
        tot = foot_load[:, foot]
        m = stance[:, foot]
        if m.sum() == 0:
            profs.append(np.full(n_taxel, 1.0 / n_taxel))
            continue
        frac = Ff[m] / np.maximum(tot[m], 1e-6)[:, None]
        profs.append(frac.mean(0))
    prof = 0.5 * (profs[0] + profs[1])
    return prof / prof.sum()


def split_foot_load(foot_load, profile, xp):
    """foot_load (..., 2), profile (n_taxel,) -> per-taxel load (..., 2 * n_taxel)."""
    left = foot_load[..., 0:1] * profile
    right = foot_load[..., 1:2] * profile
    return xp.concatenate([left, right], axis=-1)


def piezo_reconstruction_error(z: dict, profile: np.ndarray, alpha: float) -> dict:
    """Compare the calibrated-broadcast + control-rate-filter piezo reconstruction (what
    ``walk_imagine_env`` gives the policy) against the real, 500 Hz-filtered ``piezo_v_next``
    logged by ``walk_babble.py``, replayed per contiguous segment (``seg_id``).

    A smooth, fully-correlated broadcast of foot load is a known approximation of the real,
    sparse (heel-to-toe), fast-filtered per-taxel signal (see the plan's "known limitations");
    this just quantifies the gap so a bad ratio can be caught before PPO, not after.
    """
    foot_load = z["core_next"][:, CORE_SLICE["foot_load"]]
    real = z["piezo_v_next"]
    seg = z["seg_id"]
    n_taxel = len(profile)
    recon = np.zeros_like(real)
    v, Fp, prev_seg = np.zeros(2 * n_taxel), np.zeros(2 * n_taxel), None
    for i in range(len(seg)):
        if seg[i] != prev_seg:
            v[:], Fp[:] = 0.0, 0.0
        F = np.concatenate([foot_load[i, 0] * profile, foot_load[i, 1] * profile])
        v = np.clip(alpha * v + PIEZO_GAIN * (F - Fp), -PIEZO_VMAX, PIEZO_VMAX)
        Fp = F
        recon[i] = v
        prev_seg = seg[i]
    real_std, recon_std = real.std(0), recon.std(0)
    ratio = recon_std / np.maximum(real_std, 1e-6)
    return {"real_std_mean": float(real_std.mean()), "recon_std_mean": float(recon_std.mean()),
           "ratio_median": float(np.median(ratio)), "ratio_p10": float(np.percentile(ratio, 10)),
           "ratio_p90": float(np.percentile(ratio, 90)), "real_std": real_std, "recon_std": recon_std}


def piezo_gain_from_error(pc: dict) -> np.ndarray:
    """Per-taxel gain (64,) fixing the reconstruction's std to match real piezo std. The broadcast
    is still a smooth, fully-correlated copy of foot load (sparse heel-to-toe timing and the
    500 Hz vs. 50 Hz filter rate are unfixed, documented limitations) -- this only corrects scale,
    so the policy's observation normalizer doesn't see systematically out-of-range piezo inputs."""
    return np.clip(pc["real_std"] / np.maximum(pc["recon_std"], 1e-3), 0.2, 5.0)


# ------------------------------------------------------------------ save / load
def save(path: str, params, stats, meta, profile: np.ndarray, piezo_gain: np.ndarray | None = None) -> None:
    flat = {"K": meta["K"], "hidden": meta["hidden"], "depth": meta["depth"],
            "in_dim": meta["in_dim"], "out_dim": meta["out_dim"], "profile": profile,
            "piezo_gain": piezo_gain if piezo_gain is not None else np.ones(2 * len(profile))}
    for k, v in stats.items():
        flat[f"stats_{k}"] = np.asarray(v)
    for i, (W, b) in enumerate(zip(params["W"], params["b"])):
        flat[f"W{i}"] = np.asarray(W)
        flat[f"b{i}"] = np.asarray(b)
    flat["n_layers"] = len(params["W"])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **flat)


def load(path: str):
    z = np.load(path)
    n_layers = int(z["n_layers"])
    params = {"W": [jp.asarray(z[f"W{i}"]) for i in range(n_layers)],
              "b": [jp.asarray(z[f"b{i}"]) for i in range(n_layers)]}
    stats = {k[len("stats_"):]: jp.asarray(v) for k, v in z.items() if k.startswith("stats_")}
    meta = dict(K=int(z["K"]), hidden=int(z["hidden"]), depth=int(z["depth"]),
               in_dim=int(z["in_dim"]), out_dim=int(z["out_dim"]))
    piezo_gain = z["piezo_gain"] if "piezo_gain" in z else np.ones(2 * len(z["profile"]))
    return params, stats, meta, z["profile"], piezo_gain


# ------------------------------------------------------------------ CLI
def windows(z: dict, H: int, max_windows: int | None = 20000, rng: np.random.Generator | None = None):
    """Contiguous (core, action, patch, xy, yaw) windows of length H (+1 for core/xy/yaw).

    Requires ``z["seg_id"]``: a per-row id that is constant along one uninterrupted real-physics
    trajectory and changes at every env boundary or reset (see ``walk_babble.py``), so a window
    starting at row s is a valid contiguous trajectory iff ``seg_id[s] == seg_id[s + H]``.
    """
    seg = z["seg_id"]
    n = len(seg) - H
    if n <= 0:
        return None
    starts = np.flatnonzero(seg[:n] == seg[H:H + n])
    if len(starts) == 0:
        return None
    if max_windows is not None and len(starts) > max_windows:
        rng = rng if rng is not None else np.random.default_rng(0)
        starts = rng.choice(starts, size=max_windows, replace=False)
    core_seq = np.stack([np.concatenate([z["core_prev"][s:s + H], z["core_next"][s + H - 1:s + H]])
                         for s in starts])
    xy_seq = np.stack([np.concatenate([z["xy_prev"][s:s + H], z["xy_next"][s + H - 1:s + H]])
                       for s in starts])
    yaw_seq = np.stack([np.concatenate([z["yaw_prev"][s:s + H], z["yaw_next"][s + H - 1:s + H]])
                        for s in starts])
    action_seq = np.stack([z["action"][s:s + H] for s in starts])
    patch_seq = np.stack([z["patch_prev"][s:s + H] for s in starts])
    return core_seq.astype(np.float32), action_seq.astype(np.float32), patch_seq.astype(np.float32), \
        xy_seq.astype(np.float32), yaw_seq.astype(np.float32)


def open_loop_errors(params, stats, terrain, core: np.ndarray, action: np.ndarray, xy: np.ndarray,
                     yaw: np.ndarray, member: int, horizon: int, n_starts: int = 200, seed: int = 0):
    """Ensemble-member open-loop core error (per-dim abs error) vs ground truth, as a function of horizon."""
    rng = np.random.default_rng(seed)
    n = len(action) - horizon
    starts = rng.choice(n, size=min(n_starts, n), replace=False)
    H, res, cx, cy = terrain.H, terrain.res, terrain.cx, terrain.cy

    def one_step(c, xyc, yc, a):
        base_z = c[0] + we.terrain_height(jp.asarray(H), res, cx, cy, xyc[0], xyc[1], jp)
        patch = patch_from_terrain(jp.asarray(H), res, cx, cy, xyc, yc, base_z, jp)
        cd, pd = step_members(params, stats, c, a, patch)
        c2 = c + cd[member]
        dxh, dyh, dyaw = pd[member]
        cw, sw = jp.cos(yc), jp.sin(yc)
        xy2 = xyc + jp.array([cw * dxh - sw * dyh, sw * dxh + cw * dyh])
        return c2, xy2, yc + dyaw

    one_step_j = jax.jit(one_step)
    errs = np.zeros((len(starts), horizon, CORE_DIM))
    for si, s0 in enumerate(starts):
        c, xyc, yc = jp.asarray(core[s0]), jp.asarray(xy[s0]), float(yaw[s0])
        for h in range(horizon):
            c, xyc, yc = one_step_j(c, xyc, jp.asarray(yc), jp.asarray(action[s0 + h]))
            errs[si, h] = np.abs(np.asarray(c) - core[s0 + h + 1])
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "results_walk", "babble", "run0", "data.npz"))
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ms-epochs", type=int, default=4)
    ap.add_argument("--ms-horizon", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # dict(...), not the lazy NpzFile np.load returns directly: NpzFile doesn't cache decompressed
    # arrays, so every z["core_prev"] on a *_compressed file re-inflates it from scratch -- windows()
    # below does several such lookups per window, for up to 20k windows, which would silently turn
    # an O(minutes) step into O(hours) at full (4096x500) scale with no error, just a stuck job.
    z = dict(np.load(args.data))
    x = np.concatenate([z["core_prev"], z["action"], z["patch_prev"]], axis=1).astype(np.float32)
    d = np.concatenate([z["core_next"] - z["core_prev"], z["pose_delta"]], axis=1).astype(np.float32)
    print(f"train transitions={len(x)}", flush=True)

    rng = np.random.default_rng(args.seed)
    key = jax.random.PRNGKey(args.seed)
    params, stats, meta = init(key, K=args.K, hidden=args.hidden, depth=args.depth)
    stats = set_stats(x, d)

    t0 = time.time()
    params, nll = fit(params, stats, x, d, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                      rng=rng, verbose=True)
    print(f"stage 1 done nll={nll:.3f} in {time.time() - t0:.0f}s", flush=True)

    if args.ms_epochs > 0 and "seg_id" in z:
        t0 = time.time()
        w = windows(z, args.ms_horizon, rng=rng)
        if w is not None:
            core_seq, action_seq, patch_seq, xy_seq, yaw_seq = w
            params, loss = fit_multistep(params, stats, None, core_seq, action_seq, patch_seq, xy_seq, yaw_seq,
                                         horizon=args.ms_horizon, epochs=args.ms_epochs, rng=rng, verbose=True)
            print(f"stage 2 done loss={loss:.3f} in {time.time() - t0:.0f}s", flush=True)
        else:
            print("stage 2 skipped: no contiguous windows found", flush=True)

    profile = taxel_profile_from_data(z["taxel_F"], z["core_next"][:, CORE_SLICE["foot_load"]]) \
        if "taxel_F" in z else np.full(wm.N_TAXEL, 1.0 / wm.N_TAXEL)

    piezo_gain = None
    if "piezo_v_next" in z:
        alpha = float(np.exp(-we.default_config().ctrl_dt / PIEZO_TAU))
        pc = piezo_reconstruction_error(z, profile, alpha)
        print(f"piezo reconstruction (pre-gain): real std {pc['real_std_mean']:.3f} V, recon std "
              f"{pc['recon_std_mean']:.3f} V, ratio median {pc['ratio_median']:.2f} "
              f"(p10 {pc['ratio_p10']:.2f}, p90 {pc['ratio_p90']:.2f})", flush=True)
        piezo_gain = piezo_gain_from_error(pc)
        corrected_ratio = (pc["recon_std"] * piezo_gain) / np.maximum(pc["real_std"], 1e-6)
        print(f"piezo gain applied: median {np.median(piezo_gain):.2f} "
              f"(p10 {np.percentile(piezo_gain, 10):.2f}, p90 {np.percentile(piezo_gain, 90):.2f}) "
              f"-> corrected ratio median {np.median(corrected_ratio):.2f}", flush=True)

    out = args.out or os.path.join(os.path.dirname(args.data), "..", "..", "worldmodel", "run0", "model.npz")
    out = os.path.abspath(out)
    save(out, params, stats, meta, profile, piezo_gain)
    print(f"saved model -> {out}", flush=True)


if __name__ == "__main__":
    main()
