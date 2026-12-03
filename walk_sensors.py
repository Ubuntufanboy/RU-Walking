#!/usr/bin/env python3
"""Piezo taxel soles, a MID-360-style 3D LiDAR and a LiDAR elevation map.

Piezo model. Each taxel is a PVDF film element read by a charge amplifier.
The film produces charge q = d33 * F, and the amplifier's feedback RC leaks it
with time constant tau, so the output voltage is a first-order high-pass of the
normal force:

    v[k] = clip(alpha * v[k-1] + gain * (F[k] - F[k-1]), -VMAX, VMAX),  alpha = exp(-dt / tau)

It responds to force *changes* -- a heel strike gives a positive spike that
decays during stance, lift-off a negative one -- not to static load. The
reading adds ADC noise and 12-bit quantization. Taxel loads come from the
constraint solver: each contact's force is decoded from its pyramidal-cone
facet forces (as ``mj_contactForce`` does) and projected onto the sole normal.

LiDAR. Livox MID-360 geometry: 360 deg azimuth x [-7, 52] deg elevation in the
sensor frame, 10 Hz frames, 200k points/s. The pattern is non-repetitive: ray
directions follow a 2-D low-discrepancy (R2) sequence that simply continues
from frame to frame, so coverage keeps filling in like the real rosette
scanner. Rays hit world geoms only (group 0: terrain and obstacles).
"""
from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

from walk_model import SIM_DT, Terrain, WalkIndex

# ------------------------------------------------------------------ piezo
PIEZO_TAU = 0.1         # s, charge-amp leak
PIEZO_GAIN = 0.025      # V per N of force change (big impacts clip at the rails)
PIEZO_VMAX = 5.0        # amplifier rails
PIEZO_NOISE = 0.005     # V rms ADC noise
PIEZO_LSB = 2 * PIEZO_VMAX / 4096


def contact_force_world(model: mujoco.MjModel, data: mujoco.MjData, adr: np.ndarray, dim: np.ndarray,
                        frame: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """World-frame force on geom2 of each contact, decoded from efc_force like mj_contactForce."""
    ef = data.efc_force
    if model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL:
        assert np.all(dim == 3), "taxel contacts are condim 3"
        f = ef[adr[:, None] + np.arange(4)]
        fc = np.stack([f.sum(1), mu[:, 0] * (f[:, 0] - f[:, 1]), mu[:, 1] * (f[:, 2] - f[:, 3])], 1)
    else:
        fc = ef[adr[:, None] + np.arange(3)]
    return np.einsum("ni,nij->nj", fc, frame.reshape(-1, 3, 3))


def taxel_forces(model: mujoco.MjModel, data: mujoco.MjData, idx: WalkIndex) -> np.ndarray:
    """Compressive load (N) on every taxel along its sole normal, shape (2 * n_taxel,) = [left..., right...].

    A pressure film measures stress normal to the sole, so each contact's full
    force (normal + friction) is projected onto the foot's z axis. Summing raw
    normal magnitudes instead would count the opposing, cancelling contacts a
    small sphere gets from neighbouring heightfield prisms as load.
    """
    out = np.zeros(idx.taxel_geoms.size)
    n = data.ncon
    if n == 0:
        return out
    con = data.contact
    g = con.geom[:n]
    t1, t2 = idx.geom_to_taxel[g[:, 0]], idx.geom_to_taxel[g[:, 1]]
    t = np.maximum(t1, t2)
    adr = con.efc_address[:n]
    ok = (t >= 0) & (adr >= 0)
    if not ok.any():
        return out
    fw = contact_force_world(model, data, adr[ok], con.dim[:n][ok], con.frame[:n][ok], con.friction[:n][ok])
    fw *= np.where(t1[ok] >= 0, -1.0, 1.0)[:, None]          # force acting on the taxel
    t = t[ok]
    foot = t // idx.n_taxel
    zf = data.xmat[idx.foot_bodies[foot]].reshape(-1, 3, 3)[:, :, 2]
    np.add.at(out, t, np.einsum("ni,ni->n", fw, zf))
    return np.maximum(out, 0.0)


def taxel_forces_sensor(data: mujoco.MjData, idx: WalkIndex) -> np.ndarray:
    """Same quantity as ``taxel_forces``, from the per-taxel contact sensors (the MJX-compatible path)."""
    return taxel_load_from_sensors(np.asarray(data.sensordata), idx.taxel_sensor_adr,
                                   data.xmat[idx.foot_bodies].reshape(2, 3, 3), idx.n_taxel, np)


def taxel_load_from_sensors(sensordata, adr, foot_xmat, n_taxel: int, xp):
    """Sole-normal load per taxel from contact-sensor slots [force(3, contact frame), normal(3), tangent(3)].

    ``xp`` is numpy or jax.numpy. A sensor slot's force acts on the terrain (its
    geom2), so the load on the taxel is the negative, projected on the foot z axis.
    """
    from walk_model import TAXEL_SLOTS
    s = sensordata[adr[:, None] + xp.arange(TAXEL_SLOTS * 9)].reshape(-1, TAXEL_SLOTS, 9)
    f, nrm, tan = s[..., 0:3], s[..., 3:6], s[..., 6:9]
    fw = f[..., :1] * nrm + f[..., 1:2] * tan + f[..., 2:3] * xp.cross(nrm, tan)
    fw = fw.sum(1).reshape(2, n_taxel, 3)
    z = foot_xmat[:, :, 2]
    return xp.maximum(-(fw * z[:, None, :]).sum(-1).reshape(-1), 0.0)


class PiezoSole:
    def __init__(self, n: int, dt: float = SIM_DT, tau: float = PIEZO_TAU, gain: float = PIEZO_GAIN,
                 noise: float = PIEZO_NOISE, rng: np.random.Generator | None = None):
        self.n, self.alpha, self.gain, self.noise = n, float(np.exp(-dt / tau)), gain, noise
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.reset()

    def reset(self, F0: np.ndarray | None = None) -> None:
        self.v = np.zeros(self.n)
        self.F_prev = np.zeros(self.n) if F0 is None else np.asarray(F0, float).copy()

    def step(self, F: np.ndarray) -> np.ndarray:
        self.v = np.clip(self.alpha * self.v + self.gain * (F - self.F_prev), -PIEZO_VMAX, PIEZO_VMAX)
        self.F_prev = F.copy()
        return self.read()

    def read(self) -> np.ndarray:
        y = self.v + self.noise * self.rng.standard_normal(self.n)
        return np.clip(np.round(y / PIEZO_LSB) * PIEZO_LSB, -PIEZO_VMAX, PIEZO_VMAX)


class PiezoLoadEstimator:
    """Per-taxel load reconstructed from piezo voltages alone (charge integration).

    Inverts the charge-amp filter, dF = (v[k] - alpha v[k-1]) / gain, and
    integrates it with a slow leak (tau 3 s) and a clamp at zero to stop noise
    and rail-clipping from drifting the estimate.
    """

    def __init__(self, n: int, dt: float = SIM_DT, tau: float = PIEZO_TAU, gain: float = PIEZO_GAIN,
                 tau_leak: float = 3.0):
        self.alpha, self.gain, self.leak = float(np.exp(-dt / tau)), gain, float(np.exp(-dt / tau_leak))
        self.n = n
        self.reset()

    def reset(self, F0: np.ndarray | None = None) -> None:
        self.F = np.zeros(self.n) if F0 is None else np.asarray(F0, float).copy()
        self.v_prev = np.zeros(self.n)

    def step(self, v: np.ndarray) -> np.ndarray:
        self.F = np.maximum(self.leak * self.F + (v - self.alpha * self.v_prev) / self.gain, 0.0)
        self.v_prev = v.copy()
        return self.F


class ContactDetector:
    """Per-foot touchdown events from a load signal: hysteresis + minimum swing time."""

    def __init__(self, on: float, off: float, min_swing: float = 0.1, dt: float = SIM_DT):
        self.on, self.off, self.min_below = on, off, int(round(min_swing / dt))
        self.reset()

    def reset(self) -> None:
        self.stance, self.below = np.ones(2, bool), np.zeros(2, int)

    def step(self, load: np.ndarray) -> np.ndarray:
        """load (2,) -> bool (2,) touchdown this step."""
        td = np.zeros(2, bool)
        for f in range(2):
            if self.stance[f]:
                self.below[f] = self.below[f] + 1 if load[f] < self.off else 0
                if self.below[f] >= self.min_below:
                    self.stance[f] = False
            elif load[f] > self.on:
                self.stance[f], self.below[f], td[f] = True, 0, True
        return td


PIEZO_TD = dict(on=80.0, off=40.0)    # N, on the piezo-reconstructed foot load
GT_TD = dict(on=30.0, off=10.0)       # N, on the true foot load


def piezo_step_jax(v, F_prev, F, alpha: float, gain: float = PIEZO_GAIN):
    """JAX twin of PiezoSole.step (noise/quantization applied by the caller)."""
    import jax.numpy as jnp
    return jnp.clip(alpha * v + gain * (F - F_prev), -PIEZO_VMAX, PIEZO_VMAX)


# ------------------------------------------------------------------ LiDAR
_G2 = 1.32471795724474602596          # plastic number -> R2 sequence
_A1, _A2 = 1.0 / _G2, 1.0 / _G2 ** 2


class Mid360Lidar:
    def __init__(self, model: mujoco.MjModel, idx: WalkIndex, n_rays: int = 20000, rate: float = 10.0,
                 el_range=(-7.0, 52.0), rmin: float = 0.1, rmax: float = 40.0, sigma: float = 0.02,
                 rng: np.random.Generator | None = None):
        self.m, self.site = model, idx.lidar_site
        self.n, self.rate, self.rmin, self.rmax, self.sigma = n_rays, rate, rmin, rmax, sigma
        self.s_lo, self.s_hi = np.sin(np.radians(el_range[0])), np.sin(np.radians(el_range[1]))
        self.rng = rng if rng is not None else np.random.default_rng(1)
        self.geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self.frame = 0
        self._gid = np.zeros(n_rays, dtype=np.int32)
        self._dist = np.zeros(n_rays)

    def pattern(self, frame: int) -> np.ndarray:
        """Unit ray directions (n, 3) in the sensor frame for a given frame index."""
        i = np.arange(frame * self.n, (frame + 1) * self.n, dtype=np.float64)
        u, w = np.mod(0.5 + _A1 * i, 1.0), np.mod(0.5 + _A2 * i, 1.0)
        az = 2 * np.pi * u
        s = self.s_lo + (self.s_hi - self.s_lo) * w      # uniform in sin(el): uniform on the band
        c = np.sqrt(1 - s * s)
        return np.stack([c * np.cos(az), c * np.sin(az), s], axis=1)

    def scan(self, data: mujoco.MjData) -> dict:
        """One frame. Returns world points of valid returns plus the sensor pose."""
        R = data.site_xmat[self.site].reshape(3, 3)
        p = data.site_xpos[self.site].copy()
        vec = self.pattern(self.frame) @ R.T
        self.frame += 1
        mujoco.mj_multiRay(self.m, data, p, vec.ravel(), self.geomgroup, 1, -1,
                           self._gid, self._dist, None, self.n, self.rmax)
        d = self._dist.copy()
        ok = (self._gid >= 0) & (d > self.rmin)
        d = d[ok] + self.sigma * self.rng.standard_normal(ok.sum())
        return {"origin": p, "R": R, "points": (p + vec[ok] * d[:, None]).astype(np.float32),
                "geom": self._gid[ok].copy()}


# ------------------------------------------------------------------ height map
# Robot-centric, yaw-aligned grid of terrain heights (policy input).
HMAP_X = np.round(np.arange(-0.4, 1.2001, 0.1), 3)   # 17 cells, forward
HMAP_Y = np.round(np.arange(-0.5, 0.5001, 0.1), 3)   # 11 cells, left
HMAP_SHAPE = (len(HMAP_X), len(HMAP_Y))
N_HMAP = HMAP_SHAPE[0] * HMAP_SHAPE[1]               # 187
HMAP_NOMINAL = 0.75                                  # pelvis height above ground when standing


def hmap_points(base_xy: np.ndarray, yaw: float) -> np.ndarray:
    """World xy of the height-map cell centres, shape (N_HMAP, 2)."""
    gx, gy = np.meshgrid(HMAP_X, HMAP_Y, indexing="ij")
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([base_xy[0] + c * gx - s * gy, base_xy[1] + s * gx + c * gy], -1).reshape(-1, 2)


def hmap_obs(base_z: float, cell_z: np.ndarray) -> np.ndarray:
    """Observation encoding shared with the MJX env: pelvis height above each cell minus nominal."""
    return np.clip(base_z - cell_z - HMAP_NOMINAL, -1.0, 1.0)


def exact_hmap(terrain: Terrain, base_xy: np.ndarray, yaw: float) -> np.ndarray:
    pts = hmap_points(base_xy, yaw)
    return terrain.height(pts[:, 0], pts[:, 1])


class ElevationMap:
    """World-frame 2.5-D map fused from LiDAR scans; sampled at the robot-centric cells.

    Scans are registered with the simulator's true sensor pose (a stand-in for
    LiDAR-inertial odometry). Cells keep an exponentially forgotten mean of the
    point heights, so ground the body currently hides stays mapped from earlier
    scans.
    """

    def __init__(self, x_range=(-3.0, 19.0), y_range=(-4.5, 4.5), res: float = 0.05,
                 max_range: float = 3.0, forget: float = 0.5):
        self.x0, self.y0, self.res = x_range[0], y_range[0], res
        self.nx = int(round((x_range[1] - x_range[0]) / res))
        self.ny = int(round((y_range[1] - y_range[0]) / res))
        self.max_range, self.forget = max_range, forget
        self.reset()

    def reset(self) -> None:
        self.sum = np.zeros((self.nx, self.ny))
        self.w = np.zeros((self.nx, self.ny))

    def add(self, scan: dict, base_xy: np.ndarray, base_z: float) -> None:
        P = scan["points"].astype(np.float64)
        near = (np.hypot(P[:, 0] - base_xy[0], P[:, 1] - base_xy[1]) < self.max_range) & (P[:, 2] < base_z - 0.3)
        P = P[near]
        ix = np.floor((P[:, 0] - self.x0) / self.res).astype(int)
        iy = np.floor((P[:, 1] - self.y0) / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ix, iy, z = ix[ok], iy[ok], P[ok, 2]
        s = np.zeros_like(self.sum)
        c = np.zeros_like(self.w)
        np.add.at(s, (ix, iy), z)
        np.add.at(c, (ix, iy), 1.0)
        hit = c > 0
        self.sum[hit] = self.forget * self.sum[hit] + s[hit]
        self.w[hit] = self.forget * self.w[hit] + c[hit]

    def add_footprint(self, foot_xmat: np.ndarray, foot_xpos: np.ndarray, sole_xy: np.ndarray) -> None:
        """Proprioceptive mapping: a foot in stance marks the ground under its sole (the LiDAR's blind zone).

        sole_xy: (n, 2) taxel centres in the foot frame; the sole bottom is SOLE_Z below the foot origin.
        """
        from walk_model import SOLE_Z
        R = foot_xmat.reshape(3, 3)
        pts = foot_xpos + np.c_[sole_xy, np.full(len(sole_xy), SOLE_Z)] @ R.T
        ix = np.floor((pts[:, 0] - self.x0) / self.res).astype(int)
        iy = np.floor((pts[:, 1] - self.y0) / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ix, iy, z = ix[ok], iy[ok], pts[ok, 2]
        self.sum[ix, iy] = self.forget * self.sum[ix, iy] + z
        self.w[ix, iy] = self.forget * self.w[ix, iy] + 1.0

    def sample(self, base_xy: np.ndarray, yaw: float, fallback_z: float) -> tuple[np.ndarray, np.ndarray]:
        """Cell heights and a coverage mask. Unmapped cells take the nearest mapped cell of the
        robot-centric grid (inpainting); only if nothing is mapped do they take ``fallback_z``."""
        from scipy.ndimage import distance_transform_edt
        pts = hmap_points(base_xy, yaw)
        ix = np.clip(np.floor((pts[:, 0] - self.x0) / self.res).astype(int), 0, self.nx - 1)
        iy = np.clip(np.floor((pts[:, 1] - self.y0) / self.res).astype(int), 0, self.ny - 1)
        w = self.w[ix, iy]
        cov = w > 0
        z = np.where(cov, self.sum[ix, iy] / np.maximum(w, 1e-9), fallback_z)
        if cov.any() and not cov.all():
            grid_cov = cov.reshape(HMAP_SHAPE)
            _, (ni, nj) = distance_transform_edt(~grid_cov, return_indices=True)
            z = z.reshape(HMAP_SHAPE)[ni, nj].ravel()
        return z, cov


class ScanBuffer:
    """Last few LiDAR frames for display."""

    def __init__(self, keep: int = 3):
        self.frames = deque(maxlen=keep)

    def push(self, scan: dict) -> None:
        self.frames.append(scan["points"])

    def points(self) -> np.ndarray:
        return np.concatenate(list(self.frames)) if self.frames else np.zeros((0, 3), np.float32)
