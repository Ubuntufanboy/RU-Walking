#!/usr/bin/env python3
"""Closed-loop walking rollout on the bumpy course, logging every sensor for the video.

Physics 500 Hz, policy 50 Hz, LiDAR 10 Hz. Logged to results_walk/rollout.npz:
  500 Hz: qpos, taxel normal forces (GT), piezo voltages (sensor), command
   10 Hz: LiDAR frames (world points, float16), sensor origin
   50 Hz: LiDAR elevation map at the robot-centric cells + exact terrain heights
plus a JSON summary with distance, falls and piezo touchdown timing vs ground truth.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import mujoco
import numpy as np

import walk_model as wm
from walk_policy import UnitreeWalker
from walk_sensors import (GT_TD, PIEZO_TD, ContactDetector, ElevationMap, Mid360Lidar,
                          PiezoLoadEstimator, PiezoSole, exact_hmap, taxel_forces)

RESULTS = os.path.join(wm.HERE, "results_walk")
FOOT_SOLE = -wm.SOLE_Z                # ankle_roll_link origin above the ground (same as walk_mjx_env)
LIDAR_EVERY = 50                     # physics steps per LiDAR frame (10 Hz)


def path_y(x):
    """Reference path: straight run-in, then a gentle S-curve down the course."""
    return np.where(x < 3.0, 0.0, 0.45 * np.sin(2 * np.pi * (x - 3.0) / 9.0))


def command(t: float, qpos: np.ndarray) -> np.ndarray:
    """Joystick command from a path follower: speed ramp + yaw-rate feedback on heading."""
    vx = 0.0 if t < 1.0 else min(0.55, 0.55 * (t - 1.0) / 2.0)
    x, y = qpos[0], qpos[1]
    yaw = 2 * np.arctan2(qpos[6], qpos[3])
    slope = (path_y(x + 0.05) - path_y(x - 0.05)) / 0.1
    heading = np.arctan(slope) - np.arctan(1.2 * (y - path_y(x)))
    err = (heading - yaw + np.pi) % (2 * np.pi) - np.pi
    wz = float(np.clip(1.5 * err, -0.45, 0.45)) if vx > 0 else 0.0
    return np.array([vx, 0.0, wz])


def make_policy(spec: str, m=None, idx=None, terr=None):
    """``m``/``idx``/``terr`` are only used by ``mpc:`` -- unlike PPOWalker/UnitreeWalker (which
    only consume the noisy sensor obs, agnostic to which terrain produced it), MPCWalker plans
    directly against the known terrain and needs the compiled model for site lookups."""
    if spec == "unitree":
        return UnitreeWalker()
    if spec.startswith("ppo:"):
        from walk_policy import PPOWalker
        return PPOWalker(spec[4:])
    if spec.startswith("mpc:"):
        from walk_mpc import MPCWalker
        return MPCWalker(spec[4:], m, idx, terr)
    raise ValueError(spec)


def match_events(gt: list[float], pz: list[float], window: float = 0.1):
    errs, missed = [], 0
    pz = np.array(pz)
    for t in gt:
        if len(pz) == 0:
            missed += 1
            continue
        j = int(np.argmin(np.abs(pz - t)))
        if abs(pz[j] - t) <= window:
            errs.append(pz[j] - t)
        else:
            missed += 1
    false = max(0, len(pz) - len(errs))
    return np.array(errs), missed, false


def run(policy: str = "unitree", amp: float = 0.06, seed: int = 0, seconds: float = 32.0,
        rays: int = 20000, log: bool = True, verbose: bool = True, out: str | None = None) -> dict:
    out = out or os.path.join(RESULTS, "rollout.npz")
    terr = wm.course_terrain(amp=amp, seed=seed)
    _, m, idx, _ = wm.build(terr, seed=seed, studio=False)
    d = mujoco.MjData(m)
    wm.reset_pose(m, d, idx, terr)
    pol = make_policy(policy, m, idx, terr)
    pol.reset()
    rng = np.random.default_rng(seed + 7)
    piezo = PiezoSole(idx.taxel_geoms.size, rng=rng)
    lidar = Mid360Lidar(m, idx, n_rays=rays, rng=np.random.default_rng(seed + 8))
    emap = ElevationMap()
    mujoco.mj_forward(m, d)
    F0 = taxel_forces(m, d, idx)
    piezo.reset(F0)
    load_est = PiezoLoadEstimator(idx.taxel_geoms.size)
    load_est.reset(F0)
    det_gt, det_pz = ContactDetector(**GT_TD), ContactDetector(**PIEZO_TD)
    nt = idx.n_taxel
    td_gt, td_pz = [[], []], [[], []]

    def sense_now():
        yaw = 2 * np.arctan2(d.qpos[6], d.qpos[3])
        fb = float(np.mean(d.xpos[idx.foot_bodies, 2])) - FOOT_SOLE
        z, cov = emap.sample(d.qpos[:2], yaw, fb)
        return {"piezo": piezo.read(), "cell_z": z, "cov": cov, "yaw": yaw}

    sc = lidar.scan(d)
    emap.add(sc, d.qpos[:2], d.qpos[2])
    d.ctrl[:] = pol.start(d, idx, command(0.0, d.qpos), sense_now())
    n = int(seconds / wm.SIM_DT)
    L = {k: [] for k in ("qpos", "qvel", "ctrl", "F", "v", "cmd", "load_pz")}
    lid_pts, lid_org, lid_t = [], [], []
    hm_lidar, hm_true, hm_cov = [], [], []
    fell_at = None
    t0 = time.perf_counter()
    for k in range(n):
        t = k * wm.SIM_DT
        cmd = command(t, d.qpos)
        mujoco.mj_step(m, d)
        F = taxel_forces(m, d, idx)
        v = piezo.step(F)
        if k % LIDAR_EVERY == LIDAR_EVERY - 1:
            sc = lidar.scan(d)
            emap.add(sc, d.qpos[:2], d.qpos[2])
            if log:
                lid_pts.append(sc["points"].astype(np.float16))
                lid_org.append(sc["origin"])
                lid_t.append(t + wm.SIM_DT)
        sense = sense_now() if k % wm.POLICY_DECIMATION == wm.POLICY_DECIMATION - 1 else None
        d.ctrl[:] = pol.after_physics_step(d, idx, cmd, sense)
        Fh = load_est.step(v)
        foot_gt = np.array([F[:nt].sum(), F[nt:].sum()])
        foot_pz = np.array([Fh[:nt].sum(), Fh[nt:].sum()])
        for f in np.flatnonzero(det_gt.step(foot_gt)):
            td_gt[f].append(t)
        for f in np.flatnonzero(det_pz.step(foot_pz)):
            td_pz[f].append(t)
        if log:
            L["load_pz"].append(foot_pz.astype(np.float32))
            L["qpos"].append(d.qpos.copy())
            L["qvel"].append(d.qvel.copy())
            L["ctrl"].append(d.ctrl.copy())
            L["F"].append(F.astype(np.float32))
            L["v"].append(v.astype(np.float32))
            L["cmd"].append(cmd)
        if log and sense is not None:
            hm_lidar.append(sense["cell_z"].astype(np.float32))
            hm_cov.append(sense["cov"])
            hm_true.append(exact_hmap(terr, d.qpos[:2], sense["yaw"]).astype(np.float32))
        up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
        if fell_at is None and (d.qpos[2] - float(terr.height(*d.qpos[:2])) < 0.45 or up < 0.5):
            fell_at = t
            if verbose:
                print(f"fell at {t:.2f} s")
            break
    wall = time.perf_counter() - t0

    qpos = np.array(L["qpos"]) if log else None
    qvel = np.array(L["qvel"]) if log else None
    ctrl = np.array(L["ctrl"]) if log else None
    summary = {"policy": policy, "amp": amp, "seed": seed, "seconds": seconds, "wall_s": round(wall, 1),
               "fell_at": fell_at, "final_xy": d.qpos[:2].round(3).tolist(),
               "distance_m": None, "max_abs_y": None}
    if log and len(qpos):
        xy = qpos[:, :2]
        summary["distance_m"] = round(float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()), 2)
        # terrain actually walked over: heights in a +-0.3 m band around the path, after the run-in
        walked = xy[::50][xy[::50, 0] > 3.0]
        walked = walked if len(walked) else xy[::50]
        band = np.concatenate([terr.height(walked[:, 0], walked[:, 1] + dy) for dy in np.linspace(-0.3, 0.3, 13)])
        summary["terrain_cm"] = {"min": round(float(band.min()) * 100, 1), "max": round(float(band.max()) * 100, 1),
                                 "p5": round(float(np.percentile(band, 5)) * 100, 1),
                                 "p95": round(float(np.percentile(band, 95)) * 100, 1)}
        summary["max_abs_y"] = round(float(np.abs(xy[:, 1]).max()), 2)
        F, V = np.array(L["F"]), np.array(L["v"])
        errs_all, miss_all, false_all, n_gt = [], 0, 0, 0
        for f in range(2):
            e, miss, false = match_events(td_gt[f], td_pz[f])
            errs_all += list(e)
            miss_all += miss
            false_all += false
            n_gt += len(td_gt[f])
        e = np.array(errs_all) * 1e3
        summary["touchdowns"] = {"gt": n_gt, "detected": int(len(e)), "missed": miss_all,
                                 "false": false_all,
                                 "lag_ms_median": round(float(np.median(e)), 1) if len(e) else None,
                                 "lag_ms_p95_abs": round(float(np.percentile(np.abs(e), 95)), 1) if len(e) else None}
        st = F.reshape(len(F), 2, nt).sum(2)
        lp = np.array(L["load_pz"])
        mask = st > 100
        summary["piezo_load_rel_err_median"] = round(float(np.median(np.abs(lp[mask] - st[mask]) / st[mask])), 3)
        hl, ht, hc = np.array(hm_lidar), np.array(hm_true), np.array(hm_cov)
        herr = np.abs(hl - ht)[hc]
        summary["heightmap"] = {"coverage": round(float(hc.mean()), 3),
                                "err_cm_median": round(float(np.median(herr)) * 100, 2),
                                "err_cm_p95": round(float(np.percentile(herr, 95)) * 100, 2)}
        summary["lidar"] = {"rays_per_frame": rays, "frames": len(lid_pts),
                            "returns_per_frame": int(np.mean([len(p) for p in lid_pts]))}
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        np.savez_compressed(
            out, qpos=qpos.astype(np.float32), qvel=qvel.astype(np.float32), ctrl=ctrl.astype(np.float32), F=F, v=V,
            cmd=np.array(L["cmd"], np.float32), dt=wm.SIM_DT, amp=amp, seed=seed,
            lidar_t=np.array(lid_t), lidar_origin=np.array(lid_org, np.float32),
            lidar_n=np.array([len(p) for p in lid_pts]), lidar_pts=np.concatenate(lid_pts),
            hm_lidar=hl, hm_true=ht, hm_cov=hc, taxel_xy=idx.taxel_xy, load_pz=lp,
            td_gt_L=np.array(td_gt[0]), td_gt_R=np.array(td_gt[1]),
            td_pz_L=np.array(td_pz[0]), td_pz_R=np.array(td_pz[1]))
        with open(out.replace(".npz", ".json"), "w") as fh:
            json.dump(summary, fh, indent=1)
    if verbose:
        print(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="unitree", help="unitree | ppo:<run dir>")
    ap.add_argument("--out", default=None, help="npz path (default results_walk/rollout.npz)")
    ap.add_argument("--amp", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=32.0)
    ap.add_argument("--rays", type=int, default=20000)
    ap.add_argument("--sweep", type=str, default="", help="comma list of amplitudes, no logging")
    args = ap.parse_args()
    if args.sweep:
        for a in [float(x) for x in args.sweep.split(",")]:
            s = run(args.policy, a, args.seed, args.seconds, rays=200, log=False, verbose=False)
            print(f"amp {a * 100:.0f} cm: fell_at={s['fell_at']} final_xy={s['final_xy']}", flush=True)
        return
    run(args.policy, args.amp, args.seed, args.seconds, args.rays, out=args.out)


if __name__ == "__main__":
    main()
