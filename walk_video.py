#!/usr/bin/env python3
"""Render the G1 bumpy-terrain walking video (1920x1080 @ 50 fps) from results_walk/rollout.npz.

Sections: title -> closed-loop walk (chase view with LiDAR returns + glowing
piezo taxels, "what the LiDAR sees" panel, sole pressure maps, piezo and load
traces) -> slow-motion footstep close-up -> results card.

LiDAR returns are splatted into the MuJoCo renders in numpy, depth-tested
against the render's own depth buffer, so the robot correctly occludes them.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time

import cairo
import matplotlib
import mujoco
import numpy as np

import walk_model as wm
from humanoid_video import (BG, DIM, FPS, GT, H, HEADER_H, IM, LINE, MARGIN, MONO, PANEL, TEXT, TGT, W,
                            Video, circle, ease, header, line_chart, paste_rgb, rgba, rrect, text, view_label)

RESULTS = os.path.join(wm.HERE, "results_walk")

MAIN_X, MAIN_Y, MAIN_W, MAIN_H = MARGIN, HEADER_H, 1180, 640
SIDE_X = MAIN_X + MAIN_W + 12
SIDE_W = W - MARGIN - SIDE_X
LID_H = 400
SOLE_Y = MAIN_Y + LID_H + 12
SOLE_H = MAIN_H - LID_H - 12
BAND_Y = MAIN_Y + MAIN_H + 12
BAND_H = H - BAND_Y - MARGIN
CHART_W = (W - 2 * MARGIN - 24) // 3

V_SCALE = 2.0                     # V, taxel colour saturation
Z_LO, Z_HI = -0.08, 0.55          # m, LiDAR height colour range
HEEL, MID, TOE = range(0, 3), range(3, 5), range(5, 8)
C_HEEL, C_MID, C_TOE = (0.36, 0.72, 1.0), (0.8, 0.5, 1.0), (1.0, 0.62, 0.28)
C_LEFT, C_RIGHT = GT, (1.0, 0.62, 0.28)
TURBO = (matplotlib.colormaps["turbo"](np.linspace(0.08, 0.95, 256))[:, :3] * 255).astype(np.float32)


def piezo_rgb(v):
    """Diverging colour for piezo voltage: blue (unloading) - dark - orange/white (loading)."""
    u = np.clip(np.asarray(v, float) / V_SCALE, -1, 1)[..., None]
    dark = np.array([0.13, 0.14, 0.17])
    pos = np.array([1.0, 0.55, 0.15])
    hot = np.array([1.0, 0.95, 0.8])
    neg = np.array([0.25, 0.55, 1.0])
    up = np.where(u > 0.6, pos + (hot - pos) * ((u - 0.6) / 0.4), dark + (pos - dark) * (u / 0.6))
    return np.where(u >= 0, up, dark + (neg - dark) * (-u))


# ============================================================ renderer
class WalkView:
    def __init__(self, model: mujoco.MjModel, idx: wm.WalkIndex, w: int, h: int, groups=(1, 0, 1, 0, 1, 0)):
        self.m, self.idx, self.w, self.h = model, idx, w, h
        self.r = mujoco.Renderer(model, h, w)
        self.d = mujoco.MjData(model)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = groups
        self.opt.sitegroup[:] = [0] * 6
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.tan = math.tan(math.radians(model.vis.global_.fovy) / 2)
        self.taxel_of = {int(g): k for k, g in enumerate(idx.taxel_geoms.ravel())}

    def set_camera(self, azimuth, elevation, distance, lookat):
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, distance
        self.cam.lookat[:] = lookat

    def render(self, qpos, taxel_v=None, taxel_scale=1.0):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        self.r.update_scene(self.d, self.cam, self.opt)
        scn = self.r.scene
        if taxel_v is not None:
            cols = piezo_rgb(taxel_v)
            for i in range(scn.ngeom):
                g = scn.geoms[i]
                k = self.taxel_of.get(int(g.objid)) if g.objtype == mujoco.mjtObj.mjOBJ_GEOM else None
                if k is not None:
                    g.rgba[:3] = cols[k]
                    g.emission = float(min(1.0, 0.2 + abs(taxel_v[k]) / V_SCALE))
                    g.size[:] = np.asarray(g.size) * taxel_scale      # visual only
        c = scn.camera[0]
        self.pos, self.fwd, self.up = np.array(c.pos), np.array(c.forward), np.array(c.up)
        rgb = self.r.render().copy()
        self.r.enable_depth_rendering()
        depth = self.r.render().copy()
        self.r.disable_depth_rendering()
        return rgb, depth

    def splat(self, rgb, depth, P, col, alpha=1.0, size=2, tol=0.04):
        """Draw world points P (n,3) with colours col (n,3) into rgb, hidden where the scene is closer."""
        if len(P) == 0:
            return rgb
        right = np.cross(self.fwd, self.up)
        rel = P - self.pos
        z = rel @ self.fwd
        ok = z > 0.1
        rel, z, col = rel[ok], z[ok], col[ok]
        u = ((rel @ right) / (z * self.tan * self.w / self.h) * 0.5 + 0.5) * self.w
        v = (0.5 - (rel @ self.up) / (z * self.tan) * 0.5) * self.h
        ui, vi = u.astype(int), v.astype(int)
        ok = (ui >= 0) & (ui < self.w - size) & (vi >= 0) & (vi < self.h - size)
        ui, vi, z, col = ui[ok], vi[ok], z[ok], col[ok]
        vis = z < depth[vi, ui] + tol
        ui, vi, col = ui[vis], vi[vis], col[vis]
        out = rgb.astype(np.float32)
        for du in range(size):
            for dv in range(size):
                out[vi + dv, ui + du] = out[vi + dv, ui + du] * (1 - alpha) + col * alpha
        return out.astype(np.uint8)


def height_colors(P):
    k = np.clip((P[:, 2] - Z_LO) / (Z_HI - Z_LO) * 255, 0, 255).astype(int)
    return TURBO[k]


# ============================================================ data
class Rollout:
    def __init__(self, path):
        z = np.load(path)
        self.qpos = z["qpos"].astype(np.float64)
        self.F, self.v, self.cmd = z["F"], z["v"], z["cmd"]
        self.load_pz = z["load_pz"]
        self.dt = float(z["dt"])
        self.amp, self.seed = float(z["amp"]), int(z["seed"])
        self.n = len(self.qpos)
        self.T = self.n * self.dt
        off = np.concatenate([[0], np.cumsum(z["lidar_n"])])
        pts = z["lidar_pts"].astype(np.float32)
        self.lidar = [pts[off[i]:off[i + 1]] for i in range(len(off) - 1)]
        self.lidar_t = z["lidar_t"]
        self.td = {"L": z["td_pz_L"], "R": z["td_pz_R"]}
        self.td_gt = {"L": z["td_gt_L"], "R": z["td_gt_R"]}
        nt = self.F.shape[1] // 2
        self.nt = nt
        self.load_gt = self.F.reshape(self.n, 2, nt).sum(2)
        self.t = np.arange(self.n) * self.dt
        # smoothed base track for cameras
        k = int(0.8 / self.dt)
        ker = np.ones(k) / k
        pad = lambda x: np.convolve(np.pad(x, (k, k), mode="edge"), ker, mode="same")[k:-k]
        self.xs, self.ys, self.zs = pad(self.qpos[:, 0]), pad(self.qpos[:, 1]), pad(self.qpos[:, 2])
        yaw = np.unwrap(2 * np.arctan2(self.qpos[:, 6], self.qpos[:, 3]))
        self.yaw_s = pad(yaw)
        self.dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.qpos[:, :2], axis=0), axis=1))])
        # decimated traces for charts (max-|x| per 4-sample block keeps spikes)
        self.dec = 4
        m = self.n // self.dec * self.dec
        self.tc = self.t[:m:self.dec]

        def dec_absmax(x):
            b = x[:m].reshape(-1, self.dec)
            return b[np.arange(len(b)), np.argmax(np.abs(b), 1)]

        self.region = {}
        for f, name in enumerate("LR"):
            for rname, rows in (("heel", HEEL), ("mid", MID), ("toe", TOE)):
                cols = [f * nt + r * wm.TAXEL_COLS + c for r in rows for c in range(wm.TAXEL_COLS)]
                self.region[name, rname] = dec_absmax(self.v[:, cols].sum(1))
        self.load_gt_c = self.load_gt[:m].reshape(-1, self.dec, 2).mean(1)
        self.load_pz_c = self.load_pz[:m].reshape(-1, self.dec, 2).mean(1)

    def k_at(self, t):
        return int(np.clip(round(t / self.dt), 0, self.n - 1))

    def lidar_frames(self, t, n_frames):
        j = int(np.searchsorted(self.lidar_t, t, side="right")) - 1
        return [(self.lidar[i], j - i) for i in range(max(0, j - n_frames + 1), j + 1)]


# ============================================================ panels
def sole_panel(ctx, x, y, w, h, ro: Rollout, k, big=False):
    ctx.set_source_rgba(*rgba(PANEL))
    rrect(ctx, x, y, w, h, 10)
    ctx.fill()
    v = ro.v[k]
    pitch = 44 if big else 20
    r_tax = 15 if big else 7
    fw, fh = pitch * wm.TAXEL_COLS + 14, pitch * wm.TAXEL_ROWS + 14
    col_w = 0 if big else 200
    if big:
        text(ctx, "PIEZO SOLES  ·  64 taxels @ 500 Hz", x + 16, y + 26, 14, DIM, bold=True)
    else:
        text(ctx, "PIEZO SOLES", x + 16, y + 30, 14, DIM, bold=True)
        text(ctx, "64 taxels @ 500 Hz", x + 16, y + 50, 13, DIM)
        text(ctx, "bar: load from piezo", x + 16, y + 150, 11, DIM)
        text(ctx, "tick: true load", x + 16, y + 166, 11, DIM)
    gap = (w - col_w - 2 * (fw + (0 if big else 60))) / 3
    top = y + (h - fh) / 2 + (18 if big else 8)
    for f, name in enumerate(("LEFT", "RIGHT")):
        fx = x + col_w + gap * (f + 1) + (fw + (0 if big else 60)) * f
        ctx.set_source_rgba(0.1, 0.11, 0.14, 1)
        rrect(ctx, fx, top, fw, fh, fw * 0.45)
        ctx.fill()
        ctx.set_source_rgba(*rgba(LINE))
        ctx.set_line_width(1.5)
        rrect(ctx, fx, top, fw, fh, fw * 0.45)
        ctx.stroke()
        cols = piezo_rgb(v[f * ro.nt:(f + 1) * ro.nt])
        for row in range(wm.TAXEL_ROWS):
            for c in range(wm.TAXEL_COLS):
                kk = row * wm.TAXEL_COLS + c
                cx = fx + 7 + pitch * (wm.TAXEL_COLS - 1 - c) + pitch / 2    # +y (robot left) to screen left
                cy = top + 7 + pitch * (wm.TAXEL_ROWS - 1 - row) + pitch / 2  # toe up
                ctx.set_source_rgb(*cols[kk])
                circle(ctx, cx, cy, r_tax)
                ctx.fill()
        text(ctx, name, fx + fw / 2, top - 8, 13 if not big else 16, TEXT, bold=True, align="center")
        if big:
            text(ctx, "toe", fx + fw + 10, top + 20, 12, DIM)
            text(ctx, "heel", fx + fw + 10, top + fh - 8, 12, DIM)
        # load bar: piezo-reconstructed (fill) vs true (tick)
        bx, by, bw, bh = fx + fw + (16 if not big else 50), top, 14 if not big else 20, fh
        lg, lp = ro.load_gt[k, f], ro.load_pz[k, f]
        full = 700.0
        ctx.set_source_rgba(0.1, 0.11, 0.14, 1)
        rrect(ctx, bx, by, bw, bh, 4)
        ctx.fill()
        hp = bh * min(lp / full, 1)
        ctx.set_source_rgba(*rgba(C_LEFT if f == 0 else C_RIGHT, 0.95))
        rrect(ctx, bx, by + bh - hp, bw, max(hp, 1), 4)
        ctx.fill()
        yy = by + bh - bh * min(lg / full, 1)
        ctx.set_source_rgba(*rgba(TEXT))
        ctx.set_line_width(2)
        ctx.move_to(bx - 4, yy)
        ctx.line_to(bx + bw + 4, yy)
        ctx.stroke()
        text(ctx, f"{lp:4.0f} N", bx + bw / 2, by + bh + 16, 11 if not big else 14, TEXT, font=MONO, align="center")
    # colour legend
    lx, ly = (x + 16, y + 110) if not big else (x + w - 150, y + h - 22)
    for i in range(100):
        ctx.set_source_rgb(*piezo_rgb((i / 99 * 2 - 1) * V_SCALE))
        ctx.rectangle(lx + (0 if big else 30) + i, ly, 1.2, 8)
        ctx.fill()
    if big:
        text(ctx, f"-{V_SCALE:.0f} V", lx - 6, ly + 8, 10, DIM, font=MONO, align="right")
        text(ctx, f"+{V_SCALE:.0f} V", lx + 106, ly + 8, 10, DIM, font=MONO)
    else:
        text(ctx, f"-{V_SCALE:.0f}", lx, ly + 8, 10, DIM, font=MONO)
        text(ctx, f"+{V_SCALE:.0f} V", lx + 136, ly + 8, 10, DIM, font=MONO)
        text(ctx, "blue unloading · orange loading", lx, ly - 10, 10, DIM)


def charts(ctx, ro: Rollout, t_now, window=4.0, y=BAND_Y, h=BAND_H):
    tl = [tt for f in "LR" for tt in ro.td[f]]
    for f, name in enumerate(("LEFT", "RIGHT")):
        key = "LR"[f]
        series = [(ro.tc, ro.region[key, "heel"], C_HEEL, 2.0, None),
                  (ro.tc, ro.region[key, "mid"], C_MID, 1.6, None),
                  (ro.tc, ro.region[key, "toe"], C_TOE, 2.0, None)]
        x = MARGIN + f * (CHART_W + 12)
        line_chart(ctx, x, y, CHART_W, h, series, t_now, window, 8.0, f"{name} SOLE  ·  PIEZO BY REGION",
                   vlines=list(ro.td[key]), y_label="V", y_min=-8.0)
        lx = x + 250
        for lab, col in (("heel", C_HEEL), ("mid", C_MID), ("toe", C_TOE)):
            ctx.set_source_rgba(*rgba(col))
            ctx.rectangle(lx, y + 18, 14, 4)
            ctx.fill()
            lx += 20 + text(ctx, lab, lx + 20, y + 25, 12, DIM) + 14
    x = MARGIN + 2 * (CHART_W + 12)
    series = [(ro.tc, ro.load_gt_c[:, 0], C_LEFT, 1.2, [5, 4]), (ro.tc, ro.load_pz_c[:, 0], C_LEFT, 2.2, None),
              (ro.tc, ro.load_gt_c[:, 1], C_RIGHT, 1.2, [5, 4]), (ro.tc, ro.load_pz_c[:, 1], C_RIGHT, 2.2, None)]
    line_chart(ctx, x, y, CHART_W, h, series, t_now, window, 900.0, "FOOT LOAD  ·  PIEZO (solid) vs TRUE (dashed)",
               vlines=tl, y_label="N")


def lidar_panel(ctx, view: WalkView, ro: Rollout, t, k, q):
    yaw = ro.yaw_s[k]
    fx, fy = math.cos(yaw), math.sin(yaw)
    view.set_camera(math.degrees(yaw) + 28, -40, 6.8, (ro.xs[k] + 1.6 * fx, ro.ys[k] + 1.6 * fy, 0.0))
    rgb, depth = view.render(q)
    rgb = (rgb.astype(np.float32) * 0.9).astype(np.uint8)
    frames = ro.lidar_frames(t, 10)
    for P, age in frames:
        rgb = view.splat(rgb, depth, P, height_colors(P) * (1.0 if age == 0 else 0.55 * (0.93 ** age)),
                         alpha=1.0, size=2)
    paste_rgb(ctx, rgb, SIDE_X, MAIN_Y)
    npts = sum(len(P) for P, _ in frames)
    view_label(ctx, SIDE_X, MAIN_Y, TGT, "What the LiDAR sees", f"last 1 s · {npts / 1000:.0f}k returns, height-coloured")
    # height colour bar
    bx, by = SIDE_X + SIDE_W - 190, MAIN_Y + LID_H - 26
    ctx.set_source_rgba(0, 0, 0, 0.55)
    rrect(ctx, bx - 60, by - 10, 260, 28, 6)
    ctx.fill()
    for i in range(160):
        ctx.set_source_rgb(*(TURBO[int(i / 159 * 255)] / 255))
        ctx.rectangle(bx + i, by, 1.2, 7)
        ctx.fill()
    text(ctx, f"{Z_LO * 100:.0f} cm", bx - 6, by + 8, 10, DIM, font=MONO, align="right")
    text(ctx, f"{Z_HI * 100:.0f} cm", bx + 166, by + 8, 10, DIM, font=MONO)


def main_view(ctx, view: WalkView, ro: Rollout, t, k, q, az_off=-32.0, dist=2.7, el=-17.0, n_frames=2):
    yaw = ro.yaw_s[k]
    az = math.degrees(yaw) + az_off + 12 * math.sin(2 * math.pi * t / 18.0)
    view.set_camera(az, el, dist, (ro.xs[k], ro.ys[k], ro.zs[k] - 0.3))
    rgb, depth = view.render(q, taxel_v=ro.v[k])
    for P, age in ro.lidar_frames(t, n_frames):
        rgb = view.splat(rgb, depth, P, height_colors(P), alpha=0.9 if age == 0 else 0.45, size=2)
    return rgb


# ============================================================ sections
def section_title(video, view_full, ro: Rollout, summary, seconds=3.6):
    n = int(seconds * FPS)
    k = ro.k_at(3.0)
    for f in range(n):
        t = f / FPS
        ctx = video.ctx
        video.clear()
        yaw = ro.yaw_s[k]
        az = math.degrees(yaw) - 150 + 12 * t / seconds
        right = np.array([math.sin(math.radians(az)), -math.cos(math.radians(az))])
        look = np.array([ro.xs[k], ro.ys[k]]) - 0.95 * right          # robot sits in the right third
        view_full.set_camera(az, -12, 3.4, (look[0], look[1], ro.zs[k] - 0.3))
        rgb, depth = view_full.render(ro.qpos[k], taxel_v=ro.v[k])
        for P, age in ro.lidar_frames(3.0, 3):
            rgb = view_full.splat(rgb, depth, P, height_colors(P), alpha=0.9, size=3)
        paste_rgb(ctx, rgb, 0, 0, radius=0, alpha=0.95)
        grad = cairo.LinearGradient(0, 0, W, 0)
        grad.add_color_stop_rgba(0.0, *BG, 0.96)
        grad.add_color_stop_rgba(0.42, *BG, 0.72)
        grad.add_color_stop_rgba(0.72, *BG, 0.0)
        ctx.set_source(grad)
        ctx.paint()
        a = ease(t / 0.8)
        text(ctx, "UNITREE G1  ·  SIMULATION", 120, 380, 20, TGT, bold=True, alpha=a)
        text(ctx, "Walking on bumps, feeling every step", 116, 470, 60, TEXT, bold=True, alpha=a)
        tc = summary["terrain_cm"]
        steps = [f"1  Real ground contact on bumpy terrain ({tc['min']:.0f} to +{tc['max']:.0f} cm)",
                 "2  Piezoelectric soles: 2 × 32 taxels at 500 Hz",
                 "3  Head-mounted 3D LiDAR, MID-360 pattern, 200k points/s"]
        for i, s in enumerate(steps):
            text(ctx, s, 122, 560 + 44 * i, 26, DIM, alpha=ease((t - 0.5 - 0.25 * i) / 0.6))
        video.fade(min(1.0, (seconds - t) / 0.35))
        video.emit("title.png" if f == int(1.8 * FPS) else None)


def policy_source(summary) -> str:
    """"unitree" | "physics" | "imagination" | "mpc" -- "physics"/"imagination" read what
    walk_train.py/walk_imagine_ppo.py's config.json (source) says a ppo: policy was trained
    against; "mpc" is a walk_mpc.py MPCWalker (a model.npz path, not a training-run directory, so
    it has no config.json to read -- without an explicit check it would fall through to the
    "physics" default and misrepresent a not-trained-at-all online planner as the real-physics-
    trained PPO baseline it's meant to compare against). Without any of this, every non-unitree
    policy renders as the same generic "our PPO policy" text."""
    policy = summary["policy"]
    if policy == "unitree":
        return "unitree"
    if policy.startswith("mpc:"):
        return "mpc"
    run_dir = policy.split(":", 1)[1] if ":" in policy else policy
    cfg_path = os.path.join(run_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as fh:
            return json.load(fh).get("source", "physics")
    return "physics"


def policy_label(summary) -> str:
    source = policy_source(summary)
    if source == "unitree":
        return "pretrained walking policy"
    if source == "imagination":
        return "our world-model-trained PPO policy (piezo + LiDAR inputs)"
    if source == "mpc":
        return "our world-model MPC controller (no trained policy)"
    return "our PPO policy (piezo + LiDAR inputs)"


def section_walk(video, v_main, v_lid, ro: Rollout, summary, t_end=None):
    t_end = ro.T if t_end is None else min(t_end, ro.T)
    n = int(t_end * FPS)
    for f in range(n):
        t = f / FPS
        k = ro.k_at(t)
        q = ro.qpos[k]
        ctx = video.ctx
        video.clear()
        speed = np.linalg.norm(ro.qpos[min(k + 50, ro.n - 1), :2] - ro.qpos[max(k - 50, 0), :2]) / 0.2
        header(ctx, "CLOSED-LOOP WALKING  ·  REAL CONTACT", f"Unitree G1 on bumpy terrain, {policy_label(summary)}",
               right=f"t {t:4.1f} s   {speed:4.2f} m/s   {ro.dist[k]:5.1f} m")
        rgb = main_view(ctx, v_main, ro, t, k, q)
        paste_rgb(ctx, rgb, MAIN_X, MAIN_Y)
        view_label(ctx, MAIN_X, MAIN_Y, GT, "Chase view",
                   "LiDAR returns overlaid · sole taxels glow with piezo voltage")
        lidar_panel(ctx, v_lid, ro, t, k, q)
        sole_panel(ctx, SIDE_X, SOLE_Y, SIDE_W, SOLE_H, ro, k)
        charts(ctx, ro, t)
        video.fade(min(1.0, t / 0.35, (t_end - t) / 0.35))
        video.emit(f"walk_{f // FPS:02d}.png" if f in (int(6 * FPS), int(18 * FPS)) else None)


def pick_footstep(ro: Rollout, t_min=9.0):
    """A left touchdown on a bump (largest terrain height under the foot) after t_min."""
    cands = [t for t in ro.td_gt["L"] if t_min < t < ro.T - 1.0]
    return cands[len(cands) // 2] if cands else ro.T / 2


def section_slowmo(video, v_close, ro: Rollout, idx: wm.WalkIndex, model, slow=4.0, span=(-0.3, 0.7)):
    t_td = pick_footstep(ro)
    t0, t1 = t_td + span[0], t_td + span[1]
    n = int((t1 - t0) * slow * FPS)
    d = mujoco.MjData(model)
    d.qpos[:] = ro.qpos[ro.k_at(t_td)]
    mujoco.mj_kinematics(model, d)
    foot_at_td = d.xpos[idx.foot_bodies[0]].copy()
    for f in range(n):
        ts = t0 + f / (slow * FPS)
        k = ro.k_at(ts)
        q = ro.qpos[k]
        ctx = video.ctx
        video.clear()
        header(ctx, f"SLOW MOTION  ·  {slow:.0f}× SLOWER", "One footstep, felt by the piezo sole",
               right=f"t {ts:5.2f} s   ({(ts - t_td) * 1e3:+4.0f} ms from touchdown)")
        yaw = ro.yaw_s[k]
        v_close.set_camera(math.degrees(yaw) - 90, -12, 0.6, (foot_at_td[0], foot_at_td[1], foot_at_td[2]))
        rgb, depth = v_close.render(q, taxel_v=ro.v[k], taxel_scale=1.7)
        for P, age in ro.lidar_frames(ts, 2):
            rgb = v_close.splat(rgb, depth, P, height_colors(P), alpha=0.8, size=3)
        paste_rgb(ctx, rgb, MAIN_X, MAIN_Y)
        view_label(ctx, MAIN_X, MAIN_Y, GT, "Left foot close-up", "taxels drawn 1.7× · orange = loading, blue = unloading")
        sole_panel(ctx, SIDE_X, MAIN_Y, SIDE_W, MAIN_H, ro, k, big=True)
        charts(ctx, ro, ts, window=1.2)
        video.fade(min(1.0, f / (0.3 * FPS), (n - f) / (0.3 * FPS)))
        video.emit("slowmo.png" if f == int(n * 0.35) else None)


def section_results(video, summary, seconds=6.5):
    n = int(seconds * FPS)
    tdn = summary["touchdowns"]
    hm = summary["heightmap"]
    rows = [
        ("WALKING", GT, [(f"{summary['distance_m']:.1f} m", f"walked in {summary['seconds']:.0f} s over bumps of "
                          f"{summary['terrain_cm']['min']:.0f} to +{summary['terrain_cm']['max']:.0f} cm "
                          f"(90% within {summary['terrain_cm']['p5']:.0f} to +{summary['terrain_cm']['p95']:.0f} cm)"),
                         ("0 falls" if summary["fell_at"] is None else f"fell at {summary['fell_at']:.1f} s",
                          {"unitree": "Unitree's pretrained policy (blind: joints + IMU only) with a path follower",
                           "imagination": "our PPO policy, trained in a learned world model, with a path follower",
                           "physics": "our PPO policy on joints, IMU, piezo soles and the LiDAR height map, "
                                      "with a path follower",
                           "mpc": "our world-model MPC controller (no trained policy), with a path follower"
                           }[policy_source(summary)])]),
        ("PIEZO SOLES", TGT, [(f"{tdn['detected']}/{tdn['gt']}", f"touchdowns found from piezo alone "
                               f"({tdn['false']} false), in the same 2 ms sample as the true contact"),
                              (f"{summary['piezo_load_rel_err_median'] * 100:.1f}%",
                               "median error of foot load rebuilt from piezo voltages (stance)")]),
        ("3D LIDAR", IM, [(f"{summary['lidar']['returns_per_frame'] / 1000:.1f}k", f"returns per 10 Hz frame "
                           f"(of {summary['lidar']['rays_per_frame'] / 1000:.0f}k rays)"),
                          (f"{hm['err_cm_median']:.1f} cm", f"median height-map error vs true terrain "
                           f"({hm['coverage'] * 100:.0f}% of cells mapped)")]),
    ]
    for f in range(n):
        t = f / FPS
        ctx = video.ctx
        video.clear()
        header(ctx, "RESULTS", "Real contact, sensed two ways")
        for i, (title, col, items) in enumerate(rows):
            a = ease((t - 0.2 - 0.35 * i) / 0.7)
            y = 180 + i * 250
            text(ctx, title, 110, y, 18, col, bold=True, alpha=a)
            for j, (big, small) in enumerate(items):
                yy = y + 52 + j * 80
                big_w = text(ctx, big, 110, yy + 22, 38, TEXT, font=MONO, bold=True, alpha=a)
                text(ctx, small, max(400, 110 + big_w + 30), yy + 14, 22, DIM, alpha=a)
        if summary["policy"] == "unitree":
            text(ctx, "Next: our own PPO policy that uses the piezo taxels and the LiDAR height map, "
                      "training on GPU (Amarel).", 110, 1010, 20, TEXT, alpha=ease((t - 1.8) / 0.8))
        video.fade(min(1.0, t / 0.35, (seconds - t) / 0.5))
        video.emit("results.png" if f == int(seconds * 0.7 * FPS) else None)


class CappedVideo(Video):
    """humanoid_video.Video with a bitrate cap so the file stays small on high-motion scenes."""

    def __init__(self, out_path, preview_dir=None, maxrate="3M"):
        super().__init__(None, preview_dir)          # parent starts no ffmpeg when out_path is None
        if out_path:
            self.ff = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
                 "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                 "-crf", "26", "-maxrate", maxrate, "-bufsize", "6M", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", out_path], stdin=subprocess.PIPE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout", default=os.path.join(RESULTS, "rollout.npz"))
    ap.add_argument("--out", default=None, help="default depends on the rollout's policy source -- "
                    "g1_walk_bumpy.mp4 (real-physics baseline) or g1_walk_imagined.mp4 (world-model "
                    "policy), so an imagined-policy rollout never silently overwrites the baseline video")
    ap.add_argument("--preview-dir", default=None)
    ap.add_argument("--only", default=None, help="comma list: title,walk,slowmo,results")
    ap.add_argument("--walk-seconds", type=float, default=None)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    ro = Rollout(args.rollout)
    summary = json.load(open(args.rollout.replace(".npz", ".json")))
    if args.out is None:
        default_name = {"imagination": "g1_walk_imagined.mp4",
                        "mpc": "g1_walk_mpc.mp4"}.get(policy_source(summary), "g1_walk_bumpy.mp4")
        args.out = os.path.join(wm.HERE, default_name)
    terr = wm.course_terrain(amp=ro.amp, seed=ro.seed)
    _, model, idx, _ = wm.build(terr, seed=ro.seed, studio=True)
    if args.preview_dir:
        os.makedirs(args.preview_dir, exist_ok=True)
    video = CappedVideo(None if args.no_video else args.out, args.preview_dir)
    only = set(args.only.split(",")) if args.only else {"title", "walk", "slowmo", "results"}
    t0 = time.time()
    if "title" in only:
        section_title(video, WalkView(model, idx, W, H), ro, summary)
        print(f"title done ({video.frames} frames, {time.time() - t0:.0f}s)", flush=True)
    if "walk" in only:
        section_walk(video, WalkView(model, idx, MAIN_W, MAIN_H),
                     WalkView(model, idx, SIDE_W, LID_H, groups=(0, 0, 1, 0, 0, 0)), ro, summary, args.walk_seconds)
        print(f"walk done ({video.frames} frames, {time.time() - t0:.0f}s)", flush=True)
    if "slowmo" in only:
        section_slowmo(video, WalkView(model, idx, MAIN_W, MAIN_H), ro, idx, model)
        print(f"slow-mo done ({video.frames} frames, {time.time() - t0:.0f}s)", flush=True)
    if "results" in only:
        section_results(video, summary)
    video.close()
    print(f"video: {video.frames} frames ({video.frames / FPS:.1f} s) in {time.time() - t0:.0f}s -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
