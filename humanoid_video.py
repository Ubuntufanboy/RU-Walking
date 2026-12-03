#!/usr/bin/env python3
"""Render the humanoid IMU world-model video (1920x1080 @ 50 fps).

Sections: title -> entropy-seeking babbling -> world model card ->
target-IMU control (imagined vs ground truth, side by side) -> results card.
MuJoCo renders the robot views; overlays are drawn with cairo; frames are piped
to ffmpeg as raw BGRA.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time

import cairo
import mujoco
import numpy as np

from humanoid_env import (DT_CTRL, IMUS, N_IMU, G1GantryEnv, imu_errors_deg, r6_to_mat)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_humanoid")

W, H = 1920, 1080
FPS = 50
MARGIN = 16
HEADER_H = 76
VIEW_Y = HEADER_H
VIEW_H = 640
VIEW_W = (W - 2 * MARGIN - 12) // 2
BAND_Y = VIEW_Y + VIEW_H + 12
BAND_H = H - BAND_Y - MARGIN

SANS = "Noto Sans"
MONO = "JetBrains Mono"

BG = (0.035, 0.04, 0.055)
PANEL = (0.07, 0.078, 0.1)
LINE = (0.16, 0.17, 0.21)
TEXT = (0.93, 0.94, 0.96)
DIM = (0.56, 0.59, 0.65)
GT = (0.24, 0.86, 0.96)            # ground truth (cyan)
IM = (0.8, 0.5, 1.0)               # imagined by the world model (violet)
TGT = (1.0, 0.77, 0.26)            # target (gold)
GOOD = (0.38, 0.9, 0.56)
WARN = (1.0, 0.72, 0.3)
BAD = (1.0, 0.42, 0.42)

LIMB_GROUPS = [("LEFT LEG", [0, 1, 2]), ("RIGHT LEG", [3, 4, 5]),
               ("LEFT ARM", [6, 7]), ("RIGHT ARM", [8, 9])]
SHORT = ["thigh", "shank", "foot", "thigh", "shank", "foot",
         "upper arm", "forearm", "upper arm", "forearm"]


# ============================================================ cairo helpers
def rgba(c, a=1.0):
    return (*c, a)


def rrect(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def circle(ctx, x, y, r):
    ctx.new_sub_path()
    ctx.arc(x, y, r, 0, 2 * math.pi)


def text(ctx, s, x, y, size, color, font=SANS, bold=False, align="left", alpha=1.0):
    ctx.select_font_face(font, cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    ext = ctx.text_extents(s)
    if align == "center":
        x -= ext.x_advance / 2
    elif align == "right":
        x -= ext.x_advance
    ctx.move_to(x, y)
    ctx.set_source_rgba(*rgba(color, alpha))
    ctx.show_text(s)
    return ext.x_advance


def paste_rgb(ctx, rgb: np.ndarray, x, y, radius=10, alpha=1.0):
    h, w, _ = rgb.shape
    buf = np.empty((h, w, 4), np.uint8)
    buf[..., 0] = rgb[..., 2]
    buf[..., 1] = rgb[..., 1]
    buf[..., 2] = rgb[..., 0]
    buf[..., 3] = 255
    surf = cairo.ImageSurface.create_for_data(memoryview(buf), cairo.FORMAT_ARGB32, w, h, w * 4)
    ctx.save()
    rrect(ctx, x, y, w, h, radius)
    ctx.clip()
    ctx.set_source_surface(surf, x, y)
    ctx.paint_with_alpha(alpha)
    ctx.restore()


def err_color(e):
    return GOOD if e < 6 else (WARN if e < 15 else BAD)


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


# ============================================================ scene renderer
class SceneRenderer:
    def __init__(self, env: G1GantryEnv, width: int, height: int):
        self.m = env.model
        self.r = mujoco.Renderer(self.m, height, width)
        self.d = mujoco.MjData(self.m)
        self.dg = mujoco.MjData(self.m)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.opt.sitegroup[:] = [0, 1, 0, 0, 0, 0]
        self.gopt = mujoco.MjvOption()
        self.gopt.geomgroup[:] = [0, 0, 1, 0, 0, 0]
        self.gopt.sitegroup[:] = [0, 0, 0, 0, 0, 0]
        self.pert = mujoco.MjvPerturb()
        pelvis = self.m.body("pelvis").id
        self.robot_geom = self.m.geom_bodyid >= pelvis
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    def set_camera(self, azimuth, elevation=-8.0, distance=2.75, lookat=(0.0, 0.0, 0.95)):
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, distance
        self.cam.lookat[:] = lookat

    def render(self, q, ghost_q=None, tint=None, ghost_alpha=0.3):
        self.d.qpos[:] = q
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, self.cam, self.opt)
        scn = self.r.scene
        if tint is not None:
            for i in range(scn.ngeom):
                g = scn.geoms[i]
                if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and self.robot_geom[g.objid]:
                    g.rgba[:] = tint
                    g.emission = 0.35
                    g.specular = 0.6
        if ghost_q is not None:
            self.dg.qpos[:] = ghost_q
            mujoco.mj_kinematics(self.m, self.dg)
            n0 = scn.ngeom
            mujoco.mjv_addGeoms(self.m, self.dg, self.gopt, self.pert,
                                mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
            for i in range(n0, scn.ngeom):
                g = scn.geoms[i]
                g.rgba[:] = (*TGT, ghost_alpha)
                g.emission = 0.25
                g.specular = 0.0
        return self.r.render()


# ============================================================ IMU dials
class DialBand:
    """10 IMU dials: where each limb segment points (center = straight down)."""

    def __init__(self, env: G1GantryEnv, x0, y0, width):
        self.axis = env.axis_local
        self.x0, self.y0 = x0, y0
        self.R = 50
        gap_group = 30
        slot = (width - gap_group * 3) / N_IMU
        self.centers = []
        x = x0
        for _, idx in LIMB_GROUPS:
            for _ in idx:
                self.centers.append((x + slot / 2, y0 + 92))
                x += slot
            x += gap_group
        self.slot = slot
        self.trails = {k: [[] for _ in range(N_IMU)] for k in ("gt", "im")}

    def directions(self, s: np.ndarray) -> np.ndarray:
        R = r6_to_mat(np.asarray(s).reshape(N_IMU, 9)[:, :6])
        return np.einsum("nij,nj->ni", R, self.axis)

    def project(self, i, d):
        cx, cy = self.centers[i]
        theta = math.acos(max(-1.0, min(1.0, -d[2])))
        hn = math.hypot(d[0], d[1])
        r = self.R * theta / math.pi
        if hn < 1e-6:
            return cx, cy
        return cx - r * d[1] / hn, cy - r * d[0] / hn

    @staticmethod
    def pitch_roll(d):
        return (math.degrees(math.atan2(d[0], -d[2])), math.degrees(math.atan2(d[1], -d[2])))

    def draw_static(self, ctx):
        for gname, idx in LIMB_GROUPS:
            xs = [self.centers[i][0] for i in idx]
            xm = (min(xs) + max(xs)) / 2
            text(ctx, gname, xm, self.y0 + 22, 14, DIM, bold=True, align="center")
            ctx.set_source_rgba(*rgba(LINE))
            ctx.set_line_width(1)
            ctx.move_to(min(xs) - self.slot / 2 + 8, self.y0 + 30)
            ctx.line_to(max(xs) + self.slot / 2 - 8, self.y0 + 30)
            ctx.stroke()
        for i, (cx, cy) in enumerate(self.centers):
            ctx.set_source_rgba(*rgba(PANEL))
            circle(ctx, cx, cy, self.R)
            ctx.fill()
            for frac, a in ((0.25, 0.35), (0.5, 0.7), (0.75, 0.35), (1.0, 0.9)):
                ctx.set_source_rgba(*rgba(LINE, a))
                ctx.set_line_width(1.2 if frac in (0.5, 1.0) else 0.8)
                circle(ctx, cx, cy, self.R * frac)
                ctx.stroke()
            ctx.set_source_rgba(*rgba(LINE, 0.6))
            ctx.move_to(cx - self.R, cy)
            ctx.line_to(cx + self.R, cy)
            ctx.move_to(cx, cy - self.R)
            ctx.line_to(cx, cy + self.R)
            ctx.stroke()
            text(ctx, "F", cx, cy - self.R - 4, 9, DIM, font=MONO, align="center")
            text(ctx, SHORT[i], cx, cy + self.R + 20, 13, TEXT, align="center")

    def draw(self, ctx, s_gt, s_im=None, target=None, pulses=None, show_values=True):
        d_gt = self.directions(s_gt)
        d_im = self.directions(s_im) if s_im is not None else None
        d_tg = self.directions(target) if target is not None else None
        err = imu_errors_deg(s_gt, target) if target is not None else None
        for i in range(N_IMU):
            cx, cy = self.centers[i]
            if pulses is not None and pulses[i] > 0:
                p = pulses[i]
                ctx.set_source_rgba(*rgba(TGT, 0.8 * p))
                ctx.set_line_width(2.5)
                circle(ctx, cx, cy, self.R + 2 + 8 * (1 - p))
                ctx.stroke()
            for key, d, col in (("gt", d_gt, GT), ("im", d_im, IM)):
                if d is None:
                    self.trails[key][i].clear()
                    continue
                tr = self.trails[key][i]
                tr.append(self.project(i, d[i]))
                del tr[:-18]
                for k in range(1, len(tr)):
                    ctx.set_source_rgba(*rgba(col, 0.5 * k / len(tr)))
                    ctx.set_line_width(2.0)
                    ctx.move_to(*tr[k - 1])
                    ctx.line_to(*tr[k])
                    ctx.stroke()
            if d_tg is not None:
                tx, ty = self.project(i, d_tg[i])
                ctx.set_source_rgba(*rgba(TGT))
                ctx.set_line_width(2.2)
                circle(ctx, tx, ty, 9)
                ctx.stroke()
                ctx.move_to(tx - 13, ty)
                ctx.line_to(tx - 5, ty)
                ctx.move_to(tx + 5, ty)
                ctx.line_to(tx + 13, ty)
                ctx.move_to(tx, ty - 13)
                ctx.line_to(tx, ty - 5)
                ctx.move_to(tx, ty + 5)
                ctx.line_to(tx, ty + 13)
                ctx.stroke()
            if d_im is not None:
                x, y = self.project(i, d_im[i])
                ctx.set_source_rgba(*rgba(IM))
                ctx.set_line_width(2.2)
                circle(ctx, x, y, 5.5)
                ctx.stroke()
            x, y = self.project(i, d_gt[i])
            ctx.set_source_rgba(*rgba(GT))
            circle(ctx, x, y, 5)
            ctx.fill()
            if show_values:
                ty0 = cy + self.R + 40
                if d_tg is not None:
                    p, r = self.pitch_roll(d_tg[i])
                    text(ctx, f"P{p:+4.0f} R{r:+4.0f}", cx, ty0, 12, TGT, font=MONO, align="center")
                    text(ctx, f"{err[i]:4.1f}°", cx, ty0 + 18, 13, err_color(err[i]), font=MONO,
                         bold=True, align="center")
                else:
                    p, r = self.pitch_roll(d_gt[i])
                    text(ctx, f"P{p:+4.0f} R{r:+4.0f}", cx, ty0, 12, GT, font=MONO, align="center")


def line_chart(ctx, x, y, w, h, series, t_now, window, y_max, title, vlines=(), y_label="deg",
               x_labels=None, y_min=0.0):
    """series: list of (t array, v array, color, width, dash)."""
    ctx.set_source_rgba(*rgba(PANEL))
    rrect(ctx, x, y, w, h, 10)
    ctx.fill()
    text(ctx, title, x + 16, y + 26, 14, DIM, bold=True)
    px, py, pw, ph = x + 46, y + 44, w - 62, h - 72
    t0 = t_now - window
    span = y_max - y_min
    for frac in (0.0, 0.5, 1.0):
        yy = py + ph * (1 - frac)
        ctx.set_source_rgba(*rgba(LINE, 0.8))
        ctx.set_line_width(1)
        ctx.move_to(px, yy)
        ctx.line_to(px + pw, yy)
        ctx.stroke()
        val = y_min + span * frac
        text(ctx, f"{val:.0f}" if span >= 10 else f"{val:.2f}", px - 8, yy + 4, 11, DIM,
             font=MONO, align="right")
    if y_label:
        text(ctx, y_label, x + w - 16, y + 26, 12, DIM, font=MONO, align="right")
    for tv in vlines:
        if t0 <= tv <= t_now:
            xx = px + pw * (tv - t0) / window
            ctx.set_source_rgba(*rgba(TGT, 0.35))
            ctx.set_dash([4, 4])
            ctx.move_to(xx, py)
            ctx.line_to(xx, py + ph)
            ctx.stroke()
            ctx.set_dash([])
    ctx.save()
    ctx.rectangle(px, py - 2, pw, ph + 4)
    ctx.clip()
    for ts, vs, col, lw, dash in series:
        sel = (ts >= t0) & (ts <= t_now)
        if sel.sum() < 2:
            continue
        ctx.set_source_rgba(*rgba(col))
        ctx.set_line_width(lw)
        ctx.set_dash(dash or [])
        first = True
        for tv, vv in zip(ts[sel], vs[sel]):
            xx = px + pw * (tv - t0) / window
            yy = py + ph * (1 - (min(max(vv, y_min), y_max + 0.02 * span) - y_min) / span)
            if first:
                ctx.move_to(xx, yy)
                first = False
            else:
                ctx.line_to(xx, yy)
        ctx.stroke()
        ctx.set_dash([])
    ctx.restore()
    left_lab, right_lab = x_labels or (f"-{window:.0f} s", "now")
    text(ctx, left_lab, px, py + ph + 18, 11, DIM, font=MONO)
    text(ctx, right_lab, px + pw, py + ph + 18, 11, DIM, font=MONO, align="right")


# ============================================================ video sections
class Video:
    def __init__(self, out_path: str, preview_dir: str | None = None):
        self.surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        self.ctx = cairo.Context(self.surface)
        self.ctx.set_antialias(cairo.ANTIALIAS_BEST)
        self.frames = 0
        self.preview_dir = preview_dir
        self.ff = None
        if out_path:
            self.ff = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
                 "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                 "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path],
                stdin=subprocess.PIPE)

    def clear(self):
        self.ctx.set_source_rgb(*BG)
        self.ctx.paint()

    def fade(self, alpha):
        if alpha < 1.0:
            self.ctx.set_source_rgba(*BG, 1.0 - alpha)
            self.ctx.paint()

    def emit(self, preview_name: str | None = None):
        self.surface.flush()
        if self.ff is not None:
            self.ff.stdin.write(bytes(self.surface.get_data()))
        if preview_name and self.preview_dir:
            self.surface.write_to_png(os.path.join(self.preview_dir, preview_name))
        self.frames += 1

    def close(self):
        if self.ff is not None:
            self.ff.stdin.close()
            self.ff.wait()


def header(ctx, phase, title, right=None, right_color=DIM):
    text(ctx, phase, MARGIN + 4, 30, 14, TGT, bold=True)
    text(ctx, title, MARGIN + 4, 62, 26, TEXT, bold=True)
    if right:
        text(ctx, right, W - MARGIN - 4, 62, 20, right_color, font=MONO, align="right")


def view_label(ctx, x, y, dot, title, sub):
    ctx.set_source_rgba(0, 0, 0, 0.45)
    rrect(ctx, x + 14, y + 14, 16 + max(len(title) * 11.5, len(sub) * 7.4) + 28, 54, 8)
    ctx.fill()
    ctx.set_source_rgba(*rgba(dot))
    circle(ctx, x + 32, y + 35, 6)
    ctx.fill()
    text(ctx, title, x + 46, y + 41, 18, TEXT, bold=True)
    text(ctx, sub, x + 32, y + 60, 12, DIM)


def camera_azimuth(t):
    return 180.0 + 32.0 * math.sin(2 * math.pi * t / 26.0) - 12.0


def section_title(video, sr_full, env, seconds=3.4):
    n = int(seconds * FPS)
    q = env.home_q()
    for f in range(n):
        t = f / FPS
        ctx = video.ctx
        video.clear()
        az = 150 + 25 * t / seconds
        side = np.array([math.sin(math.radians(az)), -math.cos(math.radians(az)), 0.0])
        sr_full.set_camera(az, elevation=-6, distance=2.9, lookat=tuple(np.array([0, 0, 0.92]) - 0.62 * side))
        img = sr_full.render(q)
        paste_rgb(ctx, img, 0, 0, radius=0, alpha=0.95)
        grad = cairo.LinearGradient(0, 0, W, 0)
        grad.add_color_stop_rgba(0.0, *BG, 0.96)
        grad.add_color_stop_rgba(0.45, *BG, 0.7)
        grad.add_color_stop_rgba(0.75, *BG, 0.0)
        ctx.set_source(grad)
        ctx.paint()
        a = ease(t / 0.8)
        text(ctx, "UNITREE G1  ·  SIMULATION EXPERIMENT", 120, 380, 20, TGT, bold=True, alpha=a)
        text(ctx, "A body learned from its IMUs", 116, 470, 64, TEXT, bold=True, alpha=a)
        steps = ["1  Entropy-seeking motor babbling",
                 "2  World model over 10 limb IMUs",
                 "3  Dial in target IMU values, watch it get there"]
        for k, s in enumerate(steps):
            text(ctx, s, 122, 560 + 44 * k, 26, DIM, alpha=ease((t - 0.5 - 0.25 * k) / 0.6))
        video.fade(min(1.0, (seconds - t) / 0.35))
        video.emit("title.png" if f == int(1.8 * FPS) else None)


def section_babble(video, sr_wide, env, explore, clips, rows_per_clip):
    S, Q, ENT = explore["states"], explore["qpos"], explore["plan_entropy"]
    n_warm = int(explore["n_warmup"])
    band = DialBand(env, MARGIN + 20, BAND_Y, 1250)
    t_ent = np.arange(len(ENT)) * DT_CTRL
    ent_valid = ~np.isnan(ENT)
    # smoothed entropy curve over the whole run (1 s bins)
    bins = 25
    n_b = len(ENT) // bins
    ent_s = np.array([np.nanmean(ENT[k * bins:(k + 1) * bins]) if ent_valid[k * bins:(k + 1) * bins].any()
                      else np.nan for k in range(n_b)])
    t_s = (np.arange(n_b) + 0.5) * bins * DT_CTRL
    ent_lo = math.floor(np.nanmin(ent_s) * 4) / 4
    ent_hi = math.ceil(np.nanmax(ent_s) * 4) / 4
    total = len(S) * DT_CTRL
    frame = 0
    for ci, start in enumerate(clips):
        for k in range(rows_per_clip):
            row = start + k
            t_sim = row * DT_CTRL
            ctx = video.ctx
            video.clear()
            header(ctx, "PHASE 1  ·  DATA", "Entropy-seeking motor babbling",
                   f"sim {int(t_sim // 60):02d}:{t_sim % 60:04.1f} / {int(total // 60)}:00   ×2 speed")
            sr_wide.set_camera(camera_azimuth(frame / FPS) + 10, elevation=-7, distance=2.55,
                               lookat=(0, 0, 0.92))
            img = sr_wide.render(Q[row])
            paste_rgb(ctx, img, MARGIN, VIEW_Y)
            view_label(ctx, MARGIN, VIEW_Y, GT, "Ground truth · babbling",
                       "planner picks joint targets where the 5-model ensemble's predicted IMU entropy is highest")
            # counter chips
            chip_x = W - MARGIN - 330
            ctx.set_source_rgba(0, 0, 0, 0.45)
            rrect(ctx, chip_x, VIEW_Y + 14, 316, 88, 8)
            ctx.fill()
            text(ctx, f"{row + 1:,}", chip_x + 18, VIEW_Y + 56, 30, TEXT, font=MONO, bold=True)
            dial_legend(ctx, MARGIN + 24, H - MARGIN - 10, with_targets=False)
            text(ctx, "IMU transitions collected", chip_x + 18, VIEW_Y + 84, 13, DIM)
            if row < n_warm:
                text(ctx, "warm-up: random babbling", chip_x + 18, VIEW_Y + 124, 13, WARN)
            ctx_band_bg(ctx)
            band.draw_static(ctx)
            band.draw(ctx, S[row], show_values=True)
            line_chart(ctx, 1320, BAND_Y, W - MARGIN - 1320, BAND_H,
                       [(t_s, ent_s, IM, 2.2, None)],
                       t_now=t_sim, window=total, y_max=ent_hi, y_min=ent_lo,
                       title="ENTROPY OF THE CHOSEN PLAN  (nats per IMU dim)", y_label="",
                       x_labels=("0:00", f"{int(total // 60)}:00"))
            cx = 1320 + 46 + (W - MARGIN - 1320 - 62) * t_sim / total
            ctx.set_source_rgba(*rgba(TEXT, 0.7))
            ctx.set_line_width(1.5)
            ctx.move_to(cx, BAND_Y + 44)
            ctx.line_to(cx, BAND_Y + BAND_H - 28)
            ctx.stroke()
            a = min(1.0, k / 12.0, (rows_per_clip - k) / 12.0)
            video.fade(a)
            video.emit(f"babble_{ci}.png" if k == rows_per_clip // 2 else None)
            frame += 1
        band.trails = {kk: [[] for _ in range(N_IMU)] for kk in ("gt", "im")}


def ctx_band_bg(ctx):
    ctx.set_source_rgba(*rgba(PANEL, 0.55))
    rrect(ctx, MARGIN, BAND_Y, 1296, BAND_H, 10)
    ctx.fill()


def section_worldmodel(video, wm_metrics, n_train, seconds=4.6):
    n = int(seconds * FPS)
    final = wm_metrics["stage2"] if "stage2" in wm_metrics else wm_metrics["stage1"]
    curve_b = np.array(final["babble"]["curve_mean_deg"])
    curve_p = np.array(final["poses"]["curve_mean_deg"])
    t_c = (np.arange(len(curve_b)) + 1) * DT_CTRL
    hz = wm_metrics["horizons"]
    for f in range(n):
        t = f / FPS
        ctx = video.ctx
        video.clear()
        header(ctx, "PHASE 2  ·  MODEL", "A world model that lives in IMU space")
        a = ease(t / 0.6)
        # diagram
        y = 250
        boxes = [("10 limb IMUs", "orientation + gyro  ·  90-D", GT),
                 ("20 joint commands", "PD servo targets", TGT),
                 (f"{wm_metrics['K']} × MLP ensemble", f"{wm_metrics['depth']}×{wm_metrics['hidden']} · Δ-state · SO(3) projected", IM),
                 ("next IMU readings", "40 ms ahead, rolled out open-loop", GT)]
        xs = [110, 110, 640, 1170]
        ys = [y - 70, y + 70, y, y]
        for k, ((t1, t2, col), bx, by) in enumerate(zip(boxes, xs, ys)):
            ak = ease((t - 0.2 * k) / 0.5)
            ctx.set_source_rgba(*rgba(PANEL, ak))
            rrect(ctx, bx, by - 50, 400, 100, 12)
            ctx.fill()
            ctx.set_source_rgba(*rgba(col, ak))
            ctx.set_line_width(2)
            rrect(ctx, bx, by - 50, 400, 100, 12)
            ctx.stroke()
            text(ctx, t1, bx + 24, by - 6, 26, TEXT, bold=True, alpha=ak)
            text(ctx, t2, bx + 24, by + 26, 16, DIM, alpha=ak)
        ctx.set_source_rgba(*rgba(DIM, a))
        ctx.set_line_width(2)
        for sy in (y - 70, y + 70):
            ctx.move_to(515, sy)
            ctx.line_to(632, y)
        ctx.move_to(1045, y)
        ctx.line_to(1162, y)
        ctx.stroke()
        text(ctx, "No joint angles, no kinematics, no simulator access: only what the IMUs report.",
             110, 420, 22, TEXT, alpha=ease((t - 0.8) / 0.6))
        text(ctx, f"Trained on {n_train:,} babbling transitions ({n_train * DT_CTRL / 60:.0f} min, first minute random warm-up).",
             110, 456, 22, DIM, alpha=ease((t - 1.0) / 0.6))
        # chart: open-loop error vs horizon on held-out data
        reveal = ease((t - 1.0) / 2.0)
        m = max(2, int(len(t_c) * reveal))
        line_chart(video.ctx, 110, 520, 1060, 470,
                   [(t_c[:m], curve_p[:m], TGT, 3, None), (t_c[:m], curve_b[:m], GT, 3, None)],
                   t_now=t_c[-1], window=t_c[-1], y_max=max(10.0, math.ceil(max(curve_p.max(), curve_b.max()) / 5) * 5),
                   title="HELD-OUT OPEN-LOOP IMU ERROR vs HORIZON  (imagined vs ground truth)",
                   x_labels=("0 s", f"{t_c[-1]:.0f} s ahead"))
        text(ctx, "held-out random poses", 1210, 600, 18, TGT, bold=True, alpha=reveal)
        text(ctx, "held-out random babbling", 1210, 632, 18, GT, bold=True, alpha=reveal)
        for k, h in enumerate(hz):
            if h in (1, 25, 100):
                yy = 700 + 36 * [1, 25, 100].index(h)
                text(ctx, f"{h * DT_CTRL:>4.2f} s ahead", 1210, yy, 17, DIM, font=MONO, alpha=reveal)
                text(ctx, f"{final['poses']['mean_err_deg'][k]:5.1f}°", 1420, yy, 17, TGT, font=MONO, bold=True, alpha=reveal)
                text(ctx, f"{final['babble']['mean_err_deg'][k]:5.1f}°", 1530, yy, 17, GT, font=MONO, bold=True, alpha=reveal)
        video.fade(min(1.0, t / 0.3, (seconds - t) / 0.3))
        video.emit("wm_card.png" if f == int(seconds * 0.8 * FPS) else None)


def build_demo_frames(demo, env):
    """Per-frame (50 fps) real/imagined/ghost poses and IMU states from the 25 Hz log."""
    n = len(demo["t"])
    lead, seg_steps = int(demo["lead"]), int(demo["seg_steps"])
    seg = demo["seg"]
    anchor = np.zeros(n, bool)
    anchor[lead::seg_steps] = True
    frames = []
    ghost = demo["q_ghost"][0].copy()
    scratch = mujoco.MjData(env.model)
    for i in range(n):
        for half in (0, 1):
            if half == 0:
                q_real = demo["q_real"][i]
                if anchor[i] or i == 0:
                    q_im, s_im = demo["q_real"][i], demo["s_real"][i]
                else:
                    q_im, s_im = demo["q_imag"][i - 1], demo["s_imag"][i - 1]
            else:
                q_real = demo["q_real_mid"][i]
                prev_q = demo["q_real"][i] if (anchor[i] or i == 0) else demo["q_imag"][i - 1]
                prev_s = demo["s_real"][i] if (anchor[i] or i == 0) else demo["s_imag"][i - 1]
                q_im = 0.5 * (prev_q + demo["q_imag"][i])
                s_im = 0.5 * (prev_s + demo["s_imag"][i])
            ghost = ghost + (demo["q_ghost"][i] - ghost) * 0.28
            frames.append({
                "i": i, "t": (i + 0.5 * half) * DT_CTRL, "seg": int(seg[i]),
                "q_real": q_real, "q_im": q_im, "s_im": s_im,
                "s_real": env.imu_from_q(q_real, scratch),
                "ghost": ghost.copy(), "target": demo["target"][i],
            })
    return frames


def section_demo(video, sr_view, env, demo, max_frames=None):
    frames = build_demo_frames(demo, env)
    if max_frames:
        frames = frames[:max_frames]
    names = [str(x) for x in demo["names"]]
    lead, seg_steps = int(demo["lead"]), int(demo["seg_steps"])
    limb_set = demo["limb_set"]
    band = DialBand(env, MARGIN + 20, BAND_Y, 1250)
    # error series at control rate (aligned with the real state after each step)
    t_ctrl = (np.arange(len(demo["t"])) + 1) * DT_CTRL
    e_gt = imu_errors_deg(demo["s_real_next"], demo["target"]).mean(1)
    e_wm = imu_errors_deg(demo["s_imag"], demo["s_real_next"]).mean(1)
    seg_starts = [lead * DT_CTRL + k * seg_steps * DT_CTRL for k in range(len(names))]
    pulse_t = np.full(N_IMU, -10.0)
    prev_set = np.zeros(4, bool)
    limb_imus = [idx for _, idx in LIMB_GROUPS]
    for fi, fr in enumerate(frames):
        i, t = fr["i"], fr["t"]
        ctx = video.ctx
        video.clear()
        seg = fr["seg"]
        k_in = (i - lead) % seg_steps if seg >= 0 else 0
        now_set = limb_set[i] if seg >= 0 else np.zeros(4, bool)
        if seg >= 0 and k_in == 0:
            prev_set[:] = False
        for li in range(4):
            if now_set[li] and not prev_set[li]:
                pulse_t[limb_imus[li]] = t
        prev_set[:] = now_set
        pulses = np.clip(1.0 - (t - pulse_t) / 0.6, 0.0, 1.0)

        title = "Hanging still, waiting for targets" if seg < 0 else f"Target {seg + 1}/{len(names)}  ·  {names[seg]}"
        header(ctx, "PHASE 3  ·  CONTROL", title, f"t = {t:5.2f} s")
        # limb chips: which limbs have received their new target IMU values
        chip_labels = ["L LEG", "R LEG", "L ARM", "R ARM"]
        cx0 = 1030
        text(ctx, "TARGET IMU VALUES SET", cx0 - 14, 56, 13, DIM, bold=True, align="right")
        for li, lab in enumerate(chip_labels):
            on = seg >= 0 and now_set[li]
            x = cx0 + li * 104
            ctx.set_source_rgba(*rgba(TGT if on else PANEL, 0.9 if on else 1.0))
            rrect(ctx, x, 34, 92, 30, 15)
            ctx.fill()
            text(ctx, lab, x + 46, 54, 14, BG if on else DIM, bold=True, align="center")

        az = camera_azimuth(t)
        sr_view.set_camera(az)
        img_im = sr_view.render(fr["q_im"], ghost_q=fr["ghost"], tint=(0.62, 0.42, 0.95, 1.0),
                                ghost_alpha=0.15)
        img_gt = sr_view.render(fr["q_real"], ghost_q=fr["ghost"], ghost_alpha=0.15)
        xl, xr = MARGIN, MARGIN + VIEW_W + 12
        paste_rgb(ctx, img_im, xl, VIEW_Y)
        paste_rgb(ctx, img_gt, xr, VIEW_Y)
        view_label(ctx, xl, VIEW_Y, IM, "IMAGINED",
                   "world model rolls out the same commands open-loop from target onset")
        view_label(ctx, xr, VIEW_Y, GT, "GROUND TRUTH", "MuJoCo physics driven by the IMU-space MPC")
        # legend + live numbers
        e_gt_now = float(imu_errors_deg(fr["s_real"], fr["target"]).mean())
        e_wm_now = float(imu_errors_deg(fr["s_im"], fr["s_real"]).mean())
        for x, label, val, col in ((xl, "imagined vs ground truth", e_wm_now, IM),
                                   (xr, "ground truth vs target", e_gt_now, GT)):
            ctx.set_source_rgba(0, 0, 0, 0.45)
            rrect(ctx, x + VIEW_W - 250, VIEW_Y + 14, 236, 70, 8)
            ctx.fill()
            text(ctx, f"{val:5.1f}°", x + VIEW_W - 30, VIEW_Y + 54, 30, err_color(val), font=MONO,
                 bold=True, align="right")
            text(ctx, "mean IMU " + label, x + VIEW_W - 30, VIEW_Y + 74, 12, DIM, align="right")
            ctx.set_source_rgba(0, 0, 0, 0.45)
            rrect(ctx, x + 14, VIEW_Y + VIEW_H - 46, 290, 32, 8)
            ctx.fill()
            ctx.set_source_rgba(*rgba(TGT, 0.8))
            rrect(ctx, x + 26, VIEW_Y + VIEW_H - 37, 26, 14, 3)
            ctx.fill()
            text(ctx, "target pose implied by target IMUs", x + 62, VIEW_Y + VIEW_H - 25, 13, TEXT)

        ctx_band_bg(ctx)
        band.draw_static(ctx)
        band.draw(ctx, fr["s_real"], s_im=fr["s_im"], target=fr["target"], pulses=pulses)
        sel = t_ctrl <= t + 1e-9
        line_chart(ctx, 1320, BAND_Y, W - MARGIN - 1320, BAND_H - 40,
                   [(t_ctrl[sel], e_gt[sel], GT, 2.4, None), (t_ctrl[sel], e_wm[sel], IM, 2.0, None)],
                   t_now=t, window=10.0, y_max=60.0, title="MEAN IMU ERROR", vlines=seg_starts)
        lx = 1340
        ly = BAND_Y + BAND_H - 14
        for lab, col in (("ground truth vs target", GT), ("imagined vs ground truth", IM),
                         ("new target", TGT)):
            ctx.set_source_rgba(*rgba(col))
            ctx.rectangle(lx, ly - 9, 18, 4)
            ctx.fill()
            lx += 26 + text(ctx, lab, lx + 24, ly - 3, 13, DIM) + 24
        dial_legend(ctx, MARGIN + 24, H - MARGIN - 10)
        a = min(1.0, fi / 15.0, (len(frames) - fi) / 15.0)
        video.fade(a)
        video.emit(f"demo_{fi:05d}.png" if fi in (60, 400, 900, 1500) else None)


def dial_legend(ctx, x, y, with_targets=True):
    """Explain the dials with drawn symbols (the toy font API has no symbol fallback)."""
    x += text(ctx, "Dials show where each segment points: center = straight down, outer ring = straight up.",
              x, y, 12, DIM) + 22
    ctx.set_source_rgba(*rgba(GT))
    circle(ctx, x + 5, y - 4, 5)
    ctx.fill()
    x += 14 + text(ctx, "ground truth", x + 14, y, 12, DIM) + 18
    if not with_targets:
        return
    ctx.set_source_rgba(*rgba(IM))
    ctx.set_line_width(2)
    circle(ctx, x + 5, y - 4, 5)
    ctx.stroke()
    x += 14 + text(ctx, "imagined", x + 14, y, 12, DIM) + 18
    ctx.set_source_rgba(*rgba(TGT))
    circle(ctx, x + 7, y - 4, 7)
    ctx.stroke()
    x += 18 + text(ctx, "target", x + 18, y, 12, DIM) + 18
    text(ctx, "P / R = target pitch / roll (deg)  ·  error to target below", x, y, 12, DIM)


def section_results(video, reach, wm_metrics, demo, seconds=7.0):
    n = int(seconds * FPS)
    keys = [k for k in ("wm_mpc", "wm_mpc_raw", "joint_cmd", "grav_comp") if k in reach]
    labels = {"wm_mpc": ("World-model MPC", "learned from babbling · sees only IMUs"),
              "wm_mpc_raw": ("  without offset estimate", "same controller, no online disturbance term"),
              "joint_cmd": ("Joint-angle command", "privileged: exact target joint angles"),
              "grav_comp": ("Gravity-comp command", "privileged: exact angles + true physics")}
    cols = {"wm_mpc": GT, "wm_mpc_raw": (0.5, 0.75, 0.8), "joint_cmd": DIM, "grav_comp": (0.45, 0.55, 1.0)}
    vals = {k: reach[k]["final_err_mean_deg"] for k in keys}
    n_t = len(reach["targets"])
    lead, seg_steps = int(demo["lead"]), int(demo["seg_steps"])
    e_wm = imu_errors_deg(demo["s_imag"], demo["s_real_next"]).mean(1)[lead:]
    final = wm_metrics["stage2"] if "stage2" in wm_metrics else wm_metrics["stage1"]
    vmax = max(vals.values()) * 1.25
    for f in range(n):
        t = f / FPS
        ctx = video.ctx
        video.clear()
        header(ctx, "RESULTS", "Reaching target IMU values, compared with ground truth")
        text(ctx, f"FINAL IMU ORIENTATION ERROR  ·  mean over {n_t} target configurations × 10 IMUs",
             110, 200, 18, DIM, bold=True)
        for k, key in enumerate(keys):
            y = 230 + k * 105
            grow = ease((t - 0.3 - 0.25 * k) / 0.9)
            text(ctx, labels[key][0], 110, y + 34, 26 if key != "wm_mpc_raw" else 22, TEXT, bold=True)
            text(ctx, labels[key][1], 110, y + 62, 16, DIM)
            bw = 900 * vals[key] / vmax * grow
            ctx.set_source_rgba(*rgba(cols[key], 0.95))
            rrect(ctx, 560, y + 12, max(bw, 12), 54, 10)
            ctx.fill()
            text(ctx, f"{vals[key] * grow:.1f}°", 560 + max(bw, 12) + 18, y + 52, 28, TEXT, font=MONO, bold=True)
        a2 = ease((t - 1.6) / 0.8)
        text(ctx, "WORLD MODEL vs GROUND TRUTH", 110, 690, 18, DIM, bold=True, alpha=a2)
        stats = [(f"{np.mean(e_wm):.1f}°", "mean imagined-vs-real IMU error over the demo (open-loop, up to 3.4 s)"),
                 (f"{final['poses']['mean_err_deg'][2]:.1f}°", "held-out open-loop error 0.4 s ahead (random poses)"),
                 (f"{final['poses']['mean_err_deg'][4]:.1f}°", "held-out open-loop error 2.0 s ahead (random poses)")]
        for k, (big, small) in enumerate(stats):
            y = 750 + k * 70
            text(ctx, big, 110, y + 26, 34, IM, font=MONO, bold=True, alpha=a2)
            text(ctx, small, 290, y + 20, 20, TEXT, alpha=a2)
        text(ctx, "Privileged baselines use ground-truth joint angles the learned controller never sees.",
             110, 1010, 18, DIM, alpha=ease((t - 2.4) / 0.8))
        video.fade(min(1.0, t / 0.35, (seconds - t) / 0.5))
        video.emit("results.png" if f == int(seconds * 0.7 * FPS) else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default=os.path.join(RESULTS, "demo_log.npz"))
    ap.add_argument("--explore", default=os.path.join(RESULTS, "explore", "seed0", "data.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "g1_imu_world_model.mp4"))
    ap.add_argument("--wm-metrics", default=os.path.join(RESULTS, "wm_metrics.json"))
    ap.add_argument("--reach-metrics", default=os.path.join(RESULTS, "reach_metrics.json"))
    ap.add_argument("--preview-dir", default=None)
    ap.add_argument("--only", default=None, help="comma list of sections: title,babble,wm,demo,results")
    ap.add_argument("--demo-frames", type=int, default=None)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    env = G1GantryEnv(studio=True)
    demo = dict(np.load(args.demo))
    explore = dict(np.load(args.explore))
    wm_metrics = json.load(open(args.wm_metrics))
    reach = json.load(open(args.reach_metrics))
    if args.preview_dir:
        os.makedirs(args.preview_dir, exist_ok=True)
    video = Video(None if args.no_video else args.out, args.preview_dir)
    only = set(args.only.split(",")) if args.only else {"title", "babble", "wm", "demo", "results"}
    t0 = time.time()

    if "title" in only:
        section_title(video, SceneRenderer(env, W, H), env)
        print(f"title done ({video.frames} frames, {time.time() - t0:.0f}s)", flush=True)
    if "babble" in only:
        n_all = len(explore["states"])
        n_warm = int(explore["n_warmup"])
        rows = 170
        clips = [n_warm + 250, n_all // 2, n_all - rows - 5]
        section_babble(video, SceneRenderer(env, W - 2 * MARGIN, VIEW_H), env, explore, clips, rows)
        print(f"babble done ({video.frames} frames, {time.time() - t0:.0f}s)", flush=True)
    if "wm" in only:
        section_worldmodel(video, wm_metrics, len(explore["actions"]))
        print(f"world model card done ({video.frames} frames, {time.time() - t0:.0f}s)", flush=True)
    if "demo" in only:
        section_demo(video, SceneRenderer(env, VIEW_W, VIEW_H), env, demo, args.demo_frames)
        print(f"demo done ({video.frames} frames, {time.time() - t0:.0f}s)", flush=True)
    if "results" in only:
        section_results(video, reach, wm_metrics, demo)
    video.close()
    print(f"video: {video.frames} frames ({video.frames / FPS:.1f} s) in {time.time() - t0:.0f}s -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
