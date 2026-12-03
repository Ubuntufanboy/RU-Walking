#!/usr/bin/env python3
"""Motor-babble a Boston Dynamics Spot model in MuJoCo and record a 60 s video."""
import os
import subprocess
import sys
import time

import mujoco
import numpy as np

MODEL_PATH = os.path.join(
    os.path.expanduser("~"),
    ".cache/mujoco_menagerie/models/boston_dynamics_spot-5da1f3c532ab7b9f/scene.xml",
)
WIDTH, HEIGHT = 1280, 720
FPS = 24
DURATION = 60.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spot_babbling.mp4")


class MotorBabbler:
    """Random smooth joint-target exploration (classic motor babbling)."""

    def __init__(self, model, data, rng):
        self.act_jid = model.actuator_trnid[:, 0].copy()          # actuator -> joint id
        self.qpos0 = data.qpos[7:].copy()                         # home pose joint angles
        self.lo = model.jnt_range[self.act_jid, 0].copy()
        self.hi = model.jnt_range[self.act_jid, 1].copy()
        self.rng = rng
        nu = model.nu
        self.c0 = self.qpos0.copy()
        self.c1 = self.qpos0.copy()
        self.tstart = np.zeros(nu)
        self.tdur = np.full(nu, 0.5)
        # fast low-amplitude tremor per joint (2-8 Hz)
        self.tr_f = rng.uniform(2.0, 8.0, nu)
        self.tr_p = rng.uniform(0.0, 2 * np.pi, nu)

    def ctrl(self, t):
        nu = len(self.c0)
        for j in range(nu):
            if t >= self.tstart[j] + self.tdur[j]:
                self.tstart[j] = t
                self.tdur[j] = self.rng.uniform(0.3, 0.9)
                self.c0[j] = self.c1[j]
                if self.rng.random() < 0.18:                      # rest near home pose
                    self.c1[j] = self.qpos0[j] + self.rng.uniform(-0.1, 0.1)
                else:                                            # random walk kick
                    self.c1[j] = self.c0[j] + self.rng.uniform(-1.1, 1.1)
                self.c1[j] = np.clip(self.c1[j], self.lo[j] + 0.05, self.hi[j] - 0.05)
        u = np.clip((t - self.tstart) / self.tdur, 0.0, 1.0)
        s = u * u * (3 - 2 * u)                                   # smoothstep ease
        base = self.c0 + s * (self.c1 - self.c0)
        trem = 0.03 * np.sin(2 * np.pi * self.tr_f * t + self.tr_p)
        return base + trem


def main():
    rng = np.random.default_rng(1234)
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    model.vis.quality.shadowsize = 2048
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    babbler = MotorBabbler(model, data, rng)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body")

    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.7
    cam.elevation = -22.0
    model.vis.global_.fovy = 45.0

    cam_az0, cam_az1 = -70.0, 290.0          # full 360 deg orbit over the clip
    lookat_smooth = np.zeros(3)

    ffmpeg = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            OUT,
        ],
        stdin=subprocess.PIPE,
    )

    dt = model.opt.timestep
    n_steps = int(round(DURATION / dt))
    steps_per_frame = 1.0 / FPS
    frame = 0
    next_frame_t = 0.0
    t0 = time.time()

    for step in range(n_steps):
        t = step * dt
        if t < 1.5:                            # brief stand/settle intro
            data.ctrl = babbler.qpos0
        else:
            data.ctrl = babbler.ctrl(t)
        mujoco.mj_step(model, data)

        if t + dt >= next_frame_t:
            com = data.subtree_com[body_id].copy()
            lookat = np.array([com[0], com[1], 0.42])
            if frame == 0:
                lookat_smooth = lookat
            else:
                lookat_smooth = 0.85 * lookat_smooth + 0.15 * lookat
            cam.azimuth = cam_az0 + (cam_az1 - cam_az0) * (t / DURATION)
            cam.lookat[:] = lookat_smooth
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            ffmpeg.stdin.write(rgb.tobytes())
            frame += 1
            next_frame_t += steps_per_frame
            if frame % (FPS * 5) == 0:
                print(f"  t={t:5.1f}s  frames={frame}", flush=True)

    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"encoded {frame} frames in {time.time() - t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
