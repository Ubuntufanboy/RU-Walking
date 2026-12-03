#!/usr/bin/env python3
"""Scripted target-IMU demo: log everything the video needs.

For each segment a new set of target IMU values is dialed in limb by limb
(left leg, right leg, left arm, right arm, 0.25 s apart). The IMU-space MPC drives
the real (MuJoCo) robot toward the targets. In parallel, the world model
*imagines* the outcome of the very same motor commands open-loop from the start
of the segment, never seeing the real IMUs again; the imagined IMU readings are
turned back into a pose (IK on the IMU orientations) for rendering.
"""
from __future__ import annotations

import argparse
import os
import time

import mujoco
import numpy as np
import torch

from humanoid_env import (DT_CTRL, JOINTS, SUBSTEPS, G1GantryEnv, action_to_q, imu_errors_deg,
                          q_to_action)
from humanoid_mpc import POSES, IMUTargetMPC
from humanoid_testset import sample_pose
from imu_worldmodel import StackedIMUEnsemble

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_humanoid")
LIMB_ORDER = ["Left leg", "Right leg", "Left arm", "Right arm"]
LIMB_STAGGER = 0.25     # s between limb target updates
SEGMENT_S = 3.4

# joints belonging to each limb (for the per-limb ghost pose)
LIMB_JOINTS = {
    "Left leg": [i for i, j in enumerate(JOINTS) if j.startswith("left_") and ("hip" in j or "knee" in j or "ankle" in j)],
    "Right leg": [i for i, j in enumerate(JOINTS) if j.startswith("right_") and ("hip" in j or "knee" in j or "ankle" in j)],
    "Left arm": [i for i, j in enumerate(JOINTS) if j.startswith("left_") and ("shoulder" in j or "elbow" in j)],
    "Right arm": [i for i, j in enumerate(JOINTS) if j.startswith("right_") and ("shoulder" in j or "elbow" in j)],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(RESULTS, "imu_wm.pt"))
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--max-segments", type=int, default=None, help="truncate the script (testing)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(RESULTS, "demo_log.npz"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    ens = StackedIMUEnsemble.load(args.model)
    env = G1GantryEnv(studio=True)
    scratch = mujoco.MjData(env.model)
    ik_scratch = mujoco.MjData(env.model)
    rng = np.random.default_rng(77)

    order = ["Star jump", "Left knee raise", "Arms up, split", "Right front kick", "Tuck",
             "Running stride", "Hurdle", "Pike reach"]
    script = [(n, POSES[n]) for n in order]
    rand = [(f"Random target {i + 1}", sample_pose(env, rng, scratch, margin=0.2))
            for i in range(args.n_random)]
    script = (script[:4] + rand[:1] + script[4:7] + rand[1:] + script[7:])[:args.max_segments]
    seg_steps = int(round(SEGMENT_S / DT_CTRL))
    lead = int(round(1.0 / DT_CTRL))        # 1 s of hanging still before the first target
    n_steps = lead + seg_steps * len(script)

    L = {k: [] for k in ("t", "seg", "q_real", "q_real_mid", "s_real", "target", "q_ghost",
                         "limb_set", "a", "s_imag", "q_imag", "imag_spread", "plan_cost",
                         "pred_final_err")}
    env.reset()
    home = env.home_q()
    mpc = IMUTargetMPC(ens)
    a = q_to_action(home).astype(np.float32)
    target_q = home.copy()
    cur_target_limbs = {limb: home.copy() for limb in LIMB_ORDER}
    s_imag = torch.from_numpy(env.state()).expand(ens.K, 1, -1).clone()
    q_imag = home.copy()
    knots = None
    t0 = time.time()
    for i in range(n_steps):
        seg = -1 if i < lead else (i - lead) // seg_steps
        k_in = -1 if i < lead else (i - lead) % seg_steps
        if seg >= 0 and k_in == 0:
            s_imag = torch.from_numpy(env.state()).expand(ens.K, 1, -1).clone()   # re-anchor
            q_imag = env.q()
            print(f"segment {seg + 1}/{len(script)}: {script[seg][0]}  "
                  f"(wall {time.time() - t0:.0f}s)", flush=True)
        # per-limb staggered target update
        limb_set = np.zeros(len(LIMB_ORDER), bool)
        if seg >= 0:
            for li, limb in enumerate(LIMB_ORDER):
                if k_in * DT_CTRL >= li * LIMB_STAGGER:
                    cur_target_limbs[limb] = script[seg][1]
                    limb_set[li] = True
        target_q = home.copy()
        for limb in LIMB_ORDER:
            target_q[LIMB_JOINTS[limb]] = cur_target_limbs[limb][LIMB_JOINTS[limb]]
        target = env.imu_from_q(target_q, scratch)

        s = env.state()
        if i > 0:
            mpc.observe(L["s_real"][-1], L["a"][-1], s)
        if i % mpc.hold == 0:
            knots = mpc.plan(s, target, a)
        a = knots[0].astype(np.float32)

        # imagined rollout of the executed command (ensemble mean shown, spread logged)
        with torch.no_grad():
            s_imag, _ = ens.predict(s_imag, torch.from_numpy(a[None]))
        s_im = s_imag.mean(0)[0].numpy()
        spread = float(imu_errors_deg(s_imag[:, 0].numpy(), s_im[None].repeat(ens.K, 0)).mean())
        q_imag = env.ik_from_imu(s_im, q_imag, ik_scratch, iters=8)

        L["t"].append(i * DT_CTRL)
        L["seg"].append(seg)
        L["q_real"].append(env.q())
        L["s_real"].append(s)
        L["target"].append(target)
        L["q_ghost"].append(target_q.copy())
        L["limb_set"].append(limb_set)
        L["a"].append(a.copy())
        L["plan_cost"].append(mpc.last_cost)
        L["pred_final_err"].append(float(imu_errors_deg(mpc.last_pred[-1], target).mean()))

        env.data.ctrl[:] = action_to_q(a)
        for sub in range(SUBSTEPS):
            mujoco.mj_step(env.model, env.data)
            if sub == SUBSTEPS // 2 - 1:
                L["q_real_mid"].append(env.q())
        L["s_imag"].append(s_im)          # imagined state AFTER this step (aligned with next real)
        L["q_imag"].append(q_imag.copy())
        L["imag_spread"].append(spread)

    # final real state after the last step
    arrays = {k: np.asarray(v) for k, v in L.items()}
    arrays["s_real_next"] = np.concatenate([arrays["s_real"][1:], env.state()[None]])
    arrays["q_real_next"] = np.concatenate([arrays["q_real"][1:], env.q()[None]])
    arrays["names"] = np.array([n for n, _ in script])
    arrays["lead"] = lead
    arrays["seg_steps"] = seg_steps
    np.savez_compressed(args.out, **arrays)
    err_gt = imu_errors_deg(arrays["s_real_next"], arrays["target"]).mean(1)
    err_wm = imu_errors_deg(arrays["s_imag"], arrays["s_real_next"]).mean(1)
    print(f"demo done in {time.time() - t0:.0f}s: mean GT-vs-target err (last 1 s of segments) "
          f"{np.mean([err_gt[lead + (k + 1) * seg_steps - 25:lead + (k + 1) * seg_steps].mean() for k in range(len(script))]):.2f} deg, "
          f"mean imagined-vs-GT err {err_wm[lead:].mean():.2f} deg -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
