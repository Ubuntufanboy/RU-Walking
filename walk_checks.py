#!/usr/bin/env python3
"""Verification ladder for the walking sim (see run_walk.sh). Each rung prints PASS/FAIL."""
from __future__ import annotations

import argparse
import os
import sys
import time

import mujoco
import numpy as np

import walk_model as wm
from walk_policy import UnitreeWalker
from walk_sensors import (PIEZO_GAIN, ElevationMap, Mid360Lidar, PiezoSole, exact_hmap, taxel_forces)

G = 9.81
RESULTS = []


def report(name: str, ok: bool, msg: str) -> bool:
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}", flush=True)
    return ok


def rung1_stand(sole="taxel"):
    """Passive PD alone cannot stand (ankle kp 2x40 N m/rad < m g h ~ 230): stand with the policy, cmd 0."""
    terr = wm.flat_terrain()
    _, m, idx, _ = wm.build(terr, sole=sole, obstacles=False, studio=False)
    d = mujoco.MjData(m)
    wm.reset_pose(m, d, idx, terr)
    pol = UnitreeWalker()
    pol.reset()
    z = []
    for _ in range(1500):
        mujoco.mj_step(m, d)
        d.ctrl[:] = pol.after_physics_step(d, idx, np.zeros(3))
        z.append(d.qpos[2])
    z = np.array(z)
    ntax = int((taxel_forces(m, d, idx) > 0.1).sum())
    return report(f"1 stand, policy cmd 0 ({sole})", z.min() > 0.6 and abs(z[-1] - z[250]) < 0.05 and ntax > 0,
                  f"pelvis z {z[250]:.3f} -> {z[-1]:.3f} (min {z.min():.3f}), drift "
                  f"{np.linalg.norm(d.qpos[:2]):.2f} m, loaded taxels {ntax}")


def rung2_taxels():
    terr = wm.flat_terrain()
    _, m, idx, _ = wm.build(terr, obstacles=False, studio=False)
    d = mujoco.MjData(m)
    wm.reset_pose(m, d, idx, terr)
    for _ in range(150):                       # settle before the robot has time to tip
        mujoco.mj_step(m, d)
    F = taxel_forces(m, d, idx)
    # cross-check the vectorized efc decoding against mj_contactForce + projection on the sole normal
    ref = np.zeros_like(F)
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        t = max(idx.geom_to_taxel[c.geom[0]], idx.geom_to_taxel[c.geom[1]])
        if t >= 0:
            mujoco.mj_contactForce(m, d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3] * (-1 if idx.geom_to_taxel[c.geom[0]] >= 0 else 1)
            ref[t] += fw @ d.xmat[idx.foot_bodies[t // idx.n_taxel]].reshape(3, 3)[:, 2]
    ref = np.maximum(ref, 0)
    n = idx.n_taxel
    tot, w = F.sum(), idx.mass * G
    ok1 = report("2a taxel total = m g", abs(tot - w) / w < 0.05,
                 f"sum {tot:.1f} N vs m g {w:.1f} N (L {F[:n].sum():.0f} / R {F[n:].sum():.0f}); "
                 f"{(F > 0.1).sum()} of {F.size} taxels loaded, max {F.max():.1f} N")
    ok2 = report("2b efc decode == mj_contactForce", np.allclose(F, ref, atol=1e-6),
                 f"max abs diff {np.abs(F - ref).max():.2e}")
    # piezo: step load then hold -> spike decaying with tau
    pz = PiezoSole(4, noise=0.0)
    trace = [pz.step(np.full(4, 0.0 if k < 10 else 10.0))[0] for k in range(400)]
    trace = np.array(trace)
    k_half = 10 + int(np.argmax(trace[10:] < trace[10] * np.exp(-1)))
    tau_est = (k_half - 10) * wm.SIM_DT
    ok3 = report("2c piezo step response", abs(trace[10] - 10 * PIEZO_GAIN) < 0.005 and abs(tau_est - 0.1) < 0.01,
                 f"peak {trace[10]:.3f} V, 1/e decay after {tau_est * 1e3:.0f} ms, end {trace[-1]:.3f} V")
    return ok1 and ok2 and ok3


def rung3_lidar(n_rays=20000):
    terr = wm.course_terrain()
    _, m, idx, _ = wm.build(terr, studio=False)
    d = mujoco.MjData(m)
    wm.reset_pose(m, d, idx, terr, xy=(4.0, 0.0))
    lid = Mid360Lidar(m, idx, n_rays=n_rays)
    lid.scan(d)
    t0 = time.perf_counter()
    for _ in range(5):
        sc = lid.scan(d)
    ms = (time.perf_counter() - t0) / 5 * 1e3
    P = sc["points"]
    on_terrain = sc["geom"] == idx.terrain_geom
    err = np.abs(P[on_terrain, 2] - terr.height(P[on_terrain, 0], P[on_terrain, 1]))
    em = ElevationMap()
    for _ in range(5):
        em.add(lid.scan(d), d.qpos[:2], d.qpos[2])
    yaw = 0.0
    z, cov = em.sample(d.qpos[:2], yaw, 0.0)
    zt = exact_hmap(terr, d.qpos[:2], yaw)
    herr = np.abs(z - zt)[cov]
    return report("3 LiDAR", np.isfinite(P).all() and len(P) > 0.5 * n_rays and np.median(err) < 0.03,
                  f"{len(P)}/{n_rays} returns ({(~on_terrain).sum()} on obstacles), {ms:.0f} ms/frame, "
                  f"|z - terrain| median {np.median(err) * 100:.1f} cm; height map coverage "
                  f"{cov.mean() * 100:.0f}%, err median {np.median(herr) * 100:.1f} cm / p95 "
                  f"{np.percentile(herr, 95) * 100:.1f} cm")


def walk(terr, sole="taxel", seconds=10.0, cmd=(0.5, 0.0, 0.0), seed=0):
    _, m, idx, _ = wm.build(terr, sole=sole, obstacles=False, studio=False, seed=seed)
    d = mujoco.MjData(m)
    wm.reset_pose(m, d, idx, terr)
    pol = UnitreeWalker()
    pol.reset()
    cmd = np.array(cmd)
    x0 = d.qpos[:2].copy()
    fell_at = None
    for k in range(int(seconds / wm.SIM_DT)):
        mujoco.mj_step(m, d)
        d.ctrl[:] = pol.after_physics_step(d, idx, cmd)
        up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)          # world-z of base z-axis
        if d.qpos[2] - float(terr.height(*d.qpos[:2])) < 0.45 or up < 0.5:
            fell_at = k * wm.SIM_DT
            break
    dist = float(np.linalg.norm(d.qpos[:2] - x0))
    return fell_at, dist


def rung4_flat():
    ok = True
    for sole in ("stock", "taxel"):
        fell, dist = walk(wm.flat_terrain(), sole=sole)
        ok &= report(f"4 Unitree policy flat ({sole})", fell is None and dist > 3.0,
                     f"{'fell at %.1f s' % fell if fell is not None else 'no fall'}, {dist:.2f} m in 10 s")
    return ok


def rung5_bumpy(amps=(0.02, 0.03, 0.04, 0.05, 0.06), seconds=30.0):
    best = None
    for amp in amps:
        terr = wm.course_terrain(amp=amp)
        fell, dist = walk(terr, seconds=seconds, cmd=(0.5, 0.0, 0.0))
        print(f"   amp {amp * 100:.0f} cm: {'fell at %.1f s' % fell if fell is not None else 'no fall'}, "
              f"{dist:.2f} m", flush=True)
        if fell is None:
            best = amp
        else:
            break
    return report("5 bumpy terrain", best is not None, f"largest amplitude walked for {seconds:.0f} s: "
                  f"{'%.0f cm' % (best * 100) if best else 'none'}")


def rung6_parity():
    """CPU sim vs MJX env: taxel loads on the same state, piezo filter, observation assembly."""
    import jax
    import jax.numpy as jp
    from mujoco import mjx

    import walk_mjx_env as we
    from walk_sensors import piezo_step_jax, taxel_forces_sensor, taxel_load_from_sensors
    env = we.WalkEnv()
    m, idx = env.mj_model, env._idx
    terr = env._terrain
    ok = True
    load_fn = jax.jit(lambda d: taxel_load_from_sensors(d.sensordata, jp.asarray(idx.taxel_sensor_adr),
                                                        d.xmat[jp.asarray(idx.foot_bodies)], idx.n_taxel, jp))
    fwd = jax.jit(mjx.forward)
    mx = env.mjx_model
    for name, xy in (("flat centre", (0.0, 0.0)), ("rough edge", (11.0, 6.0))):
        d = mujoco.MjData(m)
        wm.reset_pose(m, d, idx, terr, xy=xy)
        pol = UnitreeWalker()
        pol.reset()
        for _ in range(150):
            mujoco.mj_step(m, d)
            d.ctrl[:] = pol.after_physics_step(d, idx, np.zeros(3))
        mujoco.mj_forward(m, d)
        F_cpu = taxel_forces_sensor(d, idx)
        F_mjx = np.asarray(load_fn(fwd(mx, mjx.put_data(m, d))))
        n = idx.n_taxel
        tot_c, tot_j = F_cpu.sum(), F_mjx.sum()
        ok &= report(f"6a taxel loads CPU vs MJX ({name})", abs(tot_c - tot_j) / max(tot_c, 1) < 0.03,
                     f"total {tot_c:.1f} vs {tot_j:.1f} N (m g {idx.mass * G:.0f}); per foot "
                     f"L {F_cpu[:n].sum():.0f}/{F_mjx[:n].sum():.0f} R {F_cpu[n:].sum():.0f}/{F_mjx[n:].sum():.0f}; "
                     f"per-taxel max |diff| {np.abs(F_cpu - F_mjx).max():.1f} N, loaded "
                     f"{(F_cpu > 0.5).sum()}/{(F_mjx > 0.5).sum()}")
    rng = np.random.default_rng(0)
    Fs = np.abs(np.cumsum(rng.normal(0, 5, (500, 8)), 0))
    pz = PiezoSole(8, noise=0.0)
    v_np = np.array([pz.v.copy() if False else pz.step(f) for f in Fs])
    alpha = float(np.exp(-wm.SIM_DT / 0.1))
    v, Fp, out = jp.zeros(8), jp.zeros(8), []
    for f in Fs:
        v = piezo_step_jax(v, Fp, jp.asarray(f), alpha)
        Fp = jp.asarray(f)
        out.append(np.asarray(v))
    from walk_sensors import PIEZO_LSB
    ok &= report("6b piezo filter numpy == jax", np.abs(v_np - np.array(out)).max() <= PIEZO_LSB,
                 f"max diff {np.abs(v_np - np.array(out)).max():.2e} V (quantization step {PIEZO_LSB:.1e})")
    args = [rng.normal(size=s) for s in (3, 3, 3, 12, 12, 12, 2, 64)] + [0.8, rng.normal(size=187) * 0.05]
    o_np = we.assemble_obs(*args, np)
    o_j = np.asarray(we.assemble_obs(*[jp.asarray(a) for a in args], jp))
    ok &= report("6c obs assembly numpy == jax", o_np.shape == (we.OBS_SIZE,) and np.allclose(o_np, o_j, atol=1e-5),
                 f"size {o_np.shape[0]}, max diff {np.abs(o_np - o_j).max():.1e}")
    return ok


def rung7_ppo_contract(run_dir="results_walk/ppo/smoke"):
    """walk_train.py -> CPU sim contract: PPOWalker builds a finite 300-D obs from real sensors, targets in range.

    A fall is expected for the smoke checkpoint; NaNs, shape or layout mismatches are not.
    """
    import os

    import walk_mjx_env as we
    from walk_policy import PPOWalker
    run_dir = os.path.join(wm.HERE, run_dir)
    terr = wm.course_terrain(amp=0.07, seed=2)
    _, m, idx, _ = wm.build(terr, seed=2, studio=False)
    d = mujoco.MjData(m)
    wm.reset_pose(m, d, idx, terr)
    walker, stand = PPOWalker(run_dir), UnitreeWalker()
    stand.reset()
    piezo, lidar, emap = PiezoSole(idx.taxel_geoms.size), Mid360Lidar(m, idx, n_rays=20000), ElevationMap()
    piezo.reset(taxel_forces(m, d, idx))
    # walk 2.5 s with the Unitree policy: the inverted LiDAR cannot see the ground within ~1 m,
    # so cells around the feet are only mapped once the robot has walked over ground it saw ahead
    for k in range(1250):
        mujoco.mj_step(m, d)
        piezo.step(taxel_forces(m, d, idx))
        d.ctrl[:] = stand.after_physics_step(d, idx, np.array([0.5, 0, 0]))
        if k % 50 == 0:
            emap.add(lidar.scan(d), d.qpos[:2], d.qpos[2])
    yaw = 2 * np.arctan2(d.qpos[6], d.qpos[3])
    z, cov = emap.sample(d.qpos[:2], yaw, float(np.mean(d.xpos[idx.foot_bodies, 2])) - we.FOOT_SOLE)
    sense = {"piezo": piezo.read(), "cell_z": z}
    obs = walker.observe(d, idx, np.array([0.5, 0, 0]), sense)
    layout = {name: n for name, n in we.OBS_LAYOUT}
    off = np.cumsum([0] + [n for _, n in we.OBS_LAYOUT])
    sl = {name: slice(off[i], off[i + 1]) for i, (name, _) in enumerate(we.OBS_LAYOUT)}
    target = walker.start(d, idx, np.array([0.5, 0, 0]), sense)
    lo, hi = m.jnt_range[1:].T
    ok = (obs.shape == (we.OBS_SIZE,) and walker.cfg["observation_size"]["state"][0] == we.OBS_SIZE
          and np.isfinite(obs).all() and np.allclose(obs[sl["piezo"]], sense["piezo"])
          and np.all(np.abs(obs[sl["hmap"]]) <= 1.0) and cov.mean() > 0.6 and obs[sl["hmap"]].std() > 1e-3
          and np.isfinite(target).all()
          and np.all(target >= lo - 0.3) and np.all(target <= hi + 0.3))
    return report("7 PPO checkpoint -> CPU sim contract", ok,
                  f"obs {obs.shape[0]} (ckpt {walker.cfg['observation_size']['state'][0]}), finite "
                  f"{np.isfinite(obs).all()}, hmap coverage {cov.mean() * 100:.0f}% range "
                  f"[{obs[sl['hmap']].min():.2f}, {obs[sl['hmap']].max():.2f}] std {obs[sl['hmap']].std():.3f}, load "
                  f"{taxel_forces(m, d, idx).sum():.0f} N, target in joint range {np.all((target >= lo) & (target <= hi))}")


def _tiny_wm_and_buffer(env_real, tmp_dir: str):
    """A placeholder world-model checkpoint + branch-point buffer, just so ``WalkImaginedEnv``
    can be constructed for rung 8a -- their content is never used (8a calls ``_advance`` directly
    with a known real-physics next state, bypassing ``_predict``/the ensemble entirely)."""
    import jax
    import jax.numpy as jp

    import walk_worldmodel as wwm
    key = jax.random.PRNGKey(0)
    params, stats, meta = wwm.init(key, K=1, hidden=4, depth=1)
    wm_path = os.path.join(tmp_dir, "tiny_wm.npz")
    wwm.save(wm_path, params, stats, meta, np.full(wm.N_TAXEL, 1.0 / wm.N_TAXEL))

    state = env_real.reset(jax.random.PRNGKey(1))
    cs = env_real.core_signals(state.data)
    core = wwm.pack_core(cs["height"], cs["gyro"], cs["gravity"], cs["linvel"], cs["q"], cs["qd"],
                         cs["foot_load"], cs["clear"], jp)
    buf_path = os.path.join(tmp_dir, "tiny_buffer.npz")
    np.savez(buf_path, core_next=np.asarray(core)[None], xy_next=np.asarray(cs["xy"])[None],
             yaw_next=np.asarray(cs["yaw"])[None], phase_next=np.asarray(state.info["phase"])[None],
             phase_dt=np.asarray(state.info["phase_dt"])[None],
             feet_air_time_next=np.asarray(state.info["feet_air_time"])[None],
             last_contact_next=np.asarray(state.info["last_contact"]).astype(np.float32)[None],
             swing_peak_next=np.asarray(state.info["swing_peak"])[None],
             last_act_next=np.asarray(state.info["last_act"])[None], done_next=np.zeros(1))
    return wm_path, buf_path


def rung8a_imagine_contract():
    """``walk_imagine_env.WalkImaginedEnv._advance`` reconstructs reward/obs/termination exactly
    like ``WalkEnv.step``, given the *true* next state -- isolates wiring bugs (this rung) from
    world-model error (rung 8b, separate and non-blocking)."""
    import tempfile

    import jax
    import jax.numpy as jp
    from mujoco_playground._src import mjx_env

    import walk_imagine_env as wie
    import walk_mjx_env as we
    import walk_worldmodel as wwm

    cfg = we.default_config()
    cfg.noise.level = 0.0
    cfg.push.enable = False
    env_real = we.WalkEnv(cfg)

    with tempfile.TemporaryDirectory() as td:
        wm_path, buf_path = _tiny_wm_and_buffer(env_real, td)
        env_im = wie.WalkImaginedEnv(wm_path, buf_path, config=cfg, lambda_disagree=0.0)

        state_real = env_real.reset(jax.random.PRNGKey(0))
        action = jax.random.uniform(jax.random.PRNGKey(2), (wm.NU,), minval=-0.3, maxval=0.3)
        state_real2 = env_real.step(state_real, action)
        cs_next = env_real.core_signals(state_real2.data)
        core_next = wwm.pack_core(cs_next["height"], cs_next["gyro"], cs_next["gravity"], cs_next["linvel"],
                                  cs_next["q"], cs_next["qd"], cs_next["foot_load"], cs_next["clear"], jp)

        dummy = mjx_env.State(jp.zeros(wwm.CORE_DIM), {}, jp.zeros(()), jp.zeros(()), {}, dict(state_real.info))
        state_im2 = env_im._advance(dummy, action, core_next, cs_next["xy"], cs_next["yaw"], jp.zeros(()))

        mismatches = []
        for k in cfg.reward.scales.keys():
            if k == "impact":
                continue
            real_r, im_r = float(state_real2.metrics[f"reward/{k}"]), float(state_im2.metrics[f"reward/{k}"])
            if abs(real_r - im_r) > 1e-3 * max(1.0, abs(real_r)):
                mismatches.append(f"reward/{k} real={real_r:.5f} imagined={im_r:.5f}")

        off = np.cumsum([0] + [n for _, n in we.OBS_LAYOUT])
        sl = {name: slice(off[i], off[i + 1]) for i, (name, _) in enumerate(we.OBS_LAYOUT)}
        obs_real, obs_im = np.asarray(state_real2.obs["state"]), np.asarray(state_im2.obs["state"])
        obs_diff = {name: float(np.abs(obs_real[s] - obs_im[s]).max()) for name, s in sl.items() if name != "piezo"}
        for name, d in obs_diff.items():
            if d > 1e-3:
                mismatches.append(f"obs[{name}] max|diff|={d:.2e}")
        done_match = bool(state_real2.done) == bool(state_im2.done)
        if not done_match:
            mismatches.append(f"done real={bool(state_real2.done)} imagined={bool(state_im2.done)}")

        return report("8a imagine-env analytic reconstruction", not mismatches,
                      "all reward terms (excl. impact) and obs slices (excl. piezo) matched real WalkEnv.step"
                      if not mismatches else "; ".join(mismatches))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rungs", nargs="*", default=["1", "2", "3", "4", "5"])
    ap.add_argument("--rays", type=int, default=20000)
    args = ap.parse_args()
    fns = {"1": lambda: rung1_stand("stock") & rung1_stand("taxel"), "2": rung2_taxels,
           "3": lambda: rung3_lidar(args.rays), "4": rung4_flat, "5": rung5_bumpy, "6": rung6_parity,
           "7": rung7_ppo_contract, "8a": rung8a_imagine_contract}
    for r in args.rungs:
        if not fns[r]():
            print(f"stopping at rung {r}")
            sys.exit(1)
    print("all requested rungs passed")


if __name__ == "__main__":
    main()
