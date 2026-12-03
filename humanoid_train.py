#!/usr/bin/env python3
"""Train the IMU world model on entropy-seeking babbling data; evaluate open loop.

Stage 1: one-step Gaussian NLL (bootstrapped ensemble).
Stage 2: multi-step fine-tuning on contiguous windows (free-running rollout loss).
Evaluation on the held-out test set: per-IMU orientation error (deg) of
open-loop imagined rollouts vs the MuJoCo ground truth, as a function of horizon.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from humanoid_env import DT_CTRL, GYRO_IDX, IMUS, N_IMU, imu_errors_deg
from imu_worldmodel import StackedIMUEnsemble

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_humanoid")
HORIZONS = [1, 5, 10, 25, 50, 100]


def windows(S: np.ndarray, A: np.ndarray, H: int, stride: int):
    starts = np.arange(0, len(A) - H + 1, stride)
    Sw = np.stack([S[i:i + H + 1] for i in starts])
    Aw = np.stack([A[i:i + H] for i in starts])
    return Sw, Aw


@torch.no_grad()
def open_loop_errors(ens: StackedIMUEnsemble, S: np.ndarray, A: np.ndarray,
                     horizon: int, n_starts: int = 200, seed: int = 0):
    """Per-step, per-IMU orientation error (deg) of ensemble-mean open-loop rollouts.

    Returns (err (n_starts, horizon, N_IMU), gyro_rmse (horizon,))."""
    rng = np.random.default_rng(seed)
    starts = rng.choice(len(A) - horizon, size=min(n_starts, len(A) - horizon), replace=False)
    cur = torch.from_numpy(S[starts]).unsqueeze(0).expand(ens.K, -1, -1)
    errs = np.zeros((len(starts), horizon, N_IMU))
    gyro = np.zeros(horizon)
    for h in range(horizon):
        cur, _ = ens.predict(cur, torch.from_numpy(A[starts + h]))
        pred = cur.mean(0).numpy()
        truth = S[starts + h + 1]
        errs[:, h] = imu_errors_deg(pred, truth)
        gyro[h] = np.sqrt(((pred[:, GYRO_IDX] - truth[:, GYRO_IDX]) ** 2).mean())
    return errs, gyro


def evaluate(ens: StackedIMUEnsemble, test: dict) -> dict:
    out = {}
    for part in ("babble", "poses"):
        S, A = test[f"{part}_states"], test[f"{part}_actions"]
        errs, gyro = open_loop_errors(ens, S, A, max(HORIZONS))
        out[part] = {
            "mean_err_deg": [float(errs[:, h - 1].mean()) for h in HORIZONS],
            "median_err_deg": [float(np.median(errs[:, h - 1])) for h in HORIZONS],
            "per_imu_err_deg_h25": errs[:, 24].mean(0).tolist(),
            "gyro_rmse": [float(gyro[h - 1]) for h in HORIZONS],
            "curve_mean_deg": errs.mean(axis=(0, 2)).tolist(),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(RESULTS, "explore", "seed0", "data.npz"))
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ms-epochs", type=int, default=2)
    ap.add_argument("--ms-horizon", type=int, default=10)
    ap.add_argument("--ms-stride", type=int, default=5)
    ap.add_argument("--stage1-ckpt", default=os.path.join(RESULTS, "imu_wm_stage1.pt"),
                    help="saved after stage 1; reused (stage 1 skipped) if it already exists")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(RESULTS, "imu_wm.pt"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    z = np.load(args.data)
    S_all = np.concatenate([z["states"], z["next_states"][-1:]])    # contiguous trajectory
    A_all = z["actions"]
    assert np.allclose(z["states"][1:], z["next_states"][:-1]), "data is not contiguous"
    test = dict(np.load(os.path.join(RESULTS, "testset.npz")))
    print(f"train transitions={len(A_all)} ({len(A_all) * DT_CTRL / 60:.1f} min)", flush=True)

    rng = np.random.default_rng(11)
    t0 = time.time()
    if os.path.exists(args.stage1_ckpt):
        ens = StackedIMUEnsemble.load(args.stage1_ckpt)
        nll = float("nan")
        print(f"stage 1 loaded from {args.stage1_ckpt}", flush=True)
    else:
        ens = StackedIMUEnsemble(K=args.K, hidden=args.hidden, depth=args.depth, seed=11)
        nll = ens.fit(S_all[:-1], A_all, S_all[1:], epochs=args.epochs, batch_size=args.batch_size,
                      lr=args.lr, rng=rng, verbose=True)
        ens.save(args.stage1_ckpt)
        print(f"stage 1 done nll={nll:.3f} in {time.time() - t0:.0f}s", flush=True)
    metrics = {"stage1": evaluate(ens, test), "stage1_nll": nll}
    print("  stage1 babble err(deg) @", HORIZONS, np.round(metrics["stage1"]["babble"]["mean_err_deg"], 2))
    print("  stage1 poses  err(deg) @", HORIZONS, np.round(metrics["stage1"]["poses"]["mean_err_deg"], 2))

    if args.ms_epochs > 0:
        t0 = time.time()
        Sw, Aw = windows(S_all, A_all, args.ms_horizon, stride=args.ms_stride)
        loss = ens.fit_multistep(Sw, Aw, horizon=args.ms_horizon, epochs=args.ms_epochs,
                                 rng=rng, verbose=True)
        print(f"stage 2 done loss={loss:.3f} in {time.time() - t0:.0f}s", flush=True)
        metrics["stage2"] = evaluate(ens, test)
        print("  stage2 babble err(deg) @", HORIZONS, np.round(metrics["stage2"]["babble"]["mean_err_deg"], 2))
        print("  stage2 poses  err(deg) @", HORIZONS, np.round(metrics["stage2"]["poses"]["mean_err_deg"], 2))

    ens.save(args.out)
    final = metrics["stage2" if args.ms_epochs > 0 else "stage1"]
    metrics.update(horizons=HORIZONS, dt=DT_CTRL, K=ens.K, hidden=ens.hidden, depth=ens.depth,
                   n_train=int(len(A_all)))
    with open(os.path.join(RESULTS, "wm_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    t = (np.arange(max(HORIZONS)) + 1) * DT_CTRL
    for part, c in (("babble", "#5b7cfa"), ("poses", "#ff8a3d")):
        for stage, ls in (("stage1", ":"), ("stage2", "-")):
            if stage in metrics:
                axes[0].plot(t, metrics[stage][part]["curve_mean_deg"], ls, color=c,
                             label=f"{part} ({'1-step' if stage == 'stage1' else '+multi-step'})")
    axes[0].set_xlabel("open-loop horizon (s)")
    axes[0].set_ylabel("mean IMU orientation error (deg)")
    axes[0].set_title("Imagined vs ground-truth IMU orientation")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.3)
    names = [n for n, _, _ in IMUS]
    x = np.arange(N_IMU)
    axes[1].bar(x - 0.2, final["babble"]["per_imu_err_deg_h25"], 0.4, color="#5b7cfa", label="babble")
    axes[1].bar(x + 0.2, final["poses"]["per_imu_err_deg_h25"], 0.4, color="#ff8a3d", label="poses")
    axes[1].set_xticks(x, names, rotation=35, ha="right")
    axes[1].set_ylabel("error at 1 s horizon (deg)")
    axes[1].set_title("Per-IMU open-loop error (1 s)")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig_wm_open_loop.png"), dpi=130)
    print(f"saved model -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
