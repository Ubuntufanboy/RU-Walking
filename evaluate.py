#!/usr/bin/env python3
"""Benchmark: train the IDENTICAL world model on each condition's data, compare.

Only the data varies: same architecture, optimizer, epochs, and seeds.
Metrics: 1-step held-out MSE (overall / base / joints), learning curves,
multi-step rollout error, cross-condition error matrix, dataset diagnostics.
"""
from __future__ import annotations

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from worldmodel import ACT_DIM, STATE_DIM, MLPWorldModel

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
CONDITIONS = ["entropy", "eig", "eig_cf"]
COND_LABELS = {
    "entropy": "Entropy seeking",
    "eig": "EIG maximization",
    "eig_cf": "EIG + Counterfactual",
}
COLORS = {"entropy": "#ff6b6b", "eig": "#00d9a3", "eig_cf": "#5b7cfa"}
SEEDS = [0, 1, 2]
FRACTIONS = [0.1, 0.25, 0.5, 1.0]
BENCH_SEED = 42
BASE_DIMS = slice(0, 10)
JOINT_DIMS = slice(10, 34)


def load_data(cond: str, seed: int):
    z = np.load(os.path.join(RESULTS, cond, f"seed{seed}", "data.npz"))
    return z["states"], z["actions"], z["next_states"]


def load_testset():
    z = np.load(os.path.join(RESULTS, "testset.npz"))
    return z["states"], z["actions"], z["next_states"]


def per_dim_mse(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return ((pred - target) ** 2).mean(axis=0)


def train_benchmark(s, a, s2, device, epochs: int = 60, frac: float = 1.0):
    rng = np.random.default_rng(7)
    n = len(s)
    if frac < 1.0:
        idx = rng.choice(n, size=int(n * frac), replace=False)
        s, a, s2 = s[idx], a[idx], s2[idx]
    model = MLPWorldModel(seed=BENCH_SEED, device=str(device))
    model.fit(s, a, s2, epochs=epochs, batch_size=256, lr=1e-3,
              bootstrap=False, rng=np.random.default_rng(BENCH_SEED))
    return model


def evaluate_model(model: MLPWorldModel, ts, ta, ts2, device):
    """1-step test MSE + 100-step open-loop rollout error."""
    t0 = time.time()
    mse_per_dim = np.zeros(STATE_DIM)
    bs = 4096
    for b in range(0, len(ts), bs):
        st = torch.tensor(ts[b:b + bs], device=device)
        at = torch.tensor(ta[b:b + bs], device=device)
        pred, _ = model.predict_torch(st, at)
        mse_per_dim += per_dim_mse(pred.cpu().numpy(), ts2[b:b + bs]) * len(ts[b:b + bs])
    mse_per_dim /= len(ts)

    rng = np.random.default_rng(3)
    n_starts, horizon = 100, 100
    starts = rng.choice(len(ts) - horizon, size=n_starts, replace=False)
    rollout_mse = []
    cur = torch.tensor(ts[starts], device=device)
    for h in range(horizon):
        at = torch.tensor(ta[starts + h], device=device)
        cur, _ = model.predict_torch(cur, at)
        if h + 1 in (1, 2, 5, 10, 20, 50, 100):
            err = ((cur.cpu().numpy() - ts2[starts + h]) ** 2).mean()
            rollout_mse.append((h + 1, float(err)))
    return mse_per_dim, rollout_mse, time.time() - t0


def cross_condition(model, device, rng: np.random.Generator):
    """1-step MSE of this model on 3000 samples from each condition's data."""
    out = {}
    for cond in CONDITIONS:
        s, a, s2 = load_data(cond, SEEDS[0])  # seed-0 dataset only; same sampling across models
        idx = rng.choice(len(s), size=min(3000, len(s)), replace=False)
        st = torch.tensor(s[idx], device=device)
        at = torch.tensor(a[idx], device=device)
        pred, _ = model.predict_torch(st, at)
        out[cond] = float(((pred.cpu().numpy() - s2[idx]) ** 2).mean())
    return out


def dataset_diagnostics(cond: str, seed: int):
    s, a, _ = load_data(cond, seed)
    log_path = os.path.join(RESULTS, cond, f"seed{seed}", "run_log.jsonl")
    falls = None
    if os.path.exists(log_path):
        for line in open(log_path):
            ev = json.loads(line)
            if ev.get("event") == "done":
                falls = ev.get("falls")
    sub = np.random.default_rng(11).choice(len(s), size=min(len(s), 20000), replace=False)
    coverage = float(np.var(s[sub], axis=0).mean())
    torque_std = float(np.std(a[sub], axis=0).mean())
    mean_abs_a = float(np.abs(a).mean())
    return {"falls": falls, "coverage": coverage, "torque_std": torque_std,
            "mean_abs_a": mean_abs_a, "n": int(len(s))}


def discover_seeds():
    seeds = set()
    for cond in CONDITIONS:
        d = os.path.join(RESULTS, cond)
        if os.path.isdir(d):
            for name in os.listdir(d):
                if name.startswith("seed") and name[4:].isdigit():
                    seeds.add(int(name[4:]))
    return sorted(seeds)


def main() -> None:
    global RESULTS, SEEDS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    RESULTS = args.results
    SEEDS = discover_seeds()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if not SEEDS:
        raise SystemExit(f"no condition runs found under {RESULTS}")
    ts, ta, ts2 = load_testset()
    print(f"device={device}, testset={len(ts)} transitions, "
          f"conditions={CONDITIONS} seeds={SEEDS}", flush=True)

    per_seed: dict = {}
    for cond in CONDITIONS:
        per_seed[cond] = {}
        for seed in SEEDS:
            s, a, s2 = load_data(cond, seed)
            t0 = time.time()
            model = train_benchmark(s, a, s2, device, epochs=args.epochs)
            mse_per_dim, rollout, _ = evaluate_model(model, ts, ta, ts2, device)
            curve = []
            for frac in FRACTIONS:
                if frac == 1.0:
                    m = model
                else:
                    m = train_benchmark(s, a, s2, device, epochs=args.epochs, frac=frac)
                st = torch.tensor(ts[:3000], device=device)
                at = torch.tensor(ta[:3000], device=device)
                pred, _ = m.predict_torch(st, at)
                curve.append((frac, float(((pred.cpu().numpy() - ts2[:3000]) ** 2).mean())))
            cross = cross_condition(model, device, np.random.default_rng(5))
            diag = dataset_diagnostics(cond, seed)
            per_seed[cond][seed] = {
                "test_mse": float(mse_per_dim.mean()),
                "test_mse_base": float(mse_per_dim[BASE_DIMS].mean()),
                "test_mse_joints": float(mse_per_dim[JOINT_DIMS].mean()),
                "test_mse_per_dim": mse_per_dim.tolist(),
                "rollout": rollout,
                "curve": curve,
                "cross": cross,
                "diag": diag,
            }
            print(f"{cond} seed{seed}: test_mse={mse_per_dim.mean():.6f} "
                  f"base={mse_per_dim[BASE_DIMS].mean():.6f} "
                  f"joints={mse_per_dim[JOINT_DIMS].mean():.6f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    def agg(key):
        return {c: (float(np.mean([per_seed[c][s][key] for s in SEEDS])),
                    float(np.std([per_seed[c][s][key] for s in SEEDS])))
                for c in CONDITIONS}

    results = {
        "conditions": CONDITIONS,
        "seeds": SEEDS,
        "per_seed": per_seed,
        "test_mse": agg("test_mse"),
        "test_mse_base": agg("test_mse_base"),
        "test_mse_joints": agg("test_mse_joints"),
    }
    with open(os.path.join(RESULTS, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: results[k] for k in
                      ("test_mse", "test_mse_base", "test_mse_joints")}, indent=2))

    plot_figures(results)
    write_index(results)
    print("evaluation complete ->", RESULTS)


def plot_figures(res: dict) -> None:
    plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True,
                         "grid.alpha": 0.3, "font.size": 9})

    # --- fig 1: 1-step held-out MSE ---
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(CONDITIONS))
    for i, (cond, label) in enumerate(COND_LABELS.items()):
        vals = [res["per_seed"][cond][s]["test_mse"] for s in SEEDS]
        ax.bar(i, np.mean(vals), yerr=np.std(vals), capsize=5, color=COLORS[cond],
               alpha=0.85, label=label)
    ax.set_xticks(x, [COND_LABELS[c] for c in CONDITIONS], rotation=15)
    ax.set_ylabel("1-step MSE (test set)")
    ax.set_title("World model quality: 30 min sim data per condition")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig1_test_mse.png"), dpi=140)
    plt.close(fig)

    # --- fig 2: learning curves ---
    fig, ax = plt.subplots(figsize=(6, 4))
    for cond in CONDITIONS:
        for seed in SEEDS:
            fr = [p[0] for p in res["per_seed"][cond][seed]["curve"]]
            mv = [p[1] for p in res["per_seed"][cond][seed]["curve"]]
            ax.plot(fr, mv, color=COLORS[cond], alpha=0.25, linewidth=1)
        fm = {}
        for seed in SEEDS:
            for p in res["per_seed"][cond][seed]["curve"]:
                fm.setdefault(p[0], []).append(p[1])
        ax.plot(sorted(fm), [np.mean(fm[f]) for f in sorted(fm)],
                color=COLORS[cond], marker="o", linewidth=2, label=COND_LABELS[cond])
    ax.set_xscale("log")
    ax.set_xlabel("fraction of 30-min dataset")
    ax.set_ylabel("1-step MSE (test set)")
    ax.set_title("Data efficiency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig2_learning_curves.png"), dpi=140)
    plt.close(fig)

    # --- fig 3: rollout error vs horizon ---
    fig, ax = plt.subplots(figsize=(6, 4))
    for cond in CONDITIONS:
        for seed in SEEDS:
            ro = res["per_seed"][cond][seed]["rollout"]
            ax.plot([p[0] for p in ro], [p[1] for p in ro], color=COLORS[cond],
                    alpha=0.25, linewidth=1)
        hm = {h: [] for h in (1, 2, 5, 10, 20, 50, 100)}
        for seed in SEEDS:
            for h, v in res["per_seed"][cond][seed]["rollout"]:
                hm[h].append(v)
        ax.plot(sorted(hm), [np.mean(hm[h]) for h in sorted(hm)],
                color=COLORS[cond], marker="o", linewidth=2, label=COND_LABELS[cond])
    ax.set_xscale("log")
    ax.set_xlabel("rollout horizon (20 ms steps)")
    ax.set_ylabel("open-loop MSE")
    ax.set_title("Multi-step prediction error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig3_rollout.png"), dpi=140)
    plt.close(fig)

    # --- fig 4: cross-condition matrix ---
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for i, cond in enumerate(CONDITIONS):
        ax = axes[i]
        mat = np.zeros((len(CONDITIONS), len(SEEDS)))
        for j, cond2 in enumerate(CONDITIONS):
            for k, seed in enumerate(SEEDS):
                mat[j, k] = res["per_seed"][cond][seed]["cross"][cond2]
        im = ax.imshow(mat, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(SEEDS)), [f"s{s}" for s in SEEDS])
        ax.set_yticks(range(len(CONDITIONS)), [COND_LABELS[c] for c in CONDITIONS])
        ax.set_title(f"trained on: {COND_LABELS[cond]}")
        for j in range(mat.shape[0]):
            for k in range(mat.shape[1]):
                ax.text(k, j, f"{mat[j, k]:.4f}", ha="center", va="center",
                        color="white", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Cross-condition 1-step MSE (rows: eval dataset)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig4_cross_condition.png"), dpi=140)
    plt.close(fig)

    # --- fig 5: diagnostics ---
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, key, title in zip(
            axes, ["falls", "coverage", "torque_std"],
            ["falls per run", "state coverage (mean dim var)", "torque std (Nm)"]):
        for i, cond in enumerate(CONDITIONS):
            vals = [res["per_seed"][cond][s]["diag"][key] for s in SEEDS]
            ax.bar(i, np.mean(vals), yerr=np.std(vals), capsize=5, color=COLORS[cond])
        ax.set_xticks(range(3), [COND_LABELS[c] for c in CONDITIONS], rotation=15)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig5_diagnostics.png"), dpi=140)
    plt.close(fig)

    # --- fig 6: per-dimension 1-step MSE (mean over seeds) ---
    fig, ax = plt.subplots(figsize=(8, 4))
    per_dim = {}
    for cond in CONDITIONS:
        per_dim[cond] = np.mean([np.array(res["per_seed"][cond][s]["test_mse_per_dim"])
                                 for s in SEEDS], axis=0)
    w = 0.28
    x = np.arange(STATE_DIM)
    for i, cond in enumerate(CONDITIONS):
        ax.bar(x + (i - 1) * w, per_dim[cond], w, color=COLORS[cond],
               label=COND_LABELS[cond])
    ax.axvline(9.5, color="k", linestyle="--", linewidth=1)
    ax.text(4.5, ax.get_ylim()[1] * 0.95, "base", ha="center")
    ax.text(22, ax.get_ylim()[1] * 0.95, "joints", ha="center")
    ax.set_xlabel("state dimension")
    ax.set_ylabel("1-step MSE (test set)")
    ax.set_title("Per-dimension prediction error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig6_per_dim.png"), dpi=140)
    plt.close(fig)


def write_index(res: dict) -> None:
    rows = []
    for cond in CONDITIONS:
        m, s = res["test_mse"][cond]
        rows.append(
            f"<tr><td>{COND_LABELS[cond]}</td><td>{m:.6f}</td><td>{s:.6f}</td></tr>"
        )
    html = f"""<!doctype html><html><head><title>dog-sim exploration benchmark</title>
<style>body{{font-family:sans-serif;margin:2em}}img{{max-width:95vw;margin:1em 0}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:.4em 1em}}</style>
</head><body>
<h1>World model benchmark: 30 min sim data per exploration strategy</h1>
<h2>1-step test MSE (mean ± std over 3 seeds)</h2>
<table><tr><th>condition</th><th>mean</th><th>std</th></tr>{''.join(rows)}</table>
<h2>Plots</h2>
<img src="fig1_test_mse.png"><br><img src="fig2_learning_curves.png"><br>
<img src="fig3_rollout.png"><br><img src="fig4_cross_condition.png"><br>
<img src="fig5_diagnostics.png"><br><img src="fig6_per_dim.png">
</body></html>"""
    with open(os.path.join(RESULTS, "index.html"), "w") as f:
        f.write(html)


if __name__ == "__main__":
    main()
