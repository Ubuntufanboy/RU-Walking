#!/usr/bin/env python3
"""Train the sensor-driven G1 walking policy with brax PPO on the MJX env (walk_mjx_env).

  --preset smoke   CPU sanity run: a few PPO iterations on 4 envs (MJX JAX backend)
  --preset gpu     full run on one GPU: 4096 envs, 300M steps (MJX Warp backend)

Writes <out>/params.pkl (brax params), <out>/config.json (env + network config,
read by walk_policy.PPOWalker), <out>/progress.jsonl and orbax checkpoints in
<out>/checkpoints (resumable with --restore).
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import time

import jax
import numpy as np
from brax.io import model as brax_model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground._src import wrapper

import walk_model as wm
import walk_mjx_env as we

PRESETS = {
    "smoke": dict(impl="jax", num_timesteps=240, num_evals=2, episode_length=50, num_envs=4, batch_size=4,
                  num_minibatches=2, unroll_length=10, num_updates_per_batch=2, num_eval_envs=4,
                  policy_hidden=(64, 64), value_hidden=(64, 64)),
    # 4096 envs: 8192 ran out of memory on a 40 GB A100 (64 taxel spheres -> ~10x the contacts of box feet)
    "gpu": dict(impl="warp", num_timesteps=300_000_000, num_evals=20, episode_length=1000, num_envs=4096,
                batch_size=256, num_minibatches=32, unroll_length=20, num_updates_per_batch=4, num_eval_envs=128,
                policy_hidden=(512, 256, 128), value_hidden=(512, 256, 128)),
}


def network_kwargs(p: dict) -> dict:
    return dict(policy_hidden_layer_sizes=tuple(p["policy_hidden"]), value_hidden_layer_sizes=tuple(p["value_hidden"]),
                policy_obs_key="state", value_obs_key="privileged_state")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="smoke")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-timesteps", type=int, default=None)
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--impl", default=None)
    ap.add_argument("--num-evals", type=int, default=None)
    ap.add_argument("--no-randomize", action="store_true")
    ap.add_argument("--restore", default=None, help="orbax checkpoint dir to resume from")
    args = ap.parse_args()

    p = dict(PRESETS[args.preset])
    for k in ("num_timesteps", "num_envs", "impl", "num_evals"):
        if getattr(args, k) is not None:
            p[k] = getattr(args, k)
    out = os.path.abspath(args.out or os.path.join(wm.HERE, "results_walk", "ppo", args.preset))
    os.makedirs(out, exist_ok=True)
    print(f"devices: {jax.devices()}  preset: {args.preset}  out: {out}", flush=True)
    print(json.dumps(p), flush=True)

    if p["impl"] == "warp":
        # MuJoCo Warp allocates GB-sized collision scratch every step; a pooled allocator that keeps
        # freed blocks fragments until a large allocation fails (seen after ~30-40 min). Release eagerly.
        import warp as wp
        wp.init()
        wp.set_mempool_release_threshold("cuda:0", 0)

    cfg = we.default_config()
    cfg.impl = p["impl"]
    cfg.episode_length = p["episode_length"]
    # Warp buffers are pooled over envs; ~100-150 taxel contacts per env is typical, 384 the worst case.
    # The collision scratch (naccdmax) is re-allocated every step: at 400/env it OOM'd a 46 GB L40S.
    cfg.naconmax, cfg.naccdmax = p["num_envs"] * 256, p["num_envs"] * 192
    env = we.WalkEnv(cfg)
    eval_cfg = we.default_config()
    eval_cfg.impl = p["impl"]
    eval_cfg.episode_length = p["episode_length"]
    eval_cfg.naconmax, eval_cfg.naccdmax = p["num_eval_envs"] * 256, p["num_eval_envs"] * 192
    eval_env = we.WalkEnv(eval_cfg)

    randomize = None if args.no_randomize else functools.partial(
        we.domain_randomize, taxel_geoms=env._idx.taxel_geoms, pelvis=env._idx.pelvis)
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump({"preset": args.preset, "ppo": p, "env": cfg.to_dict(), "obs_layout": we.OBS_LAYOUT,
                   "network": {k: list(v) if isinstance(v, tuple) else v for k, v in network_kwargs(p).items()},
                   "observation_size": {k: list(v) for k, v in env.observation_size.items()}}, fh, indent=1)

    log = open(os.path.join(out, "progress.jsonl"), "a")
    times = [time.monotonic()]

    def progress(step, metrics):
        times.append(time.monotonic())
        m = {k: float(v) for k, v in metrics.items() if np.ndim(v) == 0}
        m.update(step=int(step), wall_s=round(times[-1] - times[0], 1))
        log.write(json.dumps(m) + "\n")
        log.flush()
        print(f"step {step:>11,d}  eval reward {m.get('eval/episode_reward', float('nan')):9.3f}  "
              f"ep len {m.get('eval/avg_episode_length', float('nan')):6.1f}  t {m['wall_s']:.0f}s", flush=True)

    def save_policy(step, make_policy, params):
        """Keep the latest params on disk at every eval, so a crashed or timed-out job still leaves a policy."""
        brax_model.save_params(os.path.join(out, "params.pkl"), params)
        with open(os.path.join(out, "params_step.json"), "w") as fh:
            json.dump({"step": int(step)}, fh)

    train_fn = functools.partial(
        ppo.train,
        num_timesteps=p["num_timesteps"], num_evals=p["num_evals"], episode_length=p["episode_length"],
        num_envs=p["num_envs"], batch_size=p["batch_size"], num_minibatches=p["num_minibatches"],
        unroll_length=p["unroll_length"], num_updates_per_batch=p["num_updates_per_batch"],
        num_eval_envs=p["num_eval_envs"], normalize_observations=True, action_repeat=1, reward_scaling=1.0,
        discounting=0.97, learning_rate=3e-4, entropy_cost=0.005, max_grad_norm=1.0, clipping_epsilon=0.2,
        num_resets_per_eval=1, seed=args.seed,
        network_factory=functools.partial(ppo_networks.make_ppo_networks, **network_kwargs(p)),
        randomization_fn=randomize, wrap_env_fn=wrapper.wrap_for_brax_training,
        save_checkpoint_path=os.path.join(out, "checkpoints"), restore_checkpoint_path=args.restore,
    )
    _, params, metrics = train_fn(environment=env, eval_env=eval_env, progress_fn=progress,
                                  policy_params_fn=save_policy)
    brax_model.save_params(os.path.join(out, "params.pkl"), params)
    total = times[-1] - times[0]
    print(f"done: jit+first eval {times[1] - times[0]:.0f}s, total {total:.0f}s -> {out}/params.pkl", flush=True)


if __name__ == "__main__":
    main()
