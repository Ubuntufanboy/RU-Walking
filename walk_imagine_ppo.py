#!/usr/bin/env python3
"""Train the G1 walking policy with brax PPO entirely against ``WalkImaginedEnv`` (a learned
world model) instead of real MJX physics -- see ``walk_train.py`` for the real-physics twin this
mirrors. Writes the exact same ``config.json``/``params.pkl`` schema (plus ``source:
"imagination"``), so ``walk_policy.PPOWalker``, ``walk_rollout.py`` and ``walk_video.py`` work on
the resulting policy unmodified.

Imagined steps are just MLP forward passes (no MuJoCo/Warp contacts), so this can run at a much
higher env count than the real-physics 4096-env Warp ceiling, and needs no domain randomization
(there is no ``mjx_model`` to randomize -- the world model already blurs unmodeled physics into
its own predictive uncertainty).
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

import walk_imagine_env as wie
import walk_mjx_env as we
import walk_model as wm
from walk_train import network_kwargs

PRESETS = {
    "smoke": dict(num_timesteps=2_000, num_evals=2, episode_length=24, num_envs=8, batch_size=8,
                  num_minibatches=2, unroll_length=8, num_updates_per_batch=2, num_eval_envs=8,
                  policy_hidden=(64, 64), value_hidden=(64, 64)),
    # Imagined steps are cheap MLP forward passes -- no Warp collision scratch, so envs can go
    # much higher than the real-physics 4096-env ceiling.
    "gpu": dict(num_timesteps=300_000_000, num_evals=20, episode_length=48, num_envs=32768,
               batch_size=1024, num_minibatches=32, unroll_length=24, num_updates_per_batch=4,
               num_eval_envs=1024, policy_hidden=(512, 256, 128), value_hidden=(512, 256, 128)),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="smoke")
    ap.add_argument("--wm", default=os.path.join(wm.HERE, "results_walk", "worldmodel", "run0", "model.npz"))
    ap.add_argument("--babble", default=os.path.join(wm.HERE, "results_walk", "babble", "run0", "data.npz"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-timesteps", type=int, default=None)
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--num-evals", type=int, default=None)
    ap.add_argument("--episode-length", type=int, default=None,
                    help="shorter -> episodes branch from a real (ground-truth) babble buffer row "
                         "more often, bounding how far compounding world-model error can drift "
                         "before the policy is reset to a real state (MBPO-style short rollouts)")
    ap.add_argument("--lambda-disagree", type=float, default=0.05)
    ap.add_argument("--all-starts", action="store_true",
                    help="branch episodes from any non-fall buffer row, not just upright ones "
                         "(the approved plan's original 'uniform over the buffer' reset; off by "
                         "default because babble is mostly toppling on this terrain, so most "
                         "episodes would start already falling -- see project-walk-imagine memory)")
    ap.add_argument("--restore", default=None, help="orbax checkpoint dir to resume from")
    args = ap.parse_args()

    p = dict(PRESETS[args.preset])
    for k in ("num_timesteps", "num_envs", "num_evals", "episode_length"):
        if getattr(args, k) is not None:
            p[k] = getattr(args, k)
    out = os.path.abspath(args.out or os.path.join(wm.HERE, "results_walk", "imagine_ppo", args.preset))
    os.makedirs(out, exist_ok=True)
    print(f"devices: {jax.devices()}  preset: {args.preset}  out: {out}", flush=True)
    print(json.dumps(p), flush=True)

    cfg = we.default_config()
    upright_only = not args.all_starts
    env = wie.WalkImaginedEnv(args.wm, args.babble, config=cfg, lambda_disagree=args.lambda_disagree,
                              buffer_upright_only=upright_only)
    eval_env = wie.WalkImaginedEnv(args.wm, args.babble, config=cfg, lambda_disagree=args.lambda_disagree,
                                   buffer_upright_only=upright_only)

    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump({"preset": args.preset, "source": "imagination", "wm": os.path.abspath(args.wm),
                   "babble": os.path.abspath(args.babble), "buffer_upright_only": upright_only,
                   "lambda_disagree": args.lambda_disagree, "ppo": p, "env": cfg.to_dict(),
                   "obs_layout": we.OBS_LAYOUT,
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
              f"ep len {m.get('eval/avg_episode_length', float('nan')):6.1f}  "
              f"disagree {m.get('eval/episode_disagreement', float('nan')):8.3f}  "
              f"t {m['wall_s']:.0f}s", flush=True)

    def save_policy(step, make_policy, params):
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
        randomization_fn=None, wrap_env_fn=functools.partial(wrapper.wrap_for_brax_training, full_reset=True),
        save_checkpoint_path=os.path.join(out, "checkpoints"), restore_checkpoint_path=args.restore,
    )
    _, params, metrics = train_fn(environment=env, eval_env=eval_env, progress_fn=progress,
                                  policy_params_fn=save_policy)
    brax_model.save_params(os.path.join(out, "params.pkl"), params)
    total = times[-1] - times[0]
    print(f"done: jit+first eval {times[1] - times[0]:.0f}s, total {total:.0f}s -> {out}/params.pkl", flush=True)


if __name__ == "__main__":
    main()
