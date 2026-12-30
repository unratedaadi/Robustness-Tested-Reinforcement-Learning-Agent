"""Evaluate trained PPO agents vs. the EDF heuristic on OOD scenarios.

For every scenario (in-distribution + noise / spike / dropout sweeps) both
policies play the *same* episodes (identical arrival seeds and identical
observation-corruption streams), so the comparison is paired.

Writes results/eval.json with per-policy metrics:
  reward, miss_rate (missed / arrived jobs), failure_rate (episodes with at
  least one miss), reject_rate (queue overflow), completion_rate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from heuristic import edf_action
from scenario import build_env, build_scenarios
from scheduler_env import default_config

METRICS = ["reward", "miss_rate", "failure_rate", "reject_rate", "completion_rate"]


def run_policy(env, policy_fn, n_episodes: int, base_seed: int) -> dict:
    """Run `n_episodes` with a fixed policy and aggregate per-episode metrics."""
    ep_reward, ep_miss, ep_fail, ep_rej, ep_comp = [], [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=base_seed + ep)
        total = 0.0
        while True:
            action = policy_fn(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            if terminated or truncated:
                break
        arrived = max(info["arrived"], 1)
        ep_reward.append(total)
        ep_miss.append(info["missed"] / arrived)
        ep_fail.append(1.0 if info["missed"] > 0 else 0.0)
        ep_rej.append(info["rejected"] / arrived)
        ep_comp.append(info["completed"] / arrived)

    return {
        "reward": float(np.mean(ep_reward)),
        "reward_std": float(np.std(ep_reward)),
        "miss_rate": float(np.mean(ep_miss)),
        "miss_rate_std": float(np.std(ep_miss)),
        "failure_rate": float(np.mean(ep_fail)),
        "reject_rate": float(np.mean(ep_rej)),
        "completion_rate": float(np.mean(ep_comp)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--out", type=Path, default=Path("results/eval.json"))
    args = parser.parse_args()

    cfg = default_config()
    scenarios = build_scenarios()
    models = {s: PPO.load(args.models / f"ppo_seed{s}.zip", device="cpu") for s in args.seeds}

    out = {"n_episodes": args.episodes, "scenarios": {}}
    for scenario in scenarios:
        # --- EDF heuristic (same observations as the agent) ---
        env = build_env(scenario, cfg, seed=20_240)
        edf = run_policy(
            env, lambda o: edf_action(o, cfg.max_jobs), args.episodes, base_seed=777
        )

        # --- PPO, one run per training seed ---
        per_seed = []
        for seed in args.seeds:
            env_p = build_env(scenario, cfg, seed=20_240)
            model = models[seed]
            per_seed.append(
                run_policy(
                    env_p,
                    lambda o, m=model: int(m.predict(o, deterministic=True)[0]),
                    args.episodes,
                    base_seed=777,
                )
            )

        ppo = {}
        for key in METRICS:
            values = [d[key] for d in per_seed]
            ppo[key] = float(np.mean(values))
            ppo[f"{key}_seed_std"] = float(np.std(values))

        out["scenarios"][scenario.name] = {
            "stressor": scenario.stressor,
            "intensity": scenario.intensity,
            "ppo": ppo,
            "edf": edf,
            "ppo_per_seed": per_seed,
        }
        print(
            f"{scenario.name:16s} | PPO reward {ppo['reward']:8.2f}  "
            f"miss {ppo['miss_rate']:.3f}  fail {ppo['failure_rate']:.2f} | "
            f"EDF reward {edf['reward']:8.2f}  miss {edf['miss_rate']:.3f}  "
            f"fail {edf['failure_rate']:.2f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
