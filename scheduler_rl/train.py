"""Train PPO agents (3 random seeds) on the in-distribution scheduler task.

Saves one model per seed (results/ppo_seed<N>.zip) and the per-rollout reward
curves (results/training_curves.json) used for the mean +/- std training plot.
"""
from __future__ import annotations

from dataclasses import replace

import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from scheduler_env import SchedulerConfig, ServerSchedulerEnv, default_config

SEEDS = [0, 1, 2]
N_ENVS = 8



class RolloutCurveCallback(BaseCallback):
    """Records the mean episode reward at the end of every PPO rollout."""

    def __init__(self):
        super().__init__()
        self.records: list[tuple[int, float]] = []
        self._seen = 0

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self):
        monitor = self.model.get_env().envs[0]  # Monitor wrapper of env 0
        rewards = monitor.get_episode_rewards()
        new = rewards[self._seen:]
        self._seen = len(rewards)
        if new:
            self.records.append(
                (int(self.model.num_timesteps), float(np.mean(new)))
            )


def train_one(
    seed: int,
    cfg: SchedulerConfig,
    total_timesteps: int,
    out_dir: Path,
    ent_coef: float = 0.01,
    learning_rate: float = 3e-4,
    gamma: float = 0.97,
):
    env = DummyVecEnv(
        [
            (lambda i=i: Monitor(ServerSchedulerEnv(replace(cfg, seed=seed + i))))
            for i in range(N_ENVS)
        ]
    )
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        verbose=0,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        learning_rate=learning_rate,
        gamma=gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=ent_coef,
        policy_kwargs=dict(net_arch=[128, 128]),
    )
    callback = RolloutCurveCallback()
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callback)
    elapsed = time.time() - t0
    model.save(out_dir / f"ppo_seed{seed}")
    return callback.records, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = default_config()
    curves: dict[str, list] = {}

    for seed in args.seeds:
        records, elapsed = train_one(
            seed, cfg, args.steps, args.out, args.ent_coef, args.learning_rate
        )
        curves[str(seed)] = records
        final = records[-1][1] if records else float("nan")
        print(
            f"[seed {seed}] {args.steps} steps in {elapsed:.1f}s - "
            f"final rollout mean episode reward: {final:.2f}"
        )

    (args.out / "training_curves.json").write_text(
        json.dumps(
            {
                "total_timesteps": args.steps,
                "seeds": args.seeds,
                "curves": curves,
            },
            indent=2,
        )
    )
    print(f"wrote {args.out / 'training_curves.json'}")


if __name__ == "__main__":
    main()
