"""Out-of-distribution (OOD) scenario generator + observation-corruption wrappers.

A `Scenario` describes one stress condition. Three independent stressors are
supported, applied *without retraining*:

  * `noise_sigma`   — i.i.d. Gaussian noise added to every observation field
                     (simulates sensor / reporting error).
  * `arrival_scale` — multiplies the Poisson arrival rate (simulates sudden
                     demand spikes / disruptions, 2x-3x).
  * `drop_prob`     — per-field observation dropout: a dropped field keeps the
                     value last reported (simulates delayed / missing state
                     updates, 10-20%).

`build_env` stacks the wrappers on top of the base environment. The wrappers
corrupt the observation *after* the env produces it, so both the PPO policy
and the EDF heuristic see the same degraded information.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import gymnasium as gym
import numpy as np

from scheduler_env import SchedulerConfig, ServerSchedulerEnv


@dataclass(frozen=True)
class Scenario:
    """One evaluation condition (in-distribution when all fields are default)."""

    name: str
    noise_sigma: float = 0.0
    arrival_scale: float = 1.0
    drop_prob: float = 0.0

    @property
    def stressor(self) -> str:
        if self.noise_sigma > 0:
            return "noise"
        if self.arrival_scale > 1.0:
            return "spike"
        if self.drop_prob > 0:
            return "dropout"
        return "id"

    @property
    def intensity(self) -> float:
        if self.stressor == "noise":
            return self.noise_sigma
        if self.stressor == "spike":
            return self.arrival_scale
        if self.stressor == "dropout":
            return self.drop_prob
        return 0.0


class ObservationNoise(gym.ObservationWrapper):
    """Adds i.i.d. Gaussian noise to every observation field."""

    def __init__(self, env: gym.Env, sigma: float, rng: np.random.Generator):
        super().__init__(env)
        self.sigma = float(sigma)
        self.rng = rng

    def observation(self, observation: np.ndarray) -> np.ndarray:
        if self.sigma <= 0:
            return observation
        noisy = observation + self.rng.normal(0.0, self.sigma, size=observation.shape)
        return noisy.astype(np.float32)


class ObservationDropout(gym.ObservationWrapper):
    """Randomly withholds observation fields (delayed / missing state updates).

    Each field is independently dropped with probability `p_drop`; a dropped
    field keeps the value that was last reported, mimicking a stale update.
    """

    def __init__(self, env: gym.Env, p_drop: float, rng: np.random.Generator):
        super().__init__(env)
        self.p_drop = float(p_drop)
        self.rng = rng
        self._last: Optional[np.ndarray] = None

    def observation(self, observation: np.ndarray) -> np.ndarray:
        if self.p_drop <= 0:
            return observation
        if self._last is None or self._last.shape != observation.shape:
            self._last = observation.copy()
            return observation
        update = self.rng.random(observation.shape) >= self.p_drop
        out = np.where(update, observation, self._last)
        self._last = out.astype(np.float32)
        return out.astype(np.float32)


def build_env(
    scenario: Scenario,
    base_cfg: Optional[SchedulerConfig] = None,
    seed: int = 0,
) -> gym.Env:
    """Construct a (possibly corrupted) environment for one scenario."""
    cfg = replace(base_cfg or SchedulerConfig(), arrival_scale=scenario.arrival_scale)
    env = ServerSchedulerEnv(cfg)
    env = ObservationNoise(env, scenario.noise_sigma, np.random.default_rng(seed))
    env = ObservationDropout(env, scenario.drop_prob, np.random.default_rng(seed + 1))
    return env


def build_scenarios() -> list[Scenario]:
    """The full evaluation suite: in-distribution + three OOD sweeps."""
    scenarios = [Scenario("in-distribution")]
    for sigma in [0.05, 0.10, 0.15, 0.25, 0.40]:
        scenarios.append(Scenario(f"noise-{sigma:.2f}", noise_sigma=sigma))
    for scale in [1.5, 2.0, 2.5, 3.0]:
        scenarios.append(Scenario(f"spike-{scale:.1f}x", arrival_scale=scale))
    for p in [0.10, 0.20, 0.30]:
        scenarios.append(Scenario(f"dropout-{p:.2f}", drop_prob=p))
    return scenarios
