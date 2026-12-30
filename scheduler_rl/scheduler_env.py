"""Dynamic Task/Server Scheduler — a compact Gymnasium environment.

A single server processes a queue of jobs that arrive over time (Poisson
process). Every job has a processing time, an absolute deadline and a
priority. At each step the agent picks which queued job to work on, or to
idle. The reward encourages completing high-priority jobs before their
deadline, penalises missed deadlines and queue overflow, and charges a small
holding cost for every job left waiting.

The environment is intentionally small and fast (pure NumPy, <= 16 jobs) so
that tens of thousands of episodes can be simulated for robustness testing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Observation layout: 6 features per job slot + 2 global features.
N_JOB_FEATURES = 6
FEAT_DEADLINE = 0   # deadline - t, normalised
FEAT_PRIORITY = 1   # priority / priority_max
FEAT_PROC = 2       # remaining processing time / proc_scale
FEAT_WAIT = 3       # time spent in the queue / wait_scale
FEAT_ACTIVE = 4     # 1.0 if the slot holds a job
FEAT_SERVING = 5    # 1.0 if this is the job the server is currently working on
N_GLOBAL = 2        # [n_active / max_jobs, t / episode_len]


@dataclass
class SchedulerConfig:
    """Hyper-parameters of the scheduling problem."""

    max_jobs: int = 16            # queue capacity
    episode_len: int = 300        # steps per episode
    arrival_rate: float = 0.15    # mean jobs per step (Poisson baseline mode)
    proc_min: int = 2
    proc_max: int = 8
    slack_min: int = 6            # deadline = arrival + slack
    slack_max: int = 30
    priority_max: int = 5

    on_time_reward: float = 1.0    # multiplied by job priority
    miss_penalty: float = -2.0     # multiplied by job priority
    holding_cost: float = -0.02    # per waiting job per step
    overflow_penalty: float = -2.0  # per arrival rejected (queue full)

    # Observation normalisation constants.
    deadline_scale: float = 50.0
    proc_scale: float = 12.0
    wait_scale: float = 50.0

    # Scenario stress knob: multiplies arrival_rate (demand spike).
    arrival_scale: float = 1.0
    seed: Optional[int] = None

    # Real-workload mode (Google Borg trace; see data/build_trace.py).
    # When set, arrivals per step are Poisson(lambda * shape[bin]) where
    # `shape` is the real per-minute demand of the cell (mean-normalised),
    # and job service times / priorities / slack multipliers are drawn from
    # empirical trace distributions. `bin` advances through the trace with
    # each episode picking a random start offset.
    trace: Optional[dict] = None

    def __post_init__(self):
        if self.trace is not None:
            self.priority_max = max(self.priority_max, int(np.max(self.trace["priorities"])))


def default_config(trace_path: Optional[Path] = None) -> SchedulerConfig:
    """SchedulerConfig driven by the real Borg trace if it has been built."""
    path = trace_path or (Path(__file__).resolve().parent / "data" / "trace.npz")
    if not path.exists():
        return SchedulerConfig()  # synthetic Poisson mode
    z = np.load(path)
    counts = np.asarray(z["arrival_counts"], dtype=np.float64)
    # Winsorise extreme cell-wide batch storms: a single-server slice cannot
    # absorb 24x-mean demand waves, and episodes that are doomed regardless of
    # the policy add uncontrollable variance to training. Capping the demand
    # shape at 8x the mean keeps the real wave *timing* (burstiness p90/p50
    # stays >8x) while bounding the worst-case amplitude.
    counts = np.clip(counts, None, 8.0 * counts.mean())
    shape = counts / counts.mean()                             # mean-normalised demand shape
    trace = {
        "arrival_shape": shape.astype(np.float64),
        "proc_times": np.asarray(z["proc_times"], dtype=np.int64),
        "priorities": np.asarray(z["priorities"], dtype=np.int64),
        "slack_mults": np.asarray(z["slack_mults"], dtype=np.float64),
    }
    # Calibrated so EDF lands at ~7.5% missed deadlines in-distribution and
    # 2-3x demand spikes push the single server into overload (rho 0.9-1.35).
    cfg = SchedulerConfig(arrival_rate=0.075, trace=trace)
    return cfg


class Job:
    __slots__ = ("proc_time", "proc_remaining", "deadline", "priority", "arrival", "wait")

    def __init__(self, proc_time: int, deadline: int, priority: int, arrival: int):
        self.proc_time = proc_time
        self.proc_remaining = proc_time
        self.deadline = deadline
        self.priority = priority
        self.arrival = arrival
        self.wait = 0


class ServerSchedulerEnv(gym.Env):
    """Single-server job scheduling with deadlines and priorities.

    State: fixed-size vector describing up to `max_jobs` queued jobs.
    Action: index of the job slot to serve, or `max_jobs` (the last action)
            to idle. Selecting an empty slot is equivalent to idling.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[SchedulerConfig] = None):
        super().__init__()
        self.cfg = config or SchedulerConfig()
        self.max_jobs = self.cfg.max_jobs
        n_obs = self.max_jobs * N_JOB_FEATURES + N_GLOBAL
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.max_jobs + 1)  # last action = idle

        self.jobs: list[Job] = []
        self.t = 0
        self._served: Optional[Job] = None  # job worked on in the previous step
        self._rng = np.random.default_rng(self.cfg.seed)
        self.stats: dict = {}
        self._reset_stats()

    # ------------------------------------------------------------------ utils
    def _reset_stats(self) -> None:
        self.stats = {
            "arrived": 0,
            "completed": 0,
            "on_time": 0,
            "missed": 0,
            "rejected": 0,
        }

    def _sample_job(self) -> Job:
        c = self.cfg
        if c.trace is not None:
            tr = c.trace
            proc = int(self._rng.choice(tr["proc_times"]))
            priority = int(self._rng.choice(tr["priorities"]))
            slack = int(np.ceil(self._rng.choice(tr["slack_mults"]) * proc))
            return Job(proc, self.t + max(slack, 1), priority, self.t)
        proc = int(self._rng.integers(c.proc_min, c.proc_max + 1))
        slack = int(self._rng.integers(c.slack_min, c.slack_max + 1))
        priority = int(self._rng.integers(1, c.priority_max + 1))
        return Job(proc, self.t + slack, priority, self.t)

    def _obs(self) -> np.ndarray:
        c = self.cfg
        obs = np.zeros(self.max_jobs * N_JOB_FEATURES + N_GLOBAL, dtype=np.float32)
        for i, job in enumerate(self.jobs[: self.max_jobs]):
            b = i * N_JOB_FEATURES
            remaining = job.deadline - self.t
            obs[b + FEAT_DEADLINE] = np.clip(
                remaining, -2 * c.deadline_scale, 5 * c.deadline_scale
            ) / c.deadline_scale
            obs[b + FEAT_PRIORITY] = job.priority / c.priority_max
            obs[b + FEAT_PROC] = job.proc_remaining / c.proc_scale
            obs[b + FEAT_WAIT] = job.wait / c.wait_scale
            obs[b + FEAT_ACTIVE] = 1.0
            obs[b + FEAT_SERVING] = 1.0 if job is self._served else 0.0
        obs[-2] = len(self.jobs) / self.max_jobs
        obs[-1] = self.t / c.episode_len
        return obs

    # --------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        # Each episode starts at a random offset into the real demand trace.
        if self.cfg.trace is not None:
            n_bins = len(self.cfg.trace["arrival_shape"])
            self._bin_offset = int(self._rng.integers(0, n_bins))
        else:
            self._bin_offset = 0
        self.jobs = []
        self.t = 0
        self._served = None
        self._reset_stats()
        return self._obs(), {}

    def step(self, action):
        c = self.cfg
        self.t += 1
        reward = 0.0

        # 1) New arrivals (rejected if the queue is full).
        if c.trace is not None:
            n_bins = len(c.trace["arrival_shape"])
            shape = c.trace["arrival_shape"][(self._bin_offset + self.t - 1) % n_bins]
            n_arrivals = int(self._rng.poisson(c.arrival_rate * c.arrival_scale * shape))
        else:
            n_arrivals = int(self._rng.poisson(c.arrival_rate * c.arrival_scale))
        for _ in range(n_arrivals):
            self.stats["arrived"] += 1
            if len(self.jobs) < self.max_jobs:
                self.jobs.append(self._sample_job())
            else:
                self.stats["rejected"] += 1
                reward += c.overflow_penalty

        # 2) Serve the selected job for one time step.
        self._served = None
        if isinstance(action, (int, np.integer)) and 0 <= int(action) < len(self.jobs):
            idx = int(action)
            job = self.jobs[idx]
            job.proc_remaining -= 1
            if job.proc_remaining <= 0:
                self.jobs.pop(idx)
                self.stats["completed"] += 1
                if self.t <= job.deadline:
                    self.stats["on_time"] += 1
                    reward += c.on_time_reward * job.priority
                else:
                    self.stats["missed"] += 1
                    reward += c.miss_penalty * job.priority
            else:
                self._served = job

        # 3) Deadlines expire, waiting times accrue.
        survivors = []
        for job in self.jobs:
            job.wait += 1
            if self.t > job.deadline:
                self.stats["missed"] += 1
                reward += c.miss_penalty * job.priority
            else:
                survivors.append(job)
        self.jobs = survivors

        # 4) Holding cost for jobs still in the queue.
        reward += c.holding_cost * len(self.jobs)

        terminated = False
        truncated = self.t >= c.episode_len
        return self._obs(), float(reward), terminated, truncated, dict(self.stats)
