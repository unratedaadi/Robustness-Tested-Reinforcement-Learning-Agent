"""Rule-based baseline policies for the ServerSchedulerEnv.

The baseline is a clean, explainable heuristic: **Earliest Deadline First**
(EDF) — always serve the active job with the smallest time-to-deadline,
breaking ties by priority. It is the classic real-time scheduling rule and a
strong, transparent benchmark.

Both policies act on the *observation vector* (not the hidden env state), so
they are evaluated under exactly the same information constraints — including
sensor noise and dropped updates — as the RL agent.
"""
from __future__ import annotations

import numpy as np

from scheduler_env import FEAT_ACTIVE, FEAT_DEADLINE, FEAT_PRIORITY, N_JOB_FEATURES


def edf_action(obs: np.ndarray, max_jobs: int) -> int:
    """Earliest Deadline First (priority tie-break) -> action index.

    Returns `max_jobs` (the idle action) when no job appears active.
    """
    obs = np.asarray(obs)
    best_idx, best_key = -1, None
    for i in range(max_jobs):
        b = i * N_JOB_FEATURES
        if obs[b + FEAT_ACTIVE] < 0.5:
            continue
        key = (obs[b + FEAT_DEADLINE], -obs[b + FEAT_PRIORITY])
        if best_key is None or key < best_key:
            best_idx, best_key = i, key
    return max_jobs if best_idx < 0 else best_idx
