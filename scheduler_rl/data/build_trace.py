"""Build the empirical workload model from the Google Borg cluster trace.

Source: clusterdata-2011-2 (Wilkes & Reiss, Google, 2011), task_events
shards, https://github.com/google/cluster-data (CC-BY 4.0).

Pipeline
--------
1. Stream `data/raw/task_events/part-*.csv.gz` shards (chronological chunks
   covering ~28h of the 29-day trace).
2. Subsample 2% of jobs by job-ID (hash mod 50) — keeps whole task lifecycles
   while bounding memory. All downstream distributions come from this sample.
3. For each task: submit time (event 0), schedule time (event 1), finish time
   (event 4), priority, scheduling class, CPU/memory requests.
4. Emit `data/trace.npz` (empirical distributions consumed by the env) and
   `data/trace_stats.json` (human-readable summary).

Field mapping into the scheduler environment (documented in README):
  * arrivals  — real per-minute task-submit counts (shape/burstiness kept
    verbatim; a single global scale factor adapts the load to one server).
  * proc_time — wall-clock runtime of *completed* tasks (schedule -> finish),
    clipped and converted to env steps (1 step = 1 minute).
  * priority  — real Borg priorities 0-11 bucketed into 5 tiers
    ({0,1}->1 "free", {2-4}->2, {5,6}->3, {7,8}->4, {9,10,11}->5 "production"),
    sampled from the empirical histogram (strongly skewed, as in the trace).
  * deadline  — the trace contains no user deadlines; an SLA multiplier
    k ~ {2,3,5,8} (uniform) is drawn per job and slack = k * proc_time + 1.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RAW_DIR = Path(__file__).resolve().parent / "raw"
OUT_DIR = Path(__file__).resolve().parent
JOB_MODULUS = 50          # 2% job sample
PRIORITY_MAP = {0: 1, 1: 1, 2: 2, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 4, 9: 5, 10: 5, 11: 5}
SLACK_MULTS = np.array([2.0, 3.0, 5.0, 8.0])   # SLA multipliers for derived deadlines
STEP_SECONDS = 60.0       # one env step = one minute of trace time
PROC_CLIP = (1, 30)       # proc_time steps after conversion (60s .. 30 min)


def keep_job(job_id: str) -> bool:
    return int(job_id) % JOB_MODULUS == 0


def parse_shard(path: Path):
    """Yield task-lifecycle records from one shard."""
    tasks: dict[tuple, dict] = defaultdict(dict)
    for line in gzip.open(path, "rt"):
        f = line.rstrip("\n").split(",")
        try:
            ts = int(f[0])
            job = int(f[2]); idx = int(f[3]); ev = int(f[5])
        except (ValueError, IndexError):
            continue  # header / malformed row
        if not keep_job(job):
            continue
        rec = tasks.setdefault((job, idx), {})
        if ev == 0 and "submit" not in rec:
            rec["submit"] = ts
            rec["sched_class"] = f[7]
        elif ev == 1 and "sched" not in rec:
            rec["sched"] = ts
            rec["sched_class"] = f[7]
        elif ev == 4 and "finish" not in rec:
            rec["finish"] = ts
        elif ev in (2, 5, 6) and "finish" not in rec:
            rec["killed"] = ts
        if f[8]:
            rec["priority"] = int(f[8])
        if f[9]:
            rec["cpu"] = float(f[9])
        if f[10]:
            rec["mem"] = float(f[10])
    for (job, idx), rec in tasks.items():
        if "submit" in rec:
            yield job, idx, rec


def main() -> None:
    shards = sorted(RAW_DIR.glob("*.csv.gz"))
    if not shards:
        sys.exit("no raw shards found — download them first (see README)")

    arrivals_per_min: Counter[int] = Counter()      # minute-of-trace -> submits in sample
    durations: list[int] = []                       # completed-task runtimes, seconds
    prios: Counter[int] = Counter()                 # Borg priority of submitted tasks
    sched_classes: Counter[int] = Counter()
    cpu_req, mem_req = [], []
    n_tasks = n_completed = n_killed = 0
    t_min, t_max = None, None

    for path in shards:
        for _job, _idx, rec in parse_shard(path):
            n_tasks += 1
            ts = rec["submit"]
            t_min = ts if t_min is None else min(t_min, ts)
            t_max = ts if t_max is None else max(t_max, ts)
            arrivals_per_min[(ts - t_min) // 60_000_000] += 1
            prios[rec.get("priority", 0)] += 1
            sched_classes[rec.get("sched_class", 0)] += 1
            if rec.get("cpu") is not None:
                cpu_req.append(rec["cpu"])
            if rec.get("mem") is not None:
                mem_req.append(rec["mem"])
            if "finish" in rec and "sched" in rec and rec["finish"] > rec["sched"]:
                durations.append(round((rec["finish"] - rec["sched"]) / 1e6))
                n_completed += 1
            elif "killed" in rec:
                n_killed += 1

    # ---- arrivals: real per-minute counts, converted to env steps (1 min) ----
    n_bins = max(arrivals_per_min) + 1
    counts = np.array([arrivals_per_min.get(i, 0) for i in range(n_bins)], dtype=np.float64)
    counts *= 1.0 / JOB_MODULUS                     # de-sample: true counts per minute
    # Trim the trailing partial bin window and normalise to a clean grid.
    counts = counts[: (len(counts) // 300) * 300]

    # ---- proc times: completed tasks, seconds -> steps ----
    d = np.array(durations, dtype=np.float64)
    proc_steps = np.clip(np.round(d / STEP_SECONDS), PROC_CLIP[0], PROC_CLIP[1]).astype(int)

    # ---- priorities: empirical histogram mapped to 5 tiers ----
    tiers = np.array([PRIORITY_MAP[p] for p, c in sorted(prios.items()) for _ in range(c)])

    stats = {
        "trace": "clusterdata-2011-2 (Google Borg, May 2011), CC-BY 4.0",
        "shards_used": len(shards),
        "window_hours": round(((t_max - t_min) / 1e6) / 3600, 2),
        "job_sample": f"1/{JOB_MODULUS} of job IDs, counts re-scaled x{JOB_MODULUS}",
        "n_tasks_sampled": n_tasks,
        "n_completed": n_completed,
        "n_killed_or_evicted": n_killed,
        "priority_hist_borg": {str(k): v for k, v in sorted(prios.items())},
        "tier_hist": {int(k): int(v) for k, v in zip(*np.unique(tiers, return_counts=True))},
        "scheduling_class_hist": {str(k): v for k, v in sorted(sched_classes.items())},
        "duration_seconds": {
            "p10": float(np.percentile(d, 10)),
            "p50": float(np.percentile(d, 50)),
            "p90": float(np.percentile(d, 90)),
            "p99": float(np.percentile(d, 99)),
            "mean": float(d.mean()),
        },
        "proc_steps_after_mapping": {
            "mean": float(proc_steps.mean()),
            "hist": {int(k): int(v) for k, v in zip(*np.unique(proc_steps, return_counts=True))},
        },
        "cpu_request": {
            "p50": float(np.percentile(cpu_req, 50)),
            "p90": float(np.percentile(cpu_req, 90)),
        },
        "arrival_counts_per_minute": {
            "mean": float(counts.mean()),
            "p50": float(np.percentile(counts, 50)),
            "p90": float(np.percentile(counts, 90)),
            "max": float(counts.max()),
            "burstiness_p90_over_p50": float(np.percentile(counts, 90) / max(np.percentile(counts, 50), 1e-9)),
        },
    }

    np.savez_compressed(
        OUT_DIR / "trace.npz",
        arrival_counts=counts,
        proc_times=proc_steps.astype(np.int64),
        priorities=tiers.astype(np.int64),
        slack_mults=SLACK_MULTS,
    )
    (OUT_DIR / "trace_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
