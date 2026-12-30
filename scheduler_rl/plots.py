"""Generate every figure used in the README from results/*.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"

PPO_COLOR = "#1f6fb2"
EDF_COLOR = "#d1495b"
STRESSORS = [
    ("noise", "Observation noise $\\sigma$"),
    ("spike", "Demand spike (arrival $\\times$)"),
    ("dropout", "Observation dropout $p$"),
]


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def scenario_series(eval_data: dict, stressor: str):
    """Ordered (x, PPO miss, PPO miss std, EDF miss, PPO reward, EDF reward)."""
    rows = [s for s in eval_data["scenarios"].values() if s["stressor"] == stressor]
    rows.sort(key=lambda s: s["intensity"])
    id_row = eval_data["scenarios"]["in-distribution"]
    x = ([1.0] if stressor == "spike" else [0.0]) + [s["intensity"] for s in rows]
    ppo_miss = [id_row["ppo"]["miss_rate"]] + [s["ppo"]["miss_rate"] for s in rows]
    ppo_miss_std = [id_row["ppo"]["miss_rate_seed_std"]] + [
        s["ppo"]["miss_rate_seed_std"] for s in rows
    ]
    edf_miss = [id_row["edf"]["miss_rate"]] + [s["edf"]["miss_rate"] for s in rows]
    ppo_rew = [id_row["ppo"]["reward"]] + [s["ppo"]["reward"] for s in rows]
    edf_rew = [id_row["edf"]["reward"]] + [s["edf"]["reward"] for s in rows]
    return x, (ppo_miss, ppo_miss_std, edf_miss, ppo_rew, edf_rew)


def plot_training_curve(data: dict) -> None:
    total = data["total_timesteps"]
    grid = np.linspace(0, total, 250)
    curves = []
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for seed, records in data["curves"].items():
        ts = np.array([r[0] for r in records], dtype=float)
        rs = np.array([r[1] for r in records], dtype=float)
        interp = np.interp(grid, ts, rs)
        curves.append(interp)
        ax.plot(grid, interp, color=PPO_COLOR, alpha=0.25, lw=1)
    curves = np.array(curves)
    mean, std = curves.mean(axis=0), curves.std(axis=0)
    ax.plot(grid, mean, color=PPO_COLOR, lw=2.2, label="PPO mean (3 seeds)")
    ax.fill_between(
        grid, mean - std, mean + std, color=PPO_COLOR, alpha=0.22, label="±1 std across seeds"
    )
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Mean episode reward (per rollout)")
    ax.set_title("PPO training reward curve")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "training_reward_curve.png", dpi=150)
    plt.close(fig)


def plot_id_comparison(eval_data: dict) -> None:
    row = eval_data["scenarios"]["in-distribution"]
    panels = [
        ("reward", "Mean episode reward", "{:.1f}"),
        ("miss_rate", "Miss rate (missed / arrived)", "{:.3f}"),
        ("failure_rate", "Failure rate (≥1 miss / episode)", "{:.2f}"),
        ("reject_rate", "Reject rate (queue overflow)", "{:.3f}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6))
    for ax, (key, label, fmt) in zip(axes, panels):
        ppo_v, edf_v = row["ppo"][key], row["edf"][key]
        bars = ax.bar(["PPO", "EDF"], [ppo_v, edf_v], color=[PPO_COLOR, EDF_COLOR], width=0.6)
        ax.set_title(label, fontsize=9)
        for bar, v in zip(bars, [ppo_v, edf_v]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.grid(alpha=0.3, axis="y")
        ax.margins(y=0.18)
    fig.suptitle("In-distribution performance: PPO vs. EDF heuristic", y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOTS / "id_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_degradation(eval_data: dict, stressor: str, xlabel: str, fname: str) -> None:
    x, (ppo_miss, ppo_miss_std, edf_miss, ppo_rew, edf_rew) = scenario_series(
        eval_data, stressor
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    ax.errorbar(
        x, ppo_miss, yerr=ppo_miss_std, marker="o", capsize=3, color=PPO_COLOR, lw=2,
        label="PPO (mean ± std, 3 seeds)",
    )
    ax.plot(x, edf_miss, marker="s", color=EDF_COLOR, lw=2, label="EDF heuristic")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Miss rate (missed / arrived)")
    ax.set_title("Robustness: missed deadlines")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(x, ppo_rew, marker="o", color=PPO_COLOR, lw=2, label="PPO")
    ax.plot(x, edf_rew, marker="s", color=EDF_COLOR, lw=2, label="EDF heuristic")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean episode reward")
    ax.set_title("Reward under stress")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / fname, dpi=150)
    plt.close(fig)


def plot_overview(eval_data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    for ax, (key, xlabel) in zip(axes, STRESSORS):
        x, (ppo_miss, ppo_miss_std, edf_miss, _, _) = scenario_series(eval_data, key)
        ax.errorbar(
            x, ppo_miss, yerr=ppo_miss_std, marker="o", capsize=3, color=PPO_COLOR, lw=2,
            label="PPO (3 seeds)",
        )
        ax.plot(x, edf_miss, marker="s", color=EDF_COLOR, lw=2, label="EDF heuristic")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Miss rate (missed / arrived)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Degradation under out-of-distribution stress (no retraining)", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS / "degradation_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    eval_data = load("eval.json")
    curve_data = load("training_curves.json")

    plot_training_curve(curve_data)
    plot_id_comparison(eval_data)
    plot_degradation(eval_data, "noise", "Observation noise $\\sigma$", "degradation_noise.png")
    plot_degradation(eval_data, "spike", "Demand spike (arrival $\\times$)", "degradation_spike.png")
    plot_degradation(eval_data, "dropout", "Observation dropout $p$", "degradation_dropout.png")
    plot_overview(eval_data)
    print(f"wrote {len(list(PLOTS.glob('*.png')))} figures to {PLOTS}")


if __name__ == "__main__":
    main()
