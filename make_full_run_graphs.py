#!/usr/bin/env python3
"""Plot performance-over-steps for the full 128-question GRPO run.

Reads (read-only):
- runs/v2_full_local/metrics.jsonl   (per-window training metrics)
- runs/v2_full_local/summary.json    (run totals, if finished)
- runs/v2_full_eval_step*/results.json (greedy validation accuracy per snapshot)

Writes graphs/full_run_performance_over_steps.png
"""

import glob
import json
import os
import re

os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib_cache"))
os.makedirs(".matplotlib_cache", exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {
    "blue": "#3a86ff", "green": "#2a9d8f", "purple": "#6a4c93",
    "orange": "#e76f51", "red": "#d62828", "teal": "#264653",
    "gray": "#6c757d", "gold": "#f4a261",
}

VRAM_LIMIT_MB = 8573157376 / 1e6


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def collect_eval_points():
    """step -> (accuracy, n) from greedy validation evals."""
    points = {}
    for path in glob.glob("runs/v2_full_eval_step*/results.json"):
        m = re.search(r"step(\d+)", path)
        if not m:
            continue
        step = int(m.group(1))
        res = load_json(path)
        acc = res.get("accuracy", res.get("pass_at_1", res.get("correct_rate")))
        n = res.get("test_size", res.get("n_examples", res.get("num_examples")))
        if acc is not None:
            key = (step, "full" in path)
            points[step] = (float(acc), n)
    return points


def main():
    metrics = [json.loads(l) for l in open("runs/v2_full_local/metrics.jsonl")]
    ups = [m for m in metrics if m.get("event") == "optimizer_update"]
    evals = collect_eval_points()

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    fig.suptitle(
        "Full GRPO run (128 questions, FP16x128, matched sampling, Dr. GRPO, LR 3e-6)\n"
        "performance over optimizer steps: greedy validation accuracy vs training-window metrics",
        fontsize=13, fontweight="bold")

    # (a) held-out accuracy per evaluated snapshot
    ax = axes[0][0]
    if evals:
        steps = sorted(evals)
        accs = [evals[s][0] for s in steps]
        ax.plot(steps, accs, color=COLORS["green"], marker="o", linewidth=2, markersize=7,
                label="greedy val accuracy (32 examples)")
        for s, a in zip(steps, accs):
            ax.annotate(f"{a:.3f}", (s, a), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("accuracy")
    else:
        ax.text(0.5, 0.5, "no evaluation results yet", ha="center", va="center",
                transform=ax.transAxes, color=COLORS["gray"])
    ax.set_title("Held-out validation accuracy per snapshot (greedy)")
    ax.set_xlabel("optimizer step")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # (b) training mean reward per window
    ax = axes[0][1]
    xs = [m["optimizer_step"] for m in ups]
    ax.plot(xs, [m["mean_reward"] for m in ups], color=COLORS["blue"], marker="o",
            linewidth=2, label="window mean reward (train)")
    if evals:
        steps = sorted(evals)
        ax.plot(steps, [evals[s][0] for s in steps], color=COLORS["green"], marker="s",
                linewidth=2, linestyle="--", label="held-out val accuracy")
    ax.set_title("Reward per window vs held-out accuracy")
    ax.set_xlabel("optimizer step (window of 32 completions)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # (c) loss and grad norm per window
    ax = axes[1][0]
    ax.plot(xs, [m["loss"] for m in ups], color=COLORS["purple"], marker="o",
            linewidth=2, label="window loss")
    ax.set_title("Window loss")
    ax.set_xlabel("optimizer step")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(xs, [m["grad_norm_raw"] for m in ups], color=COLORS["orange"], marker="^",
             linewidth=1.8, linestyle=":", label="grad norm raw")
    ax2.set_ylabel("grad norm (raw)", color=COLORS["orange"])
    ax2.axhline(1.0, color=COLORS["red"], linestyle="--", linewidth=1)
    ax2.text(0.02, 1.05, "clip=1.0", color=COLORS["red"], fontsize=8, transform=ax2.get_yaxis_transform())
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="best")

    # (d) rollout alignment + VRAM per window
    ax = axes[1][1]
    ax.plot(xs, [m.get("rollout_logp_mae") for m in ups], color=COLORS["teal"], marker="o",
            linewidth=2, label="rollout log-prob MAE (nats)")
    ax.set_title("Rollout/scoring alignment and driver memory")
    ax.set_xlabel("optimizer step")
    ax.set_yscale("log")
    ax.set_ylim(1.4e-3, 4e-3)
    ax.grid(True, which="both", alpha=0.3)
    ax2 = ax.twinx()
    mem = [m["window_gpu_peak_driver_mb"] for m in ups]
    ax2.plot(xs, mem, color=COLORS["gray"], marker="s", linewidth=1.8, linestyle=":",
             label="peak driver MB")
    ax2.axhline(VRAM_LIMIT_MB, color=COLORS["red"], linestyle="--", linewidth=1.2)
    ax2.text(0.02, VRAM_LIMIT_MB * 1.01, f"limit {VRAM_LIMIT_MB:.0f} MB",
             color=COLORS["red"], fontsize=8, transform=ax2.get_yaxis_transform())
    ax2.set_ylabel("peak driver MB", color=COLORS["gray"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="best")

    fig.text(0.5, 0.01,
             "Training: runs/v2_full_local/metrics.jsonl · Evals: runs/v2_full_eval_step*/results.json "
             "(greedy, 32 validation examples, ≤512 new tokens)",
             ha="center", fontsize=9, color=COLORS["gray"])
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    out = "graphs/full_run_performance_over_steps.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)
    print("eval points:", {s: evals[s] for s in sorted(evals)})


if __name__ == "__main__":
    main()