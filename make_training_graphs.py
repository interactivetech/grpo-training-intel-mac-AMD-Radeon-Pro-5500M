#!/usr/bin/env python3
"""Generate training-progression graphs from recorded GRPO metrics/artifacts.

Writes PNG charts into graphs/:
- verified_training_progress.png
- smoke_resume_training_progress.png
- gsm8k_score_comparison.png
"""

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib_cache"))
os.makedirs(".matplotlib_cache", exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = "graphs"
VERIFIED_METRICS = "runs/verified_run/metrics.jsonl"
VERIFIED_SAMPLES = "runs/verified_run/training_samples.jsonl"
SMOKE_METRICS = "runs/short_run/metrics.jsonl"
SMOKE_RESUME_METRICS = "runs/short_resume/metrics.jsonl"
BASELINE_RESULTS = "runs/baseline_eval/results.json"
BASELINE_LOG = "runs/baseline_eval/eval_log.jsonl"
TRAINED_RESULTS = "runs/trained_eval/results.json"
TRAINED_LOG = "runs/trained_eval/eval_log.jsonl"

COLORS = {
    "blue": "#3a86ff",
    "green": "#2a9d8f",
    "purple": "#6a4c93",
    "orange": "#e76f51",
    "gold": "#f4a261",
    "red": "#d62828",
    "teal": "#264653",
    "gray": "#6c757d",
    "lightgray": "#b8b8b8",
    "lightblue": "#8ecae6",
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def annotate(ax, x, y, text, color="black", fontsize=9, ha="center", va="bottom"):
    ax.annotate(
        text, xy=(x, y), xytext=(0, 4), textcoords="offset points",
        ha=ha, va=va, fontsize=fontsize, color=color,
    )


def make_verified_progress(outdir):
    metrics = load_jsonl(VERIFIED_METRICS)
    summary = load_json(VERIFIED_METRICS.replace("metrics.jsonl", "summary.json"))
    samples = load_jsonl(VERIFIED_SAMPLES)
    updates = [e for e in metrics if e["event"] == "optimizer_update"]
    x = np.arange(len(updates))

    xlabels = [
        f"Update {u['optimizer_step']}\nepoch {u['epoch']}, row {u['train_row_indices'][0]}"
        for u in updates
    ]

    loss = np.array([u["loss"] for u in updates], dtype=float)
    cum_reward_rate = np.array([u["cumulative_mean_reward"] for u in updates], dtype=float)
    raw_grad = np.array([u["grad_norm_raw"] for u in updates], dtype=float)
    clipped_grad = np.array([u["grad_norm_clipped"] for u in updates], dtype=float)
    clip_coef = np.array([u["clip_coef"] for u in updates], dtype=float)
    cum_gen_tokens = np.array([u["cumulative_generated_tokens"] for u in updates], dtype=float)
    cum_scored_tokens = np.array([u["cumulative_scored_tokens"] for u in updates], dtype=float)
    cum_reward_sum = np.array([u["cumulative_reward_sum"] for u in updates], dtype=float)
    cum_reward_rate = np.array([u["cumulative_mean_reward"] for u in updates], dtype=float)

    gen_time = np.array([u["generation_time_s"] for u in updates], dtype=float)
    score_time = np.array([u["scoring_time_s"] for u in updates], dtype=float)
    opt_time = np.array([u["optimizer_update_time_s"] for u in updates], dtype=float)
    cum_training_time = np.array([u["cumulative_training_time_s"] for u in updates], dtype=float)
    cumulative_training_throughput = np.array(
        [u["cumulative_training_tokens_per_s"] for u in updates], dtype=float
    )

    # Checkpoint increments per optimizer update from checkpoint events/summary:
    # step 1 periodic save 38.7354 s; step 2 periodic save 43.7768 s + final reuse 0.0008 s.
    checkpoint_events = [e for e in metrics if e["event"] == "checkpoint"]
    ckpt_step1 = checkpoint_events[0]["save_time_s"]
    ckpt_step2 = checkpoint_events[1]["save_time_s"] + checkpoint_events[2]["save_time_s"]
    checkpoint_increment = np.array([ckpt_step1, ckpt_step2], dtype=float)
    cumulative_checkpoint = np.array([ckpt_step1, summary["cumulative_checkpoint_time_s"]], dtype=float)

    driver_mb = np.array([u["window_gpu_peak_driver_mb"] for u in updates], dtype=float)
    current_mb = np.array([u["window_gpu_peak_current_bytes"] / 1e6 for u in updates], dtype=float)
    cum_driver_mb = np.array([u["cumulative_gpu_peak_driver_mb"] for u in updates], dtype=float)
    limit_mb = summary["gpu_recommended_max_bytes"] / 1e6

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5))
    fig.suptitle(
        "Verified GRPO training progression — GSM8K subset rows 3620 & 4833, epoch 0\n"
        "BF16 policy on AMD/MPS; FP32 master weights/moments on CPU RAM; gradient checkpointing; K=4; 2 optimizer updates",
        fontsize=14, fontweight="bold",
    )

    # Panel 1: objective loss + cumulative reward rate
    ax = axes[0, 0]
    ax.plot(x, loss, marker="o", linewidth=2, color=COLORS["purple"], label="Objective loss")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_ylabel("Objective loss (TRL token-mean GRPO)", color=COLORS["purple"], fontsize=9)
    ax.tick_params(axis="y", labelcolor=COLORS["purple"], labelsize=8)
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(x, cum_reward_rate, marker="s", linewidth=2, color=COLORS["green"], label="Cumulative reward rate")
    ax2.set_ylabel("Cumulative mean reward / correct rate", color=COLORS["green"], fontsize=9)
    ax2.tick_params(axis="y", labelcolor=COLORS["green"], labelsize=8)
    ax2.set_ylim(0, 0.7)
    for i in range(len(x)):
        annotate(ax, x[i], loss[i], f"{loss[i]:.5f}", color=COLORS["purple"], fontsize=8)
        annotate(ax2, x[i], cum_reward_rate[i], f"{cum_reward_rate[i]:.2f}", color=COLORS["green"], fontsize=8)
    ax.set_title("Loss objective & cumulative reward progression", fontsize=10)
    lines1 = ax.get_lines()
    lines2 = ax2.get_lines()
    ax.legend(lines1 + lines2, [l.get_label() for l in lines1 + lines2], loc="upper left", fontsize=7)
    delta_loss = loss[-1] - loss[0]
    ax.text(0.02, 0.90, f"Δloss = {delta_loss:.6f}; cumulative reward rate 0.25 → 0.50",
            transform=ax.transAxes, fontsize=7, color="#333333")

    # Panel 2: gradient norm + clipping coefficient
    ax = axes[0, 1]
    ax.bar(x, raw_grad, color=COLORS["orange"], width=0.55, label="Raw gradient norm")
    ax.set_ylabel("Raw gradient norm", color=COLORS["orange"], fontsize=9)
    ax.tick_params(axis="y", labelcolor=COLORS["orange"], labelsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    ax2 = ax.twinx()
    ax2.plot(x, clipped_grad, marker="o", linewidth=2, color=COLORS["green"], label="Clipped gradient norm")
    ax2.plot(x, clip_coef, marker="D", linewidth=2, color=COLORS["blue"], label="Clip coefficient")
    ax2.set_ylabel("Clipped norm / clip coefficient", fontsize=9)
    ax2.set_ylim(0, 1.5)
    for i in range(len(x)):
        annotate(ax, x[i], raw_grad[i], f"{raw_grad[i]:.3f}", color=COLORS["orange"], fontsize=8)
        annotate(ax2, x[i], clip_coef[i], f"clip={clip_coef[i]:.3f}", color=COLORS["blue"], fontsize=7)
        ax.text(x[i], raw_grad[i] + 0.3, "params_with_grad=310", ha="center", fontsize=7, color="#333333")
    ax.set_title("Gradient norm & clipping progression", fontsize=10)
    lines1 = ax.get_lines()
    lines2 = ax2.get_lines()
    ax.legend(lines1 + [ax.patches[0]] + lines2,
              ["Raw gradient norm", "Raw gradient norm bars", "Clipped gradient norm ≈1.0", "Clip coefficient"],
              loc="upper right", fontsize=7)
    ax.set_ylim(0, max(raw_grad) * 1.35)

    # Panel 3: cumulative tokens + cumulative reward sum
    ax = axes[0, 2]
    ax.bar(x - 0.17, cum_gen_tokens, width=0.32, color=COLORS["lightblue"], label="Cumulative generated tokens")
    ax.bar(x + 0.17, cum_scored_tokens, width=0.32, color=COLORS["blue"], label="Cumulative scored tokens")
    ax.set_ylabel("Cumulative tokens", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    ax2 = ax.twinx()
    ax2.plot(x, cum_reward_sum, marker="s", linewidth=2, color=COLORS["gold"], label="Cumulative reward sum (correct completions)")
    ax2.set_ylabel("Reward sum / correct completions", color=COLORS["gold"], fontsize=9)
    ax2.tick_params(axis="y", labelcolor=COLORS["gold"], labelsize=8)
    ax2.set_ylim(0, 5)
    for i in range(len(x)):
        annotate(ax, x[i] - 0.17, cum_gen_tokens[i], f"{cum_gen_tokens[i]:.0f}", color=COLORS["lightblue"], fontsize=8)
        annotate(ax2, x[i], cum_reward_sum[i], f"{cum_reward_sum[i]:.0f}", color=COLORS["gold"], fontsize=8)
    ax.set_title("Cumulative tokens & correct-completion reward", fontsize=10)
    ax.legend(loc="upper left", fontsize=7)
    ax.text(0.02, 0.82, "Ground truth rule rewards: correct completion = 1.0; cumulative reward rate 0.25 → 0.50",
            transform=ax.transAxes, fontsize=7, color="#333333")

    # Panel 4: training phase timing + cumulative throughput
    ax = axes[1, 0]
    width = 0.5
    ax.bar(x, gen_time, width=width, color=COLORS["green"], label="Generation")
    ax.bar(x, score_time, width=width, bottom=gen_time, color=COLORS["blue"], label="Scoring backward")
    ax.bar(x, opt_time, width=width, bottom=gen_time + score_time, color=COLORS["orange"], label="Optimizer update")
    ax.bar(x, checkpoint_increment, width=width, bottom=gen_time + score_time + opt_time,
           color=COLORS["gray"], label="Checkpoint save increment")
    ax.set_ylabel("Time (seconds)", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    for i in range(len(x)):
        total = gen_time[i] + score_time[i] + opt_time[i] + checkpoint_increment[i]
        ax.text(x[i], total + 2, f"cumulative run={cumulative_checkpoint[i] + cum_training_time[i]:.1f} s",
                ha="center", fontsize=8, fontweight="bold")
        ax.text(x[i], gen_time[i] * 0.5, f"gen {gen_time[i]:.1f}s", ha="center", fontsize=7, color="white")
        ax.text(x[i], gen_time[i] + score_time[i] + opt_time[i] * 0.5,
                f"opt {opt_time[i]:.1f}s", ha="center", fontsize=7, color="white")
    ax2 = ax.twinx()
    ax2.plot(x, cumulative_training_throughput, marker="o", linewidth=2, color=COLORS["purple"],
             label="Cumulative training throughput")
    ax2.set_ylabel("Cumulative training throughput (tokens/s)", color=COLORS["purple"], fontsize=9)
    ax2.tick_params(axis="y", labelcolor=COLORS["purple"], labelsize=8)
    ax2.set_ylim(5, 10)
    for i in range(len(x)):
        annotate(ax2, x[i], cumulative_training_throughput[i],
                 f"{cumulative_training_throughput[i]:.2f} tok/s", color=COLORS["purple"], fontsize=8)
    ax.set_title("Training phase timing & cumulative throughput", fontsize=10)
    bars = ax.patches[:]
    ax.legend([ax.patches[0], ax.patches[len(x)], ax.patches[2 * len(x)], ax.patches[3 * len(x)], ax2.get_lines()[0]],
              ["Generation", "Scoring backward", "Optimizer update", "Checkpoint save increment", "Cumulative training throughput"],
              loc="upper left", fontsize=7)
    ax.set_ylim(0, 270)

    # Panel 5: GPU memory progression vs recommended limit
    ax = axes[1, 1]
    max_x = len(x)
    ax.bar(x - 0.15, driver_mb, width=0.3, color=COLORS["orange"], label="Window GPU driver peak")
    ax.bar(x + 0.15, current_mb, width=0.3, color=COLORS["blue"], label="Window GPU current peak")
    ax.plot(x, cum_driver_mb, marker="o", linewidth=2, color=COLORS["purple"], label="Cumulative GPU driver peak")
    ax.axhline(limit_mb, linestyle="--", linewidth=1.8, color=COLORS["red"],
               label=f"Recommended max {limit_mb:.2f} MB")
    ax.set_ylabel("GPU memory (MB decimal)", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    for i in range(len(x)):
        annotate(ax, x[i] - 0.15, driver_mb[i], f"{driver_mb[i]:.1f} MB", color=COLORS["orange"], fontsize=8)
        annotate(ax, x[i] + 0.15, current_mb[i], f"{current_mb[i]:.1f} MB", color=COLORS["blue"], fontsize=7)
    ax.set_title("GPU memory progression vs AMD/MPS limit", fontsize=10)
    ax.legend(loc="lower left", fontsize=7)
    headroom = limit_mb - cum_driver_mb[-1]
    ax.text(0.02, 0.82,
            f"within_vram_limit=true\nfinal cumulative peak {cum_driver_mb[-1]:.2f} MB\nheadroom {headroom:.2f} MB",
            transform=ax.transAxes, fontsize=8, color="#333333")
    ax.text(0.02, 0.55, "CPU optimizer state RAM ~7,152.60 MB (not GPU);\npolicy GPU weights ~1,192.10 MB",
            transform=ax.transAxes, fontsize=7, color="#333333")
    ax.set_ylim(0, limit_mb * 1.15)

    # Panel 6: per-question rewards across completions
    ax = axes[1, 2]
    rows = []
    for s in samples:
        rewards = [c["reward"] for c in s["completions"]]
        rows.append({
            "label": f"epoch {s['epoch']}, row {s['train_row_index']}",
            "correct": int(sum(rewards)),
            "incorrect": len(rewards) - int(sum(rewards)),
            "mean": s["mean_reward"],
            "cum_rate": sum(c["reward"] for c2 in samples[:len(rows) + 1] for c in c2["completions"])
            if False else None,
        })
    # cumulative reward rate from training_samples reward counts
    cum_correct = 0
    cum_completions = 0
    cum_rates = []
    for s in samples:
        rewards = [c["reward"] for c in s["completions"]]
        cum_correct += sum(rewards)
        cum_completions += len(rewards)
        cum_rates.append(cum_correct / cum_completions)
        rows[len(cum_rates) - 1]["cum_rate"] = cum_rates[-1]
    gx = np.arange(len(rows))
    labels = [r["label"] for r in rows]
    correct = np.array([r["correct"] for r in rows])
    incorrect = np.array([r["incorrect"] for r in rows])
    ax.bar(gx, correct, width=0.55, color=COLORS["green"], label="Correct completions (reward 1)")
    ax.bar(gx, incorrect, width=0.55, bottom=correct, color=COLORS["red"], label="Incorrect completions (reward 0)")
    ax.set_ylabel("Completions (group size 4)", fontsize=9)
    ax.set_xticks(gx)
    ax.set_xticklabels(labels, fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    ax.set_ylim(0, 4.4)
    ax2 = ax.twinx()
    ax2.plot(gx, cum_rates, marker="s", linewidth=2, color=COLORS["gold"], label="Cumulative reward rate")
    ax2.set_ylabel("Cumulative reward rate", color=COLORS["gold"], fontsize=9)
    ax2.tick_params(axis="y", labelcolor=COLORS["gold"], labelsize=8)
    ax2.set_ylim(0, 0.7)
    for i in range(len(gx)):
        ax.text(gx[i], 3.9, f"correct={int(correct[i])}, mean={rows[i]['mean']:.2f}",
                ha="center", fontsize=8, fontweight="bold")
        annotate(ax2, gx[i], cum_rates[i], f"{cum_rates[i]:.2f}", color=COLORS["gold"], fontsize=8)
    ax.set_title("Per-question reward progression (4 completions/group)", fontsize=10)
    ax.legend(loc="upper left", fontsize=7)
    ax2.legend(loc="lower right", fontsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(outdir, "verified_training_progress.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def make_smoke_resume_progress(outdir):
    smoke = load_jsonl(SMOKE_METRICS)
    resume = load_jsonl(SMOKE_RESUME_METRICS)
    smoke_events = [e for e in smoke if e["event"] in ("optimizer_update", "optimizer_update_skipped")]
    resume_updates = [e for e in resume if e["event"] == "optimizer_update"]
    events = smoke_events + resume_updates

    xlabels = [
        "Epoch0 row4833\nstep1 update (smoke)",
        "Epoch0 row3620\nskipped (all rewards 0)",
        "Epoch1 row4833\nstep2 update (resume)",
        "Epoch1 row3620\nstep3 update (resume)",
    ]
    x = np.arange(len(events))
    cum_loss = np.array([e["cumulative_loss_sum"] for e in events], dtype=float)
    cum_reward_rate = np.array([e["cumulative_mean_reward"] for e in events], dtype=float)
    cum_gen_tokens = np.array([e["cumulative_generated_tokens"] for e in events], dtype=float)
    cum_scored_tokens = np.array([e["cumulative_scored_tokens"] for e in events], dtype=float)
    cum_opt_steps = np.array([e["cumulative_optimizer_steps"] for e in events], dtype=float)
    cum_skipped = np.array([e["cumulative_skipped_zero_grad_updates"] for e in events], dtype=float)
    window_driver_mb = np.array([e["window_gpu_peak_driver_mb"] for e in events], dtype=float)
    window_current_mb = np.array([e["window_gpu_peak_current_bytes"] / 1e6 for e in events], dtype=float)
    cum_driver_mb = np.array([e["cumulative_gpu_peak_driver_mb"] for e in events], dtype=float)
    limit_mb = load_json("runs/short_run/summary.json")["gpu_recommended_max_bytes"] / 1e6

    update_events = [e for e in events if e["event"] == "optimizer_update"]
    update_labels = [
        "Step1 epoch0 row4833\n(smoke)",
        "Step2 epoch1 row4833\n(resume)",
        "Step3 epoch1 row3620\n(resume)",
    ]
    raw_grad = np.array([e["grad_norm_raw"] for e in update_events], dtype=float)
    clipped_grad = np.array([e["grad_norm_clipped"] for e in update_events], dtype=float)
    clip_coef = np.array([e["clip_coef"] for e in update_events], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))
    fig.suptitle(
        "Smoke stability run → checkpoint-resumed epoch progression\n"
        "Smoke epochs=1 checkpoint step_000001 resumed for epoch1 to optimizer steps 2–3; skipped zero-gradient group shown separately",
        fontsize=14, fontweight="bold",
    )

    # Panel A: cumulative loss & reward progression with skipped event highlighted
    ax = axes[0, 0]
    ax.plot(x, cum_loss, marker="o", linewidth=2.2, color=COLORS["purple"], label="Cumulative objective loss sum")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_ylabel("Cumulative objective loss sum", color=COLORS["purple"], fontsize=9)
    ax.tick_params(axis="y", labelcolor=COLORS["purple"], labelsize=8)
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(x, cum_reward_rate, marker="s", linewidth=2.2, color=COLORS["green"], label="Cumulative reward rate")
    ax2.set_ylabel("Cumulative reward rate", color=COLORS["green"], fontsize=9)
    ax2.tick_params(axis="y", labelcolor=COLORS["green"], labelsize=8)
    ax2.set_ylim(0, 0.9)
    ax.axvspan(0.5, 1.5, alpha=0.12, color=COLORS["lightgray"])
    ax.text(1, cum_loss[1] + 0.02,
            "skipped: rewards [0,0,0,0]\nparams_with_grad=0\noptimizer_step stays 1", ha="center", fontsize=7, color=COLORS["gray"])
    for i in range(len(x)):
        annotate(ax, x[i], cum_loss[i], f"{cum_loss[i]:.5f}", color=COLORS["purple"], fontsize=8)
        annotate(ax2, x[i], cum_reward_rate[i], f"{cum_reward_rate[i]:.3f}", color=COLORS["green"], fontsize=8)
    ax.set_title("Cumulative objective loss & reward rate progression", fontsize=10)
    lines1 = ax.get_lines()
    lines2 = ax2.get_lines()
    ax.legend(lines1 + lines2, [l.get_label() for l in lines1 + lines2], loc="upper left", fontsize=7)
    ax.set_ylim(-0.12, 0.15)

    # Panel B: gradients/clipping across actual optimizer updates
    ax = axes[0, 1]
    ux = np.arange(len(update_events))
    ax.bar(ux, raw_grad, color=COLORS["orange"], width=0.55, label="Raw gradient norm")
    ax.set_ylabel("Raw gradient norm", color=COLORS["orange"], fontsize=9)
    ax.tick_params(axis="y", labelcolor=COLORS["orange"], labelsize=8)
    ax.set_xticks(ux)
    ax.set_xticklabels(update_labels, fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    ax2 = ax.twinx()
    ax2.plot(ux, clipped_grad, marker="o", linewidth=2, color=COLORS["green"], label="Clipped gradient norm ≈1.0")
    ax2.plot(ux, clip_coef, marker="D", linewidth=2, color=COLORS["blue"], label="Clip coefficient")
    ax2.set_ylabel("Clipped norm / clip coefficient", fontsize=9)
    ax2.set_ylim(0, 1.4)
    for i in range(len(ux)):
        annotate(ax, ux[i], raw_grad[i], f"{raw_grad[i]:.3f}", color=COLORS["orange"], fontsize=8)
        annotate(ax2, ux[i], clip_coef[i], f"clip={clip_coef[i]:.3f}", color=COLORS["blue"], fontsize=7)
        ax.text(ux[i], raw_grad[i] + 0.25, "params_with_grad=310", ha="center", fontsize=7, color="#333333")
    ax.set_title("Gradient norm / clipping progression (3 optimizer updates)", fontsize=10)
    ax.legend([ax.patches[0], ax2.get_lines()[0], ax2.get_lines()[1]],
              ["Raw gradient norm (bars)", "Clipped gradient norm ≈1.0", "Clip coefficient"],
              loc="upper right", fontsize=7)
    ax.text(0.02, 0.03, "Skipped epoch0 row3620 group: gradients absent, params_with_grad=0, no optimizer update.",
            transform=ax.transAxes, fontsize=7, color=COLORS["gray"])
    ax.set_ylim(0, max(raw_grad) * 1.35)

    # Panel C: optimizer steps/skips and cumulative tokens
    ax = axes[1, 0]
    ax.bar(x - 0.17, cum_gen_tokens, width=0.32, color=COLORS["lightblue"], label="Cumulative generated tokens")
    ax.bar(x + 0.17, cum_scored_tokens, width=0.32, color=COLORS["blue"], label="Cumulative scored tokens")
    ax.set_ylabel("Cumulative tokens", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    ax2 = ax.twinx()
    ax2.plot(x, cum_opt_steps, marker="o", linewidth=2, color=COLORS["purple"], label="Cumulative optimizer steps")
    ax2.plot(x, cum_skipped, marker="x", linewidth=2, color=COLORS["gray"], label="Cumulative skipped zero-gradient updates")
    ax2.set_ylabel("Optimizer progress (steps / skips)", fontsize=9)
    ax2.set_ylim(-0.3, 4)
    ax2.set_yticks([0, 1, 2, 3])
    ax.axvspan(0.5, 1.5, alpha=0.12, color=COLORS["lightgray"])
    for i in range(len(x)):
        annotate(ax, x[i] - 0.17, cum_gen_tokens[i], f"{cum_gen_tokens[i]:.0f}", color=COLORS["lightblue"], fontsize=8)
        annotate(ax2, x[i], cum_opt_steps[i], f"steps={cum_opt_steps[i]:.0f}", color=COLORS["purple"], fontsize=7)
        annotate(ax2, x[i], cum_skipped[i] + 0.18, f"skipped={cum_skipped[i]:.0f}", color=COLORS["gray"], fontsize=7)
    ax.set_title("Optimizer-step / skip counts and cumulative tokens", fontsize=10)
    ax.legend(loc="upper left", fontsize=7)
    ax2.legend(loc="lower right", fontsize=7)
    ax.text(0.02, 0.80, "Optimizer steps progress 1 → 1 (skip) → 2 → 3; skipped updates stay constant after the zero-gradient group.",
            transform=ax.transAxes, fontsize=7, color="#333333")

    # Panel D: GPU memory progression vs limit
    ax = axes[1, 1]
    ax.bar(x, window_driver_mb, color=COLORS["orange"], width=0.55, label="Window GPU driver peak")
    ax.plot(x, cum_driver_mb, marker="o", linewidth=2, color=COLORS["purple"], label="Cumulative GPU driver peak")
    ax.plot(x, window_current_mb, marker="s", linewidth=2, color=COLORS["blue"], label="Window GPU current peak")
    ax.axhline(limit_mb, linestyle="--", linewidth=1.8, color=COLORS["red"],
               label=f"Recommended max {limit_mb:.2f} MB")
    ax.set_ylabel("GPU memory (MB decimal)", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    ax.axvspan(0.5, 1.5, alpha=0.12, color=COLORS["lightgray"])
    for i in range(len(x)):
        annotate(ax, x[i], window_driver_mb[i], f"{window_driver_mb[i]:.1f} MB", color=COLORS["orange"], fontsize=8)
    ax.set_title("GPU driver memory progression vs AMD/MPS limit", fontsize=10)
    ax.legend(loc="lower left", fontsize=7)
    headroom = limit_mb - cum_driver_mb[-1]
    ax.text(0.02, 0.82,
            f"within_vram_limit=true\ncumulative peak {cum_driver_mb[-1]:.2f} MB\nheadroom {headroom:.2f} MB",
            transform=ax.transAxes, fontsize=8, color="#333333")
    ax.text(0.02, 0.52, "CPU optimizer state RAM ~7,152.60 MB; policy GPU weights ~1,192.10 MB",
            transform=ax.transAxes, fontsize=7, color="#333333")
    ax.set_ylim(0, limit_mb * 1.15)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(outdir, "smoke_resume_training_progress.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def cumulative_eval_progress(log_rows):
    cum_q = 0
    cum_correct = 0
    xs = []
    ys = []
    for log in log_rows:
        cum_q += log["batch_size"]
        cum_correct += log["batch_correct"]
        xs.append(cum_q)
        ys.append(cum_correct / cum_q * 100.0)
    return np.array(xs), np.array(ys)


def make_score_comparison(outdir):
    baseline = load_json(BASELINE_RESULTS)
    trained = load_json(TRAINED_RESULTS)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    fig.suptitle(
        "GSM8K evaluation — baseline Qwen/Qwen3-0.6B vs post-training checkpoint step_000002\n"
        "Full 1,319-question test split; identical protocol (non-thinking, temp0.7/top_p0.8/top_k20/max1024, batch16, seed12345+batch_index)",
        fontsize=13, fontweight="bold",
    )

    # Left: score summary bars
    ax = axes[0]
    categories = [
        ("Primary pass@1\n(final_numeric)",
         baseline["pass_at_1_percent"], trained["pass_at_1_percent"],
         baseline["correct"], trained["correct"]),
        ("Strict-format diagnostic\n(strict_after_hash)",
         baseline["strict_format_pass_at_1_percent"], trained["strict_format_pass_at_1_percent"],
         baseline["strict_format_correct"], trained["strict_format_correct"]),
    ]
    gx = np.arange(len(categories))
    width = 0.32
    base_vals = [c[1] for c in categories]
    train_vals = [c[2] for c in categories]
    ax.bar(gx - width / 2, base_vals, width=width, color=COLORS["teal"], label="Baseline")
    ax.bar(gx + width / 2, train_vals, width=width, color=COLORS["orange"], label="Post-training checkpoint step2")
    ax.set_ylabel("Pass@1 (%)", fontsize=10)
    ax.set_xticks(gx)
    ax.set_xticklabels([c[0] for c in categories], fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    ax.set_ylim(0, 75)
    for i, (_, b, t, bc, tc) in enumerate(categories):
        annotate(ax, gx[i] - width / 2, b, f"{b:.2f}%\n{bc}/1319", color=COLORS["teal"], fontsize=8)
        annotate(ax, gx[i] + width / 2, t, f"{t:.2f}%\n{tc}/1319", color=COLORS["orange"], fontsize=8)
    ax.set_title("Baseline vs trained pass@1 scores", fontsize=11)
    ax.legend(fontsize=8)
    delta_primary = trained["correct"] - baseline["correct"]
    delta_primary_pct = trained["pass_at_1_percent"] - baseline["pass_at_1_percent"]
    delta_strict = trained["strict_format_correct"] - baseline["strict_format_correct"]
    delta_strict_pct = trained["strict_format_pass_at_1_percent"] - baseline["strict_format_pass_at_1_percent"]
    ax.text(0.02, 0.90,
            f"Primary numeric delta: {delta_primary:+d} correct ({delta_primary_pct:+.2f} pp)\n"
            f"Strict-format diagnostic delta: {delta_strict:+d} ({delta_strict_pct:+.2f} pp)\n"
            f"Trained checkpoint: runs/verified_run/checkpoints/step_000002",
            transform=ax.transAxes, fontsize=8, color="#333333")
    ax.text(0.02, 0.26,
            f"Trained eval: tokens {trained['total_response_tokens']:,} (avg {trained['avg_response_tokens']:.2f}/question), "
            f"truncated {trained['truncated_count']}, no answer {trained['no_answer_count']}\n"
            f"Peak GPU driver {trained['peak_gpu_driver_mb']:.1f} MB vs limit {trained['gpu_recommended_max_bytes']/1e6:.2f} MB "
            f"(within_vram_limit={trained['within_vram_limit']})",
            transform=ax.transAxes, fontsize=7, color="#333333")

    # Right: cumulative evaluation pass@1 progression
    ax = axes[1]
    b_logs = load_jsonl(BASELINE_LOG)
    t_logs = load_jsonl(TRAINED_LOG)
    bx, by = cumulative_eval_progress(b_logs)
    tx, ty = cumulative_eval_progress(t_logs)
    ax.plot(bx, by, marker="o", markersize=3.5, linewidth=2, color=COLORS["teal"], label="Baseline cumulative pass@1")
    ax.plot(tx, ty, marker="s", markersize=3.5, linewidth=2, color=COLORS["orange"], label="Trained checkpoint cumulative pass@1")
    ax.set_xlabel("GSM8K test questions evaluated (cumulative)", fontsize=9)
    ax.set_ylabel("Cumulative pass@1 (%)", fontsize=9)
    ax.grid(alpha=0.25)
    ax.set_title("Evaluation progression across 83 batches (cumulative accuracy)", fontsize=11)
    annotate(ax, bx[-1], by[-1], f"baseline final {by[-1]:.2f}% ({baseline['correct']}/1319)",
             color=COLORS["teal"], fontsize=8, ha="right")
    annotate(ax, tx[-1], ty[-1], f"trained final {ty[-1]:.2f}% ({trained['correct']}/1319)",
             color=COLORS["orange"], fontsize=8, ha="right")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, 1319)
    ax.set_ylim(min(min(by), min(ty)) - 2, max(max(by), max(ty)) + 2)
    ax.text(0.02, 0.12,
            f"Baseline eval wall {baseline['total_eval_time_s']:.1f} s; peak driver {baseline['peak_gpu_driver_mb']:.1f} MB\n"
            f"Trained eval wall {trained['total_eval_time_s']:.1f} s; peak driver {trained['peak_gpu_driver_mb']:.1f} MB\n"
            f"Trained avg response tokens {trained['avg_response_tokens']:.2f} vs baseline {baseline['avg_response_tokens']:.2f}",
            transform=ax.transAxes, fontsize=7, color="#333333")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(outdir, "gsm8k_score_comparison.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    paths = [
        make_verified_progress(OUT_DIR),
        make_smoke_resume_progress(OUT_DIR),
        make_score_comparison(OUT_DIR),
    ]
    print("Generated training-progression graphs:")
    for path in paths:
        print(path)
    return paths


if __name__ == "__main__":
    main()
