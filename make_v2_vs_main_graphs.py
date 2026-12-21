#!/usr/bin/env python3
"""Generate comparison graphs: main-branch experiments vs new v2 experiments.

Writes PNG charts into graphs/:
- main_vs_v2_training_dynamics.png
    Main-branch training runs (verified_run; short_run + short_resume smoke)
    vs the new v2 smoke run (runs/v2_smoke_local): per-optimizer-step loss,
    mean reward, raw grad norm, and window GPU driver memory.
- precision_main_reference_vs_mps.png
    Precision diagnostics: CPU FP32 main reference vs MPS FP32 / BF16 /
    BF16 (no custom GEMM) / FP16 x128 over 4 optimizer steps: loss, EOS
    probability, KL, changed-weight fraction, grad norm, update L2 survival.

Data sources (read-only):
- runs/verified_run/metrics.jsonl
- runs/short_run/metrics.jsonl, runs/short_resume/metrics.jsonl
- runs/v2_smoke_local/metrics.jsonl, runs/v2_smoke_local/summary.json
- runs/diag_{cpu,bf16,fp16,fp32,bf16_no_custom_gemm}/results.json
"""

import json
import os

os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib_cache"))
os.makedirs(".matplotlib_cache", exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "graphs"
os.makedirs(OUT_DIR, exist_ok=True)

VRAM_LIMIT_MB = 8573157376 / 1e6  # MPS recommended max working set, MB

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
    "black": "#1d1d1d",
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def updates(rows):
    return [r for r in rows if r.get("event", "").startswith("optimizer_update")]


# ---------------------------------------------------------------------------
# Figure 1: main-branch training vs new v2 training dynamics
# ---------------------------------------------------------------------------

def figure_training_dynamics():
    verified = updates(load_jsonl("runs/verified_run/metrics.jsonl"))
    short = load_jsonl("runs/short_run/metrics.jsonl")
    short_upd = updates(short)
    short_skip = [r for r in short if r.get("event") == "optimizer_update_skipped"]
    resume = updates(load_jsonl("runs/short_resume/metrics.jsonl"))
    v2 = updates(load_jsonl("runs/v2_smoke_local/metrics.jsonl"))

    # main smoke trajectory: short_run step 1, (skipped zero-grad window),
    # then short_resume steps 2-3 (resume continues the step counter).
    smoke_steps = [r["optimizer_step"] for r in short_upd] + \
                  [r["optimizer_step"] for r in resume]
    smoke_loss = [r["loss"] for r in short_upd] + [r["loss"] for r in resume]
    smoke_reward = [r["mean_reward"] for r in short_upd] + [r["mean_reward"] for r in resume]
    smoke_grad = [r["grad_norm_raw"] for r in short_upd] + [r["grad_norm_raw"] for r in resume]
    smoke_mem = [r["window_gpu_peak_driver_mb"] for r in short_upd] + \
                [r["window_gpu_peak_driver_mb"] for r in resume]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Training dynamics: main branch (legacy) vs new v2 experiment\n"
        "main = verified_run + short_run/short_resume smoke (configs/verified.json, short.json)\n"
        "new = v2_smoke_local (configs/stability_smoke.json)",
        fontsize=12.5, fontweight="bold",
    )

    v_steps = [r["optimizer_step"] for r in verified]
    v_loss = [r["loss"] for r in verified]
    v_reward = [r["mean_reward"] for r in verified]
    v_grad = [r["grad_norm_raw"] for r in verified]
    v_mem = [r["window_gpu_peak_driver_mb"] for r in verified]

    n_steps = [r["optimizer_step"] for r in v2]
    n_loss = [r["loss"] for r in v2]
    n_reward = [r["mean_reward"] for r in v2]
    n_grad = [r["grad_norm_raw"] for r in v2]
    n_mem = [r["window_gpu_peak_driver_mb"] for r in v2]

    panels = [
        (axes[0][0], "Loss per optimizer step (window objective)",
         [(v_steps, v_loss, COLORS["blue"], "o", "main: verified_run (BF16, legacy, LR 1e-5)"),
          (smoke_steps, smoke_loss, COLORS["purple"], "s", "main smoke: short_run→short_resume"),
          (n_steps, n_loss, COLORS["green"], "^", "new v2: v2_smoke_local (BF16 matched, Dr.GRPO, LR 3e-6)")]),
        (axes[0][1], "Mean reward per optimizer step",
         [(v_steps, v_reward, COLORS["blue"], "o", "main: verified_run"),
          (smoke_steps, smoke_reward, COLORS["purple"], "s", "main smoke: short_run→short_resume"),
          (n_steps, n_reward, COLORS["green"], "^", "new v2: v2_smoke_local")]),
        (axes[1][0], "Raw gradient norm (pre-clip)",
         [(v_steps, v_grad, COLORS["blue"], "o", "main: verified_run"),
          (smoke_steps, smoke_grad, COLORS["purple"], "s", "main smoke: short_run→short_resume"),
          (n_steps, n_grad, COLORS["green"], "^", "new v2: v2_smoke_local")]),
        (axes[1][1], "Window GPU driver memory peak (MB)",
         [(v_steps, v_mem, COLORS["blue"], "o", "main: verified_run"),
          (smoke_steps, smoke_mem, COLORS["purple"], "s", "main smoke: short_run→short_resume"),
          (n_steps, n_mem, COLORS["green"], "^", "new v2: v2_smoke_local")]),
    ]

    for ax, title, series in panels:
        for xs, ys, color, marker, label in series:
            ax.plot(xs, ys, color=color, marker=marker, linewidth=2, markersize=7, label=label)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("optimizer step")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="best")

    # Mark the skipped zero-gradient window in the main smoke trajectory.
    if short_skip:
        skip_x = short_skip[0]["optimizer_step"] + 0.5
        axes[0][1].annotate("zero-reward window:\nupdate skipped", xy=(skip_x, 0.0),
                            xytext=(skip_x, 0.32), fontsize=8.5, color=COLORS["gray"],
                            ha="center", arrowprops=dict(arrowstyle="->", color=COLORS["gray"]))
        axes[1][0].axvline(skip_x, color=COLORS["gray"], linestyle=":", linewidth=1.5)

    # VRAM limit line on the memory panel.
    axes[1][1].axhline(VRAM_LIMIT_MB, color=COLORS["red"], linestyle="--", linewidth=1.5)
    axes[1][1].text(1.02, VRAM_LIMIT_MB, f" MPS recommended limit\n {VRAM_LIMIT_MB:.0f} MB",
                    color=COLORS["red"], fontsize=8.5, va="center")
    axes[1][1].set_ylim(0, VRAM_LIMIT_MB * 1.12)

    # Window-size annotations (kept inside the loss panel bounds).
    axes[0][0].set_ylim(-0.04, 0.042)
    axes[0][0].annotate("new run windows:\n8 + 4 completions\n(partial flush)",
                        xy=(2, n_loss[-1]), xytext=(2.3, 0.03), fontsize=8.5,
                        color=COLORS["green"], ha="left", va="top",
                        arrowprops=dict(arrowstyle="->", color=COLORS["green"]))
    axes[0][0].annotate("main windows:\n4 completions", xy=(2, v_loss[-1]),
                        xytext=(1.3, -0.037), fontsize=8.5, color=COLORS["blue"],
                        ha="left", va="bottom",
                        arrowprops=dict(arrowstyle="->", color=COLORS["blue"]))

    fig.text(0.5, 0.015,
             "Not a controlled A/B: main runs used legacy sampling (temp 0.7), mean-length normalization and LR 1e-5; "
             "the new run uses matched full-support sampling (temp 1.0), Dr. GRPO and LR 3e-6.\n"
             "Sources: runs/verified_run, runs/short_run + runs/short_resume, runs/v2_smoke_local (metrics.jsonl).",
             ha="center", fontsize=9, color=COLORS["gray"])
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    out = os.path.join(OUT_DIR, "main_vs_v2_training_dynamics.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


# ---------------------------------------------------------------------------
# Figure 2: precision experiments — CPU FP32 main reference vs MPS variants
# ---------------------------------------------------------------------------

def figure_precision():
    runs = [
        ("diag_cpu", "CPU FP32 (main reference)", COLORS["black"], "-", "o"),
        ("diag_fp32", "MPS FP32", COLORS["blue"], "-", "o"),
        ("diag_fp16", "MPS FP16 ×128 loss scale", COLORS["green"], "-", "^"),
        ("diag_bf16", "MPS BF16 (custom GEMM)", COLORS["red"], "-", "s"),
        ("diag_bf16_no_custom_gemm", "MPS BF16 (PYTORCH_MPS_AMD_GEMM=0)", COLORS["orange"], "--", "s"),
    ]
    data = {name: load_json(f"runs/{name}/results.json") for name, *_ in runs}
    steps = [s["step"] for s in data["diag_cpu"]["steps"]]

    panels = [
        ("loss_before (NLL of fixed '#### 72' + EOS)", "loss_before", False, None),
        ("EOS probability after update (log scale)", "eos_probability", True, None),
        ("KL from initial policy (fixed prefix)", "fixed_prefix_kl_initial_to_current", False, None),
        ("Changed policy-weight fraction per step", "changed_fraction", False, None),
        ("Raw gradient norm (log scale)", "grad_norm", True, None),
        ("Update L2: master (FP32) vs surviving quantized policy update", None, False, "l2"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    fig.suptitle(
        "Precision experiments: CPU FP32 main reference vs MPS variants (4 optimizer steps, LR 1e-6)\n"
        "BF16 quantization erases ~98% of the update; FP16 ×128 tracks FP32 closely",
        fontsize=14, fontweight="bold",
    )

    for ax, (title, key, logy, special) in zip(axes.flat, panels):
        if special == "l2":
            # Master update L2 is nearly identical across runs; draw it once and
            # overlay each run's surviving quantized (policy) update L2.
            master = [s["master_update_l2"] for s in data["diag_cpu"]["steps"]]
            ax.plot(steps, master, color=COLORS["black"], linewidth=3, linestyle="--",
                    zorder=5, label="master update L2 (FP32, all runs)")
            for name, label, color, ls, marker in runs[1:]:
                ys = [s.get("quantized_update_l2") for s in data[name]["steps"]]
                ax.plot(steps, ys, color=color, linestyle=ls, marker=marker,
                        linewidth=1.8, markersize=6, label=f"{label}: quantized")
            ax.set_ylabel("L2 norm")
        else:
            for name, label, color, ls, marker in runs:
                ys = [s[key] for s in data[name]["steps"]]
                lw = 2.8 if name == "diag_cpu" else 1.8
                ax.plot(steps, ys, color=color, linestyle=ls, marker=marker,
                        linewidth=lw, markersize=6, label=label)
            if logy:
                ax.set_yscale("log")
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("optimizer step")
        ax.grid(True, which="both", alpha=0.3)
        ax.set_xticks(steps)

    # Highlight the BF16 freeze on the EOS panel (axes.flat[1]).
    eos_ax = axes.flat[1]
    eos_ax.annotate("BF16 policy nearly frozen:\nEOS p 0.00014 → 0.13 in 4 steps",
                    xy=(4, data["diag_bf16"]["steps"][-1]["eos_probability"]),
                    xytext=(2.3, 2.5e-3), fontsize=9, color=COLORS["red"],
                    ha="left", va="bottom",
                    arrowprops=dict(arrowstyle="->", color=COLORS["red"]))
    eos_ax.annotate("FP32/FP16 learn EOS by step 1–2", xy=(2, 0.94),
                    xytext=(1.3, 0.02), fontsize=9, color=COLORS["green"],
                    arrowprops=dict(arrowstyle="->", color=COLORS["green"]))

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=10,
               bbox_to_anchor=(0.5, 0.005))
    fig.text(0.5, 0.055,
             "Teacher-forced diagnostic (fixed short response), not stochastic GRPO. "
             "Sources: runs/diag_*/results.json — first-step parity vs CPU FP32 reference in LOCAL_VALIDATION_REPORT.md §6.",
             ha="center", fontsize=9, color=COLORS["gray"])
    fig.tight_layout(rect=(0, 0.09, 1, 0.92))
    out = os.path.join(OUT_DIR, "precision_main_reference_vs_mps.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    figure_training_dynamics()
    figure_precision()