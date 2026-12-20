#!/usr/bin/env python3
"""Verify that interrupted/resumed GRPO training matches uninterrupted training.

Compares an uninterrupted run directory and a resumed run directory:
- the final checkpoint policy weights and optimizer state are byte-for-byte identical
- trainer_state final flags / pending gradient accumulation / optimizer step match
- deterministic cumulative counters (questions, rewards, tokens, loss, optimizer steps) match
- numerical-stability and policy/master consistency checks both pass
"""

import argparse
import hashlib
import json
import os
import sys


REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "optimizer_state.pt",
    "trainer_state.json",
)

DETERMINISTIC_TRAINER_STATE_FIELDS = (
    "optimizer_step",
    "pending_gradient_accumulation",
    "completed_questions",
    "completed_groups",
    "completed_completions",
    "cumulative_reward_sum",
    "cumulative_correct_completions",
    "cumulative_generated_tokens",
    "cumulative_scored_tokens",
    "cumulative_loss_sum",
    "cumulative_skipped_zero_grad_updates",
)

DETERMINISTIC_SUMMARY_FIELDS = (
    "optimizer_steps",
    "optimizer_updates",
    "skipped_zero_gradient_updates",
    "completed_questions",
    "completed_groups",
    "completed_completions",
    "cumulative_reward_sum",
    "cumulative_correct_completions",
    "mean_reward",
    "correct_reward_rate",
    "cumulative_generated_tokens",
    "cumulative_scored_tokens",
    "cumulative_loss_sum",
    "mean_loss_per_optimizer_update",
    "trainable_parameter_count",
    "trainable_numel",
    "gradient_checkpointing_enabled",
    "gradient_checkpointing_use_reentrant",
    "microbatch_size",
    "group_size",
    "gradient_accumulation_steps",
    "weights_finite",
    "optimizer_state_ram_bytes",
    "policy_gpu_bytes",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(run_dir):
    summary_path = os.path.join(run_dir, "summary.json")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"Missing summary.json in {run_dir}")
    summary = json.load(open(summary_path, "r", encoding="utf-8"))
    final_dir = summary.get("final_checkpoint_path")
    if not final_dir or not os.path.isdir(final_dir):
        raise FileNotFoundError(f"Final checkpoint directory missing: {final_dir}")
    for name in REQUIRED_FILES:
        if not os.path.exists(os.path.join(final_dir, name)):
            raise FileNotFoundError(f"Final checkpoint missing required file: {final_dir}/{name}")

    trainer_state = json.load(
        open(os.path.join(final_dir, "trainer_state.json"), "r", encoding="utf-8")
    )
    artifacts = {
        "policy_sha256": sha256_file(os.path.join(final_dir, "model.safetensors")),
        "optimizer_state_sha256": sha256_file(os.path.join(final_dir, "optimizer_state.pt")),
        "policy_bytes": os.path.getsize(os.path.join(final_dir, "model.safetensors")),
        "optimizer_state_bytes": os.path.getsize(os.path.join(final_dir, "optimizer_state.pt")),
    }
    return {
        "run_dir": os.path.abspath(run_dir),
        "summary_path": os.path.abspath(summary_path),
        "final_checkpoint_path": os.path.abspath(final_dir),
        "summary": summary,
        "trainer_state": trainer_state,
        "artifacts": artifacts,
    }


def compare_runs(uninterrupted_dir, resumed_dir):
    uninterrupted = load_checkpoint(uninterrupted_dir)
    resumed = load_checkpoint(resumed_dir)

    s0 = uninterrupted["summary"]
    s1 = resumed["summary"]
    t0 = uninterrupted["trainer_state"]
    t1 = resumed["trainer_state"]
    a0 = uninterrupted["artifacts"]
    a1 = resumed["artifacts"]

    failures = []
    checks = {}

    policy_match = a0["policy_sha256"] == a1["policy_sha256"]
    optimizer_match = a0["optimizer_state_sha256"] == a1["optimizer_state_sha256"]
    checks["policy_weights_byte_identical"] = policy_match
    checks["optimizer_state_byte_identical"] = optimizer_match
    if not policy_match:
        failures.append("Final policy weights differ between uninterrupted and resumed runs.")
    if not optimizer_match:
        failures.append("Final optimizer state differs between uninterrupted and resumed runs.")

    final_state_checks = {
        "is_final": bool(t0["is_final"]) and bool(t1["is_final"]),
        "pending_gradient_accumulation_zero": (
            int(t0["pending_gradient_accumulation"]) == 0
            and int(t1["pending_gradient_accumulation"]) == 0
        ),
        "optimizer_step_matches_state": (
            int(t1["optimizer_step"]) == int(s1["optimizer_steps"])
        ),
        "epoch_complete": (
            int(t0["epoch"]) == int(s0["config"]["epochs"])
            and int(t0["next_position"]) == 0
            and int(t1["epoch"]) == int(s1["config"]["epochs"])
            and int(t1["next_position"]) == 0
        ),
    }
    checks.update(final_state_checks)
    for name, ok in final_state_checks.items():
        if not ok:
            failures.append(f"Final trainer_state check failed: {name}")

    trainer_state_values_match = True
    for key in DETERMINISTIC_TRAINER_STATE_FIELDS:
        v0 = t0.get(key)
        v1 = t1.get(key)
        if v0 != v1:
            trainer_state_values_match = False
            failures.append(
                f"Cumulative trainer_state field mismatch for {key}: uninterrupted={v0}, resumed={v1}"
            )
    checks["trainer_state_cumulative_fields_equal"] = trainer_state_values_match

    summary_values_match = True
    for key in DETERMINISTIC_SUMMARY_FIELDS:
        v0 = s0.get(key)
        v1 = s1.get(key)
        if v0 != v1:
            summary_values_match = False
            failures.append(
                f"Summary field mismatch for {key}: uninterrupted={v0}, resumed={v1}"
            )
    checks["summary_deterministic_fields_equal"] = summary_values_match

    stability_checks = {
        "both_weights_finite": bool(s0["weights_finite"]) and bool(s1["weights_finite"]),
        "both_within_vram_limit": bool(s0["within_vram_limit"]) and bool(s1["within_vram_limit"]),
        "both_final_policy_matches_master": (
            bool(s0["final_policy_master_consistency"]["policy_matches_fp32_master_quantized"])
            and bool(s1["final_policy_master_consistency"]["policy_matches_fp32_master_quantized"])
        ),
        "both_resume_start_matches_master": (
            bool(s0["start_policy_master_consistency"]["policy_matches_fp32_master_quantized"])
            and bool(s1["start_policy_master_consistency"]["policy_matches_fp32_master_quantized"])
        ),
    }
    checks.update(stability_checks)
    for name, ok in stability_checks.items():
        if not ok:
            failures.append(f"Stability check failed: {name}")

    result = {
        "uninterrupted": {
            "run_dir": uninterrupted["run_dir"],
            "final_checkpoint_path": uninterrupted["final_checkpoint_path"],
            "artifacts": a0,
            "optimizer_steps": s0["optimizer_steps"],
        },
        "resumed": {
            "run_dir": resumed["run_dir"],
            "final_checkpoint_path": resumed["final_checkpoint_path"],
            "resumed_from": s1.get("resumed_from"),
            "artifacts": a1,
            "optimizer_steps": s1["optimizer_steps"],
        },
        "checks": checks,
        "all_checks_passed": len(failures) == 0,
        "failures": failures,
    }
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Verify checkpoint resumption reproduces uninterrupted GRPO training."
    )
    parser.add_argument(
        "--uninterrupted", default="runs/verified_run",
        help="Output directory of uninterrupted training run.",
    )
    parser.add_argument(
        "--resumed", default="runs/verified_resume",
        help="Output directory of resumed training run.",
    )
    parser.add_argument(
        "--output", default="verify_resume_results.json",
        help="Path for verification JSON results.",
    )
    args = parser.parse_args()

    result = compare_runs(args.uninterrupted, args.resumed)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    if not result["all_checks_passed"]:
        print(f"Resume verification FAILED: {result['failures']}", file=sys.stderr)
        raise SystemExit(1)
    print("ALL CHECKPOINT RESUME VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
