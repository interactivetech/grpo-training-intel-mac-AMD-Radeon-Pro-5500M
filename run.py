#!/usr/bin/env python3
"""Convenience CLI for verification, evaluation, and GRPO training.

Examples:
    python run.py verify
    python run.py evaluate --config configs/baseline.json
    python run.py evaluate --config configs/full.json \
        --model-path runs/full/checkpoints/step_XXXXXX \
        --output-dir runs/trained_eval
    python run.py train --config configs/short.json
    python run.py train --config configs/short.json \
        --resume-from runs/short_run/checkpoints/step_000001
    python run.py train --config configs/full.json
"""

import argparse
import os

from grpo_qwen3.config import load_config, validate_config
from grpo_qwen3.evaluator import evaluate
from grpo_qwen3.trainer import train


def build_parser():
    parser = argparse.ArgumentParser(description="Qwen3 GSM8K GRPO on AMD/MPS")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("verify", help="Run torch-mps-amd inference/backprop/parameter-update verification")

    eval_p = sub.add_parser("evaluate", help="Evaluate GSM8K test pass@1")
    eval_p.add_argument("--config", required=True)
    eval_p.add_argument("--model-path", default=None, help="Model/checkpoint directory")
    eval_p.add_argument("--output-dir", default=None)
    eval_p.add_argument("--eval-batch-size", type=int, default=None)
    eval_p.add_argument("--eval-max-new-tokens", type=int, default=None)

    train_p = sub.add_parser("train", help="Full-parameter GRPO training")
    train_p.add_argument("--config", required=True)
    train_p.add_argument("--resume-from", default=None, help="Checkpoint directory")
    train_p.add_argument("--output-dir", default=None)
    train_p.add_argument("--epochs", type=int, default=None)
    train_p.add_argument("--max-optimizer-steps", type=int, default=None)
    train_p.add_argument("--lr", type=float, default=None)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "verify":
        import verify_mps
        verify_mps.main()
        return

    cfg = load_config(args.config)

    if args.command == "evaluate":
        if args.eval_batch_size is not None:
            cfg.eval_batch_size = args.eval_batch_size
        if args.eval_max_new_tokens is not None:
            cfg.eval_max_new_tokens = args.eval_max_new_tokens
        validate_config(cfg)
        evaluate(cfg, model_path=args.model_path, output_dir=args.output_dir)
        return

    if args.command == "train":
        if args.output_dir:
            cfg.output_dir = args.output_dir
            cfg.checkpoint_dir = os.path.join(args.output_dir, "checkpoints")
        if args.epochs is not None:
            cfg.epochs = args.epochs
        if args.max_optimizer_steps is not None:
            cfg.max_optimizer_steps = args.max_optimizer_steps
        if args.lr is not None:
            cfg.optimizer_lr = args.lr
        validate_config(cfg)
        train(cfg, resume_from=args.resume_from)
        return


if __name__ == "__main__":
    main()
