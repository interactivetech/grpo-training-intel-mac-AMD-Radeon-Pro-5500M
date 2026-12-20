"""Configuration for Qwen3 GSM8K GRPO training/evaluation."""

from dataclasses import dataclass, field, fields
from typing import Optional, List, Dict
import json
import os


@dataclass
class GRPOConfig:
    # Model and data
    model_name: str = "Qwen/Qwen3-0.6B"
    model_path: Optional[str] = None
    train_parquet: str = "data/gsm8k/train.parquet"
    test_parquet: str = "data/gsm8k/test.parquet"
    output_dir: str = "runs/full"
    checkpoint_dir: Optional[str] = None

    # Reproducibility and precision
    seed: int = 42
    dtype: str = "bfloat16"
    autocast: bool = True
    allow_fp16_accumulation: bool = False

    # Training memory/method settings
    gradient_checkpointing: bool = True
    gradient_checkpointing_use_reentrant: bool = False
    microbatch_size: int = 1
    group_size: int = 4
    gradient_accumulation_steps: int = 4
    train_enable_thinking: bool = False

    # Training sampling settings (official Qwen3 non-thinking guidance by default)
    train_max_new_tokens: int = 512
    train_do_sample: bool = True
    train_temperature: float = 0.7
    train_top_p: float = 0.8
    train_top_k: int = 20
    train_min_p: float = 0.0
    train_repetition_penalty: Optional[float] = None

    # Dataset iteration
    epochs: int = 1
    max_train_examples: Optional[int] = None
    train_indices: Optional[List[int]] = None
    shuffle_train: bool = True
    max_optimizer_steps: Optional[int] = None

    # Reward and GRPO objective
    reward_mode: str = "final_numeric"
    advantage_normalize: bool = True
    advantage_std_unbiased: bool = True
    advantage_eps: float = 1e-4
    kl_coef: float = 0.0

    # AdamW (master weights + moments in RAM)
    optimizer_lr: float = 1e-6
    optimizer_betas: List[float] = field(default_factory=lambda: [0.9, 0.999])
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.0
    optimizer_chunk_size: int = 1_000_000
    grad_clip: Optional[float] = 1.0

    # Logging and checkpointing
    checkpoint_every_steps: int = 50
    keep_checkpoints: int = 2
    log_every_steps: int = 1

    # Evaluation settings (identical before and after training)
    eval_enable_thinking: bool = False
    eval_do_sample: bool = True
    eval_temperature: float = 0.7
    eval_top_p: float = 0.8
    eval_top_k: int = 20
    eval_min_p: float = 0.0
    eval_repetition_penalty: Optional[float] = None
    eval_max_new_tokens: int = 768
    eval_batch_size: int = 32
    eval_seed: int = 12345


DTYPE_MAP = {
    "bfloat16": "torch.bfloat16",
    "float16": "torch.float16",
    "float32": "torch.float32",
}


def load_config(path, overrides=None):
    """Load a JSON config file and validate it."""
    cfg_dict = {}
    if path:
        with open(path, "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
    if cfg_dict:
        valid_fields = {f.name for f in fields(GRPOConfig)}
        unknown = set(cfg_dict) - valid_fields
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    cfg = GRPOConfig(**cfg_dict)
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                if key not in {f.name for f in fields(GRPOConfig)}:
                    raise ValueError(f"Unknown override key: {key}")
                setattr(cfg, key, value)
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    if cfg.model_path and cfg.model_path != cfg.model_name:
        # model_path is used for evaluation/training checkpoint override.
        pass
    if cfg.dtype not in DTYPE_MAP:
        raise ValueError(f"dtype must be bfloat16, float16, or float32; got {cfg.dtype}")
    if cfg.allow_fp16_accumulation:
        raise ValueError(
            "allow_fp16_accumulation=True trades precision; keep it False for training "
            "on torch-mps-amd. Inference fast mode can be enabled explicitly outside GRPO."
        )
    if cfg.microbatch_size != 1:
        raise ValueError("microbatch_size must be 1 for sequential GRPO completions.")
    if cfg.group_size < 1:
        raise ValueError("group_size must be >= 1.")
    if cfg.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1.")
    if cfg.gradient_accumulation_steps % cfg.group_size != 0:
        raise ValueError(
            "gradient_accumulation_steps must be a multiple of group_size "
            "so optimizer updates do not happen mid-group."
        )
    if cfg.epochs < 1:
        raise ValueError("epochs must be >= 1.")
    if cfg.max_train_examples is not None and cfg.max_train_examples <= 0:
        raise ValueError("max_train_examples must be > 0.")
    if cfg.train_indices is not None:
        if any(i < 0 for i in cfg.train_indices):
            raise ValueError("train_indices must be non-negative.")
    if cfg.train_max_new_tokens <= 0:
        raise ValueError("train_max_new_tokens must be > 0.")
    if cfg.optimizer_lr <= 0:
        raise ValueError("optimizer_lr must be > 0.")
    if len(cfg.optimizer_betas) != 2 or not (0 <= cfg.optimizer_betas[0] < 1 and 0 <= cfg.optimizer_betas[1] < 1):
        raise ValueError("optimizer_betas must be two values in [0, 1).")
    if cfg.grad_clip is not None and cfg.grad_clip <= 0:
        raise ValueError("grad_clip must be > 0 or None.")
    if cfg.checkpoint_every_steps <= 0:
        raise ValueError("checkpoint_every_steps must be > 0.")
    if cfg.keep_checkpoints < 0:
        raise ValueError("keep_checkpoints must be >= 0.")
    if cfg.log_every_steps <= 0:
        raise ValueError("log_every_steps must be > 0.")
    if cfg.gradient_accumulation_steps > cfg.group_size * 1000:
        raise ValueError("gradient_accumulation_steps is unreasonably large.")
    if cfg.reward_mode not in {"final_numeric", "numeric_after_hash", "strict_after_hash", "boxed_fallback"}:
        raise ValueError(f"Unknown reward_mode: {cfg.reward_mode}")
    if cfg.eval_batch_size < 1:
        raise ValueError("eval_batch_size must be >= 1.")
    if cfg.eval_max_new_tokens <= 0:
        raise ValueError("eval_max_new_tokens must be > 0.")
    if cfg.train_do_sample:
        if cfg.train_temperature <= 0:
            raise ValueError("train_temperature must be > 0 when sampling.")
    if cfg.eval_do_sample:
        if cfg.eval_temperature <= 0:
            raise ValueError("eval_temperature must be > 0 when sampling.")
    if cfg.kl_coef < 0:
        raise ValueError("kl_coef must be >= 0.")
    cfg.checkpoint_dir = cfg.checkpoint_dir or os.path.join(cfg.output_dir, "checkpoints")
    cfg.model_path = cfg.model_path or cfg.model_name
    return cfg


def config_to_dict(cfg):
    return {f.name: getattr(cfg, f.name) for f in fields(GRPOConfig)}
