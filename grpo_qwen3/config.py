"""Configuration for Qwen3 GSM8K GRPO training/evaluation."""

from dataclasses import dataclass, field, fields
from typing import Optional, List, Dict
import json
import math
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
    generation_batch_size: int = 1
    group_size: int = 4
    gradient_accumulation_steps: int = 4
    train_enable_thinking: bool = False

    # Full-support sampling matches scoring; legacy settings are explicit.
    train_max_new_tokens: int = 512
    train_do_sample: bool = True
    train_temperature: float = 1.0
    train_top_p: float = 1.0
    train_top_k: int = 0
    train_sampling_policy: str = "matched"
    train_min_p: float = 0.0
    train_repetition_penalty: Optional[float] = None

    # Dataset iteration
    epochs: int = 1
    max_train_examples: Optional[int] = None
    train_indices: Optional[List[int]] = None
    shuffle_train: bool = True
    validation_size: int = 0
    validation_seed: int = 2026
    max_optimizer_steps: Optional[int] = None

    # Reward and GRPO objective
    reward_mode: str = "final_numeric"
    format_bonus: float = 0.0
    require_eos_for_reward: bool = False
    mask_truncated_completions: bool = False
    loss_type: str = "grpo"
    policy_iterations: int = 1
    clip_epsilon: float = 0.2
    reference_device: str = "mps"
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
    gradient_accumulation_dtype: str = "policy"
    loss_scale: float = 1.0
    cpu_threads: Optional[int] = None
    optimizer_cpu_quantize: bool = True
    optimizer_update_diagnostics: bool = False

    # Logging and checkpointing
    checkpoint_every_steps: int = 50
    keep_checkpoints: int = 2
    model_checkpoint_every_steps: int = 0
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
    eval_seeds: Optional[List[int]] = None
    eval_split: str = "test"
    eval_max_examples: Optional[int] = None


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
    if cfg.group_size < 2:
        raise ValueError("group_size must be >= 2 for group-relative advantages.")
    if not 1 <= cfg.generation_batch_size <= cfg.group_size:
        raise ValueError("generation_batch_size must be between 1 and group_size.")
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
    if cfg.reward_mode not in {"final_numeric", "numeric_after_hash", "strict_after_hash", "boxed_fallback", "canonical", "legacy_final_numeric", "legacy_strict_after_hash", "legacy_numeric_after_hash", "legacy_boxed_fallback"}:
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
    if cfg.train_sampling_policy not in {"matched", "legacy"}:
        raise ValueError("train_sampling_policy must be matched or legacy.")
    if not cfg.train_do_sample:
        raise ValueError("GRPO requires stochastic training rollouts.")
    if cfg.train_sampling_policy == "matched" and (
        cfg.train_top_k != 0 or cfg.train_top_p != 1.0 or cfg.train_min_p != 0.0
        or cfg.train_repetition_penalty not in (None, 1.0)
    ):
        raise ValueError("Matched training requires full support: top_k=0, top_p=1, min_p=0, repetition_penalty=1.")
    if cfg.loss_type not in {"grpo", "dr_grpo", "dapo"}:
        raise ValueError("loss_type must be grpo, dr_grpo or dapo.")
    if cfg.policy_iterations < 1 or (cfg.policy_iterations > 1 and cfg.train_sampling_policy != "matched"):
        raise ValueError("Multiple policy iterations require matched rollouts.")
    if not 0 < cfg.clip_epsilon < 1:
        raise ValueError("clip_epsilon must be in (0, 1).")
    if not 0 <= cfg.format_bonus <= 1:
        raise ValueError("format_bonus must be in [0, 1].")
    if cfg.reference_device not in {"cpu", "mps"}:
        raise ValueError("reference_device must be cpu or mps.")
    if cfg.gradient_accumulation_dtype not in {"policy", "float32_cpu"}:
        raise ValueError("gradient_accumulation_dtype must be policy or float32_cpu.")
    if cfg.loss_scale < 1 or not math.isfinite(cfg.loss_scale):
        raise ValueError("loss_scale must be finite and >= 1.")
    if cfg.cpu_threads is not None and cfg.cpu_threads < 1:
        raise ValueError("cpu_threads must be positive.")
    if cfg.model_checkpoint_every_steps < 0:
        raise ValueError("model_checkpoint_every_steps cannot be negative.")
    if not 0 <= cfg.validation_size < 7473:
        raise ValueError("validation_size must be in [0, 7473).")
    if cfg.eval_split not in {"test", "validation"} or (cfg.eval_split == "validation" and not cfg.validation_size):
        raise ValueError("validation evaluation requires validation_size > 0.")
    if cfg.eval_max_examples is not None and cfg.eval_max_examples < 1:
        raise ValueError("eval_max_examples must be positive.")
    if cfg.eval_seeds is not None and (not cfg.eval_seeds or len(set(cfg.eval_seeds)) != len(cfg.eval_seeds)):
        raise ValueError("eval_seeds must be a nonempty list of unique seeds.")
    if cfg.optimizer_chunk_size <= 0 or cfg.optimizer_eps <= 0:
        raise ValueError("optimizer_chunk_size and optimizer_eps must be positive.")
    if cfg.kl_coef < 0:
        raise ValueError("kl_coef must be >= 0.")
    cfg.checkpoint_dir = cfg.checkpoint_dir or os.path.join(cfg.output_dir, "checkpoints")
    cfg.model_path = cfg.model_path or cfg.model_name
    return cfg


def config_to_dict(cfg):
    return {f.name: getattr(cfg, f.name) for f in fields(GRPOConfig)}
