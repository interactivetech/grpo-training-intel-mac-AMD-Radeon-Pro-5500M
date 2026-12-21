"""Full-parameter GRPO training for Qwen3-0.6B on GSM8K with AMD/MPS acceleration.

Design summary:
- All trainable parameters are updated (no LoRA).
- GPU holds BF16 policy parameters and BF16 autograd gradients only.
- FP32 master weights + AdamW first/second moments live in CPU/system RAM.
- Gradient checkpointing recomputes decoder-layer activations during backward.
- Microbatch size is 1. Four completions are generated sequentially per question.
- Backward scoring accumulates gradients over gradient_accumulation_steps
  microbatch completions (a multiple of group_size), then one AdamW step.
- Objective (TRL-style GRPO token mean loss):
      L_i = -A_i * mean_t(log pi(y_{i,t} | x, y_{i,<t})) + kl_coef * KL_i,t mean
      gradient accumulation scales loss_i / gradient_accumulation_steps.
"""

import json
import math
import os
import random
import shutil
import time
from datetime import datetime

import pandas as pd
import psutil
import torch
from contextlib import nullcontext
from transformers import GenerationConfig, LogitsProcessorList

from .common import (
    dtype_from_name,
    gpu_memory_stats,
    load_model,
    load_tokenizer,
    normalize_prompt,
    prompt_to_ids,
    system_memory_stats,
)
from .config import config_to_dict
from .optimizer import OffloadedAdamW
from .reward import compute_group_advantages, score_completion
from .data_split import training_indices
from .objective import token_loss, sequence_denominator, gradient_multiplier
from .rollout import SelectedLogProbs


CUMULATIVE_KEYS = [
    "completed_questions",
    "completed_groups",
    "completed_completions",
    "cumulative_reward_sum",
    "cumulative_correct_completions",
    "cumulative_generated_tokens",
    "cumulative_scored_tokens",
    "cumulative_loss_sum",
    "cumulative_skipped_zero_grad_updates",
    "cumulative_gen_time_s",
    "cumulative_scoring_time_s",
    "cumulative_optimizer_time_s",
    "cumulative_training_time_s",
    "cumulative_checkpoint_time_s",
    "cumulative_peak_gpu_current_bytes",
    "cumulative_peak_gpu_driver_bytes",
    "cumulative_peak_ram_used_bytes",
    "cumulative_peak_process_rss_bytes",
]


def _zero_cumulative():
    return {k: 0 for k in CUMULATIVE_KEYS}


def _select_training_subset(train_df_len, cfg):
    return training_indices(train_df_len, cfg.validation_size, cfg.validation_seed,
                            cfg.seed, cfg.train_indices, cfg.max_train_examples)


def _epoch_order(subset, cfg, epoch_idx):
    order = list(subset)
    if cfg.shuffle_train:
        # Deterministic epoch permutation, reproducible after checkpoint resume.
        rng = random.Random(cfg.seed + epoch_idx * 9173)
        rng.shuffle(order)
    return order


def _compute_reward_stats(rewards, cfg):
    mean = sum(rewards) / len(rewards)
    g = len(rewards)
    if g == 1:
        std = 0.0
    elif cfg.advantage_std_unbiased:
        std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / (g - 1))
    else:
        std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / g)
    advantages = compute_group_advantages(
        rewards,
        normalize=cfg.advantage_normalize,
        std_unbiased=cfg.advantage_std_unbiased,
        eps=cfg.advantage_eps,
    )
    return {
        "mean_reward": mean,
        "std_reward": std,
        "advantages": advantages,
    }


def _generate_batch(model, tokenizer, prompt_ids, ground_truth, cfg, seed, stop_ids, batch_size):
    """Batch rollouts independently from the backward microbatch size."""
    model.eval()
    inp = torch.tensor([prompt_ids] * batch_size, dtype=torch.long, device="mps")
    att = torch.ones_like(inp)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    kwargs = dict(input_ids=inp, attention_mask=att, pad_token_id=pad_id,
                  max_new_tokens=cfg.train_max_new_tokens, do_sample=True)
    recorder = None
    if cfg.train_sampling_policy == "matched":
        # Fresh config avoids inherited top-k, suppression, repetition or forced
        # tokens. Temperature is applied once inside the recording processor.
        recorder = SelectedLogProbs(cfg.train_temperature)
        kwargs["generation_config"] = GenerationConfig(
            eos_token_id=sorted(stop_ids), bos_token_id=tokenizer.bos_token_id,
            pad_token_id=pad_id, do_sample=True, temperature=1.0,
            top_k=0, top_p=1.0, use_cache=True)
        kwargs["logits_processor"] = LogitsProcessorList([recorder])
    else:
        kwargs.update(temperature=cfg.train_temperature, top_p=cfg.train_top_p,
                      top_k=cfg.train_top_k)
        if cfg.train_min_p > 0:
            kwargs["min_p"] = cfg.train_min_p
        if cfg.train_repetition_penalty is not None:
            kwargs["repetition_penalty"] = cfg.train_repetition_penalty
    torch.manual_seed(int(seed))
    torch.mps.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**kwargs)
        old_logps = recorder.finish(out) if recorder is not None else None
    torch.mps.synchronize()
    gen_time = time.perf_counter() - start
    items = []
    for i, raw in enumerate(out[:, len(prompt_ids):].cpu().tolist()):
        end = next((j + 1 for j, t in enumerate(raw) if t in stop_ids), len(raw))
        found_eos = end > 0 and raw[end - 1] in stop_ids
        response_ids = raw[:end]
        completion = tokenizer.decode(response_ids, skip_special_tokens=True)
        truncated = not found_eos and len(raw) >= cfg.train_max_new_tokens
        scoring = score_completion(completion, ground_truth, cfg.reward_mode,
                                   found_eos=found_eos, truncated=truncated,
                                   format_bonus=cfg.format_bonus,
                                   require_eos=cfg.require_eos_for_reward)
        items.append(dict(response_ids=response_ids, completion=completion,
                          gen_time=gen_time / batch_size, response_tokens=len(response_ids),
                          batch_seed=seed, batch_position=i,
                          rollout_logps=old_logps[i][:end] if old_logps is not None else None,
                          **scoring))
    return items


def _generate_one(model, tokenizer, prompt_ids, ground_truth, cfg, seed, stop_ids):
    return _generate_batch(model, tokenizer, prompt_ids, ground_truth, cfg, seed, stop_ids, 1)[0]


def _autocast(cfg, dtype, device):
    return (torch.autocast("mps", dtype=dtype)
            if cfg.autocast and dtype in (torch.float16, torch.bfloat16)
            and torch.device(device).type == "mps" else nullcontext())


def response_logps(model, prompt_ids, response_ids, cfg, dtype):
    """Score response positions only (including EOS), with matched temperature."""
    device = next(model.parameters()).device
    r = len(response_ids)
    if not prompt_ids or not r:
        raise ValueError("Scoring needs nonempty prompt and completion")
    ids = torch.tensor([prompt_ids + response_ids], dtype=torch.long, device=device)
    targets = torch.tensor(response_ids, dtype=torch.long, device=device)
    with _autocast(cfg, dtype, device):
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       use_cache=False, logits_to_keep=r + 1).logits
    logits = logits[0, :-1].float()
    if cfg.train_sampling_policy == "matched":
        logits = logits / cfg.train_temperature
    # Cross entropy avoids explicitly retaining a second vocabulary log-prob tensor.
    return -torch.nn.functional.cross_entropy(logits, targets, reduction="none")


def _score_completion(model, ref_model, prompt_ids, response_ids, advantage,
                      cfg, dtype, old_logps=None, reference_logps=None):
    """Teacher-forced log-prob scoring and backward, one completion at a time."""
    device = next(model.parameters()).device
    def sync():
        if device.type == "mps":
            torch.mps.synchronize()
    sync()
    start = time.perf_counter()
    ref_time = 0.0
    if cfg.kl_coef > 0.0 and reference_logps is None:
        ref_start = time.perf_counter()
        ref_model.eval()
        with torch.no_grad():
            reference_logps = response_logps(ref_model, prompt_ids, response_ids, cfg, dtype).cpu()
        ref_time = time.perf_counter() - ref_start

    model.train()
    selected = response_logps(model, prompt_ids, response_ids, cfg, dtype)
    old = (torch.as_tensor(old_logps, dtype=torch.float32, device=device)
           if old_logps is not None else None)
    if old is not None and old.shape != selected.shape:
        raise ValueError("Rollout/scoring token count mismatch")
    # Legacy or synthetic verification uses the fresh log-prob objective;
    # matched rollouts use the actual behavior probability recorded at decode.
    policy_tokens = (-float(advantage) * selected if old is None else
                     token_loss(selected, float(advantage), old, cfg.clip_epsilon))
    denominator = sequence_denominator(cfg.loss_type, len(response_ids), cfg.train_max_new_tokens)
    kl_tokens = torch.zeros_like(selected)
    if cfg.kl_coef > 0:
        delta = reference_logps.to(device) - selected
        kl_tokens = torch.expm1(delta) - delta
    loss_i = (policy_tokens + cfg.kl_coef * kl_tokens).sum() / denominator
    scaled_loss = loss_i / cfg.gradient_accumulation_steps
    value = float(scaled_loss.detach().item())
    if not math.isfinite(value):
        raise RuntimeError(f"Non-finite GRPO objective: {value}")
    (scaled_loss * cfg.loss_scale).backward()
    sync()
    with torch.no_grad():
        ratio = (selected.detach() - old).exp() if old is not None else None
        return dict(loss_unscaled=float(loss_i.item()), loss_scaled=value,
                    kl_mean=float(kl_tokens.mean().item()),
                    kl_loss_scaled=float((cfg.kl_coef * kl_tokens.sum() / denominator /
                                          cfg.gradient_accumulation_steps).item()),
                    mean_logp=float(selected.mean().item()),
                    rollout_logp_mae=(float((selected - old).abs().mean().item()) if old is not None else None),
                    clip_fraction=(float(((ratio < 1-cfg.clip_epsilon) |
                                          (ratio > 1+cfg.clip_epsilon)).float().mean().item()) if ratio is not None else None),
                    reference_logps=reference_logps,
                    score_time=time.perf_counter() - start, ref_time=ref_time)


def _offload_accumulated_grads(params, buffers):
    """Optional FP32 CPU accumulation: transfer each microbatch, then free GPU grads."""
    for i, p in enumerate(params):
        if p.grad is None:
            continue
        grad = p.grad.detach().to("cpu", dtype=torch.float32, copy=True)
        if buffers[i] is None:
            buffers[i] = grad
        else:
            buffers[i].add_(grad)
        p.grad = None


def verify_policy_master(model, optimizer, params):
    """Verify FP32 master weights/q moments are finite and GPU policy matches master cast to parameter dtype."""
    master_finite = True
    policy_finite = True
    matches = True
    for i, p in enumerate(params):
        master = optimizer.master_weights[i]
        if not torch.isfinite(master).all().item():
            master_finite = False
        master_bf16 = master.to(p.dtype)
        if not torch.isfinite(master_bf16).all().item():
            policy_finite = False
        policy_cpu = p.detach().cpu()
        if not torch.isfinite(policy_cpu).all().item():
            policy_finite = False
        if not torch.equal(master_bf16, policy_cpu):
            matches = False
        del master_bf16, policy_cpu
    return {
        "master_finite": master_finite,
        "policy_finite": policy_finite,
        "policy_matches_fp32_master_quantized": matches,
    }


def _directory_bytes(path):
    total = 0
    for name in os.listdir(path):
        p = os.path.join(path, name)
        if os.path.isfile(p):
            total += os.path.getsize(p)
    return total


def _prune_checkpoints(cfg, checkpoint_dir_abs, final_path=None):
    """Retain newest keep_checkpoints directories; final checkpoint is never deleted."""
    if not os.path.isdir(checkpoint_dir_abs):
        return []
    entries = []
    for name in os.listdir(checkpoint_dir_abs):
        full = os.path.abspath(os.path.join(checkpoint_dir_abs, name))
        if name.startswith("step_") and os.path.isdir(full):
            try:
                step = int(name[len("step_"):])
                entries.append((step, full))
            except ValueError:
                continue
    entries.sort(key=lambda x: x[0], reverse=True)
    keep_count = max(1, int(cfg.keep_checkpoints))
    retained = entries[:keep_count]
    retained_paths = {path for _, path in retained}
    if final_path:
        retained_paths.add(os.path.abspath(final_path))
    # Delete only known step_* directories inside the intended checkpoint directory.
    check_dir_abs = os.path.abspath(checkpoint_dir_abs)
    for step, path in entries:
        abs_path = os.path.abspath(path)
        if abs_path in retained_paths:
            continue
        if os.path.commonpath([abs_path, check_dir_abs]) != check_dir_abs:
            continue
        if os.path.basename(abs_path).startswith("step_"):
            shutil.rmtree(abs_path)
    retained_list = []
    for step, path in entries:
        if os.path.isdir(path) and path in retained_paths:
            retained_list.append({
                "optimizer_step": step,
                "path": path,
                "bytes": _directory_bytes(path),
            })
    retained_list.sort(key=lambda x: x["optimizer_step"], reverse=True)
    return retained_list


def _build_trainer_state(cfg, optimizer, epoch_state, pos_state, cumulative,
                         checkpoint_dir_abs, is_final, stopped_by_max):
    state = {
        "epoch": int(epoch_state),
        "next_position": int(pos_state),
        "optimizer_step": int(optimizer.step_count),
        "pending_gradient_accumulation": 0,
        "is_final": bool(is_final),
        "stopped_by_max_optimizer_steps": bool(stopped_by_max),
        "checkpoint_dir": checkpoint_dir_abs,
        "config_snapshot": config_to_dict(cfg),
        "saved_at": datetime.now().isoformat(),
    }
    state.update(cumulative)
    return state


def save_checkpoint(model, tokenizer, optimizer, cfg, checkpoint_dir_abs,
                    epoch_state, pos_state, cumulative, metrics_file,
                    is_final=False, reuse_existing=False,
                    stopped_by_max=False, verbose=True):
    """Save policy weights + FP32 optimizer state + trainer state to checkpoint dir."""
    checkpoint_dir_abs = os.path.abspath(checkpoint_dir_abs)
    os.makedirs(checkpoint_dir_abs, exist_ok=True)
    path = os.path.abspath(
        os.path.join(checkpoint_dir_abs, f"step_{optimizer.step_count:06d}")
    )
    start = time.perf_counter()
    fresh_save = False
    reused_existing = False

    if reuse_existing and os.path.isdir(path):
        opt_path = os.path.join(path, "optimizer_state.pt")
        state_path = os.path.join(path, "trainer_state.json")
        has_model = os.path.exists(os.path.join(path, "config.json"))
        has_weights = any(
            os.path.exists(os.path.join(path, name))
            for name in os.listdir(path)
            if name.endswith(".safetensors") or name.endswith(".bin")
        )
        if os.path.exists(opt_path) and os.path.exists(state_path) and has_model and has_weights:
            reused_existing = True
            existing_state = json.load(open(state_path, "r", encoding="utf-8"))
            if int(existing_state.get("optimizer_step", -1)) != optimizer.step_count:
                reused_existing = False
        else:
            reused_existing = False

    if not reused_existing:
        os.makedirs(path, exist_ok=True)
        model.config.use_cache = True
        model.save_pretrained(path, safe_serialization=True)
        tokenizer.save_pretrained(path)
        optimizer.save_state(os.path.join(path, "optimizer_state.pt"))
        fresh_save = True

    retained = _prune_checkpoints(cfg, checkpoint_dir_abs, path)
    elapsed = time.perf_counter() - start
    cumulative["cumulative_checkpoint_time_s"] += elapsed

    trainer_state = _build_trainer_state(
        cfg, optimizer, epoch_state, pos_state, cumulative,
        checkpoint_dir_abs, is_final, stopped_by_max,
    )
    trainer_state_path = os.path.join(path, "trainer_state.json")
    with open(trainer_state_path, "w", encoding="utf-8") as f:
        json.dump(trainer_state, f, indent=2)

    opt_file = os.path.join(path, "optimizer_state.pt")
    opt_bytes = os.path.getsize(opt_file) if os.path.exists(opt_file) else 0
    trainer_state_bytes = os.path.getsize(trainer_state_path)
    total_bytes = _directory_bytes(path)
    model_files_bytes = total_bytes - opt_bytes - trainer_state_bytes

    checkpoint_event = {
        "event": "checkpoint",
        "optimizer_step": optimizer.step_count,
        "epoch": int(epoch_state),
        "next_position": int(pos_state),
        "path": path,
        "is_final": bool(is_final),
        "fresh_save": fresh_save,
        "reused_existing": reused_existing,
        "save_time_s": elapsed,
        "cumulative_checkpoint_time_s": cumulative["cumulative_checkpoint_time_s"],
        "optimizer_state_file_bytes": opt_bytes,
        "model_and_tokenizer_files_bytes": model_files_bytes,
        "trainer_state_bytes": trainer_state_bytes,
        "checkpoint_total_bytes": total_bytes,
        "retained_checkpoints": retained,
    }
    metrics_file.write(json.dumps(checkpoint_event, ensure_ascii=False) + "\n")
    metrics_file.flush()
    if verbose:
        print(
            f"[checkpoint] step={optimizer.step_count} path={path} "
            f"final={is_final} fresh_save={fresh_save} reused={reused_existing} "
            f"total={total_bytes/1e9:.2f} GB save_time={elapsed:.2f}s "
            f"retained={len(retained)}",
            flush=True,
        )
    return checkpoint_event


def train(cfg, resume_from=None, verbose=True):
    """Run full-parameter GRPO training, optionally resuming from a checkpoint dir."""
    torch.backends.mps.matmul.allow_fp16_accumulation = False
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS backend is unavailable; torch-mps-amd AMD GPU acceleration required.")

    dtype = dtype_from_name(cfg.dtype)
    if cfg.cpu_threads is not None:
        torch.set_num_threads(cfg.cpu_threads)
    if cfg.train_sampling_policy == "legacy":
        print("WARNING: legacy rollout/scoring mismatch enabled for historical reproduction.", flush=True)
    os.makedirs(cfg.output_dir, exist_ok=True)
    checkpoint_dir_abs = os.path.abspath(cfg.checkpoint_dir)

    train_df = pd.read_parquet(cfg.train_parquet)
    if len(train_df) != 7473:
        raise RuntimeError(f"Expected official GSM8K train split with 7473 examples, got {len(train_df)}.")
    for _, row in train_df.iterrows():
        extra = row["extra_info"]
        split = str(extra["split"])
        if split != "train":
            raise RuntimeError(f"Training parquet contains non-train row (split={split}).")
    n_train = len(train_df)

    subset = _select_training_subset(n_train, cfg)
    tokenizer = load_tokenizer(cfg.model_name)

    # Precompute prompt token IDs and metadata for selected training rows only.
    prompt_ids_cache = {}
    prompt_text_cache = {}
    ground_truth_cache = {}
    question_raw_cache = {}
    for idx in subset:
        row = train_df.iloc[idx]
        rm = row["reward_model"]
        extra = row["extra_info"]
        messages = normalize_prompt(row["prompt"])
        prompt_ids_cache[idx] = prompt_to_ids(tokenizer, messages, cfg.train_enable_thinking)
        prompt_text_cache[idx] = messages[0]["content"]
        ground_truth_cache[idx] = rm["ground_truth"]
        question_raw_cache[idx] = extra["question"]

    policy_path = resume_from if resume_from is not None else cfg.model_path
    model = load_model(policy_path, cfg.dtype)
    model.config.use_cache = True

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": bool(cfg.gradient_checkpointing_use_reentrant)}
        )

    ref_model = None
    if cfg.kl_coef > 0.0:
        # Optional KL regularization uses a frozen reference copy of the original checkpoint weights.
        ref_model = load_model(cfg.model_name, cfg.dtype if cfg.reference_device == "mps" else "float32",
                               copy_to_mps=cfg.reference_device == "mps")
        ref_model.eval().requires_grad_(False)

    stop_ids = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()
    eos_cfg = getattr(model.generation_config, "eos_token_id", tokenizer.eos_token_id)
    if isinstance(eos_cfg, list):
        stop_ids.update(int(x) for x in eos_cfg)
    elif eos_cfg is not None:
        stop_ids.add(int(eos_cfg))

    named_params = list(model.named_parameters())
    params = [p for _, p in named_params]
    param_names = [n for n, _ in named_params]
    numel_total = sum(p.numel() for p in params)
    policy_gpu_bytes = sum(p.numel() * p.element_size() for p in params)
    optimizer_state_ram_bytes = 3 * numel_total * 4  # FP32 master + exp_avg + exp_avg_sq

    optimizer = OffloadedAdamW(
        params,
        lr=cfg.optimizer_lr,
        betas=tuple(float(b) for b in cfg.optimizer_betas),
        eps=cfg.optimizer_eps,
        weight_decay=cfg.optimizer_weight_decay,
        chunk_size=cfg.optimizer_chunk_size,
        param_names=param_names,
        cpu_quantize=cfg.optimizer_cpu_quantize,
        update_diagnostics=cfg.optimizer_update_diagnostics,
    )

    cumulative = _zero_cumulative()
    if resume_from is not None:
        resume_dir = os.path.abspath(resume_from)
        opt_state_path = os.path.join(resume_dir, "optimizer_state.pt")
        trainer_state_path = os.path.join(resume_dir, "trainer_state.json")
        if not os.path.exists(opt_state_path):
            raise FileNotFoundError(f"Missing optimizer checkpoint file: {opt_state_path}")
        if not os.path.exists(trainer_state_path):
            raise FileNotFoundError(f"Missing trainer state file: {trainer_state_path}")
        opt_state = torch.load(opt_state_path, map_location="cpu", weights_only=True)
        trainer_state = json.load(open(trainer_state_path, "r", encoding="utf-8"))
        previous_config = trainer_state.get("config_snapshot", {})
        for key in ("seed", "train_indices", "max_train_examples", "shuffle_train",
                    "validation_size", "validation_seed", "group_size",
                    "generation_batch_size", "dtype", "gradient_accumulation_steps",
                    "gradient_accumulation_dtype", "policy_iterations",
                    "train_sampling_policy", "train_temperature", "train_top_p", "train_top_k"):
            if key in previous_config and previous_config[key] != getattr(cfg, key):
                raise ValueError(f"Resume configuration differs in {key}; start a new run instead.")
        optimizer.load_state_dict(opt_state)
        if optimizer.step_count != int(trainer_state.get("optimizer_step", -1)):
            raise ValueError(
                f"Optimizer checkpoint step ({optimizer.step_count}) does not match "
                f"trainer_state optimizer_step ({trainer_state.get('optimizer_step')})."
            )
        pending_state = int(trainer_state.get("pending_gradient_accumulation", 0))
        if pending_state != 0:
            raise ValueError(
                f"Checkpoint has pending gradient accumulation ({pending_state}); "
                "checkpoints must be saved at optimizer-update boundaries."
            )
        # Resume hyperparameters are taken from the resume config while moments/master/step are restored.
        optimizer.lr = float(cfg.optimizer_lr)
        optimizer.betas = tuple(float(b) for b in cfg.optimizer_betas)
        optimizer.eps = float(cfg.optimizer_eps)
        optimizer.weight_decay = float(cfg.optimizer_weight_decay)
        optimizer.chunk_size = int(cfg.optimizer_chunk_size)

        epoch = int(trainer_state["epoch"])
        pos = int(trainer_state["next_position"])
        cumulative = {k: trainer_state.get(k, 0) for k in CUMULATIVE_KEYS}
        resume_start_consistency = verify_policy_master(model, optimizer, params)
        if not all(resume_start_consistency.values()):
            raise RuntimeError("Resume checkpoint policy and master weights are inconsistent.")
    else:
        epoch = 0
        pos = 0
        resume_start_consistency = verify_policy_master(model, optimizer, params)

    metrics_path = os.path.join(cfg.output_dir, "metrics.jsonl")
    samples_path = os.path.join(cfg.output_dir, "training_samples.jsonl")
    metrics_file = open(metrics_path, "a" if resume_from is not None else "w", encoding="utf-8")
    samples_file = open(samples_path, "a" if resume_from is not None else "w", encoding="utf-8")

    def observe_resources():
        gm = gpu_memory_stats()
        sm = system_memory_stats()
        if gm["driver_bytes"] > gm["recommended_max_bytes"]:
            raise RuntimeError("Observed MPS driver memory exceeds recommended maximum; reduce generation batch, response length, or offload the reference.")
        if gm["current_bytes"] > cumulative["cumulative_peak_gpu_current_bytes"]:
            cumulative["cumulative_peak_gpu_current_bytes"] = gm["current_bytes"]
        if gm["driver_bytes"] > cumulative["cumulative_peak_gpu_driver_bytes"]:
            cumulative["cumulative_peak_gpu_driver_bytes"] = gm["driver_bytes"]
        if sm["ram_used_bytes"] > cumulative["cumulative_peak_ram_used_bytes"]:
            cumulative["cumulative_peak_ram_used_bytes"] = sm["ram_used_bytes"]
        if sm["process_rss_bytes"] > cumulative["cumulative_peak_process_rss_bytes"]:
            cumulative["cumulative_peak_process_rss_bytes"] = sm["process_rss_bytes"]
        return gm, sm

    # Record initial model + optimizer memory footprint.
    initial_gm, initial_sm = observe_resources()
    cumulative["cumulative_peak_gpu_current_bytes"] = max(
        cumulative["cumulative_peak_gpu_current_bytes"], policy_gpu_bytes
    )

    gradient_accumulation_steps = cfg.gradient_accumulation_steps
    accum_count = 0
    active_count = 0
    active_tokens = 0
    pending_rollouts = []
    rollout_logp_mae = []
    clip_fractions = []
    cpu_grad_buffers = [None] * len(params) if cfg.gradient_accumulation_dtype == "float32_cpu" else None
    pending_rewards = []
    pending_group_stats = []
    pending_group_rewards = []
    pending_advantages = []
    pending_generation_tokens = 0
    pending_scored_tokens = 0
    pending_gen_time = 0.0
    pending_score_time = 0.0
    pending_loss_sum = 0.0
    pending_kl_scaled_sum = 0.0
    pending_window_gpu_current = 0
    pending_window_gpu_driver = 0
    pending_window_ram = 0
    pending_window_rss = 0

    stopped_by_max_steps = False
    total_new_optimizer_attempts = 0

    while epoch < cfg.epochs:
        order = _epoch_order(subset, cfg, epoch)
        qlen = len(order)
        if pos >= qlen:
            epoch += 1
            pos = 0
            continue

        while pos < qlen:
            if cfg.max_optimizer_steps is not None and optimizer.step_count >= cfg.max_optimizer_steps:
                stopped_by_max_steps = True
                break

            train_idx = order[pos]
            pos += 1
            prompt_ids = prompt_ids_cache[train_idx]
            gt = ground_truth_cache[train_idx]
            q_raw = question_raw_cache[train_idx]
            prompt_text = prompt_text_cache[train_idx]

            group_size = cfg.group_size
            completions = []
            rewards = []
            q_start_gen = time.perf_counter()
            for j in range(0, group_size, cfg.generation_batch_size):
                seed = cfg.seed + epoch * 100003 + train_idx * 1009 + j
                batch = _generate_batch(model, tokenizer, prompt_ids, gt, cfg, seed, stop_ids,
                                        min(cfg.generation_batch_size, group_size - j))
                completions.extend(batch)
                rewards.extend(item["reward"] for item in batch)
                gm, sm = observe_resources()
                pending_window_gpu_current = max(pending_window_gpu_current, gm["current_bytes"])
                pending_window_gpu_driver = max(pending_window_gpu_driver, gm["driver_bytes"])
                pending_window_ram = max(pending_window_ram, sm["ram_used_bytes"])
                pending_window_rss = max(pending_window_rss, sm["process_rss_bytes"])
            question_gen_time = time.perf_counter() - q_start_gen

            valid = [not (cfg.mask_truncated_completions and c["truncated"]) for c in completions]
            active_rewards = [reward for reward, include in zip(rewards, valid) if include]
            stats = (_compute_reward_stats(active_rewards, cfg) if active_rewards else
                     {"mean_reward": 0.0, "std_reward": 0.0, "advantages": []})
            active_adv = iter(stats["advantages"])
            advantages = [next(active_adv) if include else 0.0 for include in valid]
            group_mean = stats["mean_reward"]
            group_std = stats["std_reward"]
            group_reward_sum = sum(rewards)
            group_correct = sum(c["correct"] for c in completions)
            question_generation_tokens = sum(c["response_tokens"] for c in completions)

            # Log per-question generated completions, rewards and advantages.
            sample_event = {
                "event": "training_group",
                "epoch": epoch,
                "position": pos - 1,
                "train_row_index": train_idx,
                "train_dataset_index": train_idx,
                "question_raw": q_raw,
                "ground_truth": gt,
                "prompt": prompt_text,
                "group_size": group_size,
                "mean_reward": group_mean,
                "std_reward": group_std,
                "advantages": advantages,
                "completions": [
                    {
                        "completion_index": j,
                        "seed": c["batch_seed"],
                        "batch_position": c["batch_position"],
                        "rollout_logps": c["rollout_logps"],
                        "correct": c["correct"],
                        "canonical_format": c["canonical_format"],
                        "marker_count": c["marker_count"],
                        "masked": not valid[j],
                        "completion": c["completion"],
                        "response_tokens": c["response_tokens"],
                        "found_eos": c["found_eos"],
                        "truncated": c["truncated"],
                        "extracted_answer": c["extracted_answer"],
                        "reward": c["reward"],
                        "advantage": advantages[j],
                        "generation_time_s": c["gen_time"],
                    }
                    for j, c in enumerate(completions)
                ],
            }
            samples_file.write(json.dumps(sample_event, ensure_ascii=False) + "\n")
            samples_file.flush()

            pending_rewards.extend(rewards)
            pending_group_rewards.append(rewards)
            pending_group_stats.append({
                "train_row_index": train_idx,
                "epoch": epoch,
                "position": pos - 1,
                "rewards": rewards,
                "mean_reward": group_mean,
                "std_reward": group_std,
                "advantages": advantages,
            })
            pending_advantages.extend(advantages)
            pending_generation_tokens += question_generation_tokens
            pending_gen_time += question_gen_time

            # Score each completion sequentially with microbatch size 1.
            model.train()
            question_score_time = 0.0
            question_scored_tokens = 0
            for j, c in enumerate(completions):
                adv = float(advantages[j])
                response_ids = c["response_ids"]
                accum_count += 1
                if not valid[j] or not response_ids:
                    continue
                active_count += 1
                active_tokens += len(response_ids)
                if adv == 0.0 and cfg.kl_coef == 0.0:
                    continue
                result = _score_completion(
                    model, ref_model, prompt_ids, response_ids,
                    adv, cfg, dtype, old_logps=c["rollout_logps"])
                if cpu_grad_buffers is not None:
                    _offload_accumulated_grads(params, cpu_grad_buffers)
                if cfg.policy_iterations > 1:
                    pending_rollouts.append((prompt_ids, response_ids, adv,
                                             c["rollout_logps"], result["reference_logps"]))
                if result["rollout_logp_mae"] is not None:
                    rollout_logp_mae.append(result["rollout_logp_mae"])
                    clip_fractions.append(result["clip_fraction"])
                pending_scored_tokens += len(response_ids)
                pending_loss_sum += result["loss_scaled"]
                pending_score_time += result["score_time"]
                pending_kl_scaled_sum += result["kl_loss_scaled"]
                question_scored_tokens += len(response_ids)
                question_score_time += result["score_time"]
                gm, sm = observe_resources()
                pending_window_gpu_current = max(pending_window_gpu_current, gm["current_bytes"])
                pending_window_gpu_driver = max(pending_window_gpu_driver, gm["driver_bytes"])
                pending_window_ram = max(pending_window_ram, sm["ram_used_bytes"])
                pending_window_rss = max(pending_window_rss, sm["process_rss_bytes"])

            # Cumulative counters for the processed question.
            cumulative["completed_questions"] += 1
            cumulative["completed_groups"] += 1
            cumulative["completed_completions"] += group_size
            cumulative["cumulative_reward_sum"] += float(group_reward_sum)
            cumulative["cumulative_correct_completions"] += group_correct
            cumulative["cumulative_generated_tokens"] += question_generation_tokens
            cumulative["cumulative_scored_tokens"] += question_scored_tokens
            cumulative["cumulative_gen_time_s"] += question_gen_time
            cumulative["cumulative_scoring_time_s"] += question_score_time
            cumulative["cumulative_training_time_s"] += question_gen_time + question_score_time

            boundary = accum_count == gradient_accumulation_steps or pos == qlen
            optimizer_update_time = 0.0
            optimizer_stats = None
            gradients_present = False
            actual_update = False
            skipped_zero_grad = False

            if boundary:
                gradients_present = (any(g is not None for g in cpu_grad_buffers)
                                     if cpu_grad_buffers is not None else any(p.grad is not None for p in params))
                multiplier = gradient_multiplier(cfg.loss_type, gradient_accumulation_steps,
                                                 active_count, active_tokens, cfg.loss_scale)
                # Scale logged objective to the actual (possibly partial) window.
                loss_multiplier = multiplier * cfg.loss_scale if multiplier is not None else 0.0
                pending_loss_sum *= loss_multiplier
                pending_kl_scaled_sum *= loss_multiplier
                if gradients_present:
                    torch.mps.synchronize()
                    opt_start = time.perf_counter()
                    optimizer_stats = optimizer.step(grad_clip=cfg.grad_clip, grads_cpu=cpu_grad_buffers,
                                                     grad_multiplier=multiplier)
                    optimizer.zero_grad(set_to_none=True)
                    if cpu_grad_buffers is not None:
                        cpu_grad_buffers = [None] * len(params)
                    torch.mps.synchronize()
                    optimizer_update_time = time.perf_counter() - opt_start
                    skipped_zero_grad = bool(optimizer_stats.get("skipped_zero_grad", False))
                    actual_update = not skipped_zero_grad
                    cumulative["cumulative_optimizer_time_s"] += optimizer_update_time
                    cumulative["cumulative_training_time_s"] += optimizer_update_time
                if actual_update:
                    cumulative["cumulative_loss_sum"] += pending_loss_sum
                else:
                    cumulative["cumulative_skipped_zero_grad_updates"] += 1

                gm, sm = observe_resources()
                pending_window_gpu_current = max(pending_window_gpu_current, gm["current_bytes"])
                pending_window_gpu_driver = max(pending_window_gpu_driver, gm["driver_bytes"])
                pending_window_ram = max(pending_window_ram, sm["ram_used_bytes"])
                pending_window_rss = max(pending_window_rss, sm["process_rss_bytes"])

                n_completions_window = len(pending_rewards)
                window_mean_reward = (
                    sum(pending_rewards) / n_completions_window
                    if n_completions_window > 0 else 0.0
                )
                grad_norm_raw = None
                grad_norm_clipped = None
                clip_coef = None
                params_with_grad = 0
                gradient_finite = True
                if optimizer_stats is not None:
                    grad_norm_raw = float(optimizer_stats["grad_norm"])
                    clip_coef = float(optimizer_stats["clip_coef"])
                    params_with_grad = int(optimizer_stats["params_with_grad"])
                    gradient_finite = math.isfinite(grad_norm_raw)
                    grad_norm_clipped = grad_norm_raw * clip_coef if clip_coef < 1.0 else grad_norm_raw

                event_type = "optimizer_update" if actual_update else "optimizer_update_skipped"
                optimizer_event = {
                    "event": event_type,
                    "optimizer_step": optimizer.step_count,
                    "epoch": epoch,
                    "train_row_indices": [g["train_row_index"] for g in pending_group_stats],
                    "group_stats": pending_group_stats,
                    "rewards": pending_rewards,
                    "group_rewards": pending_group_rewards,
                    "advantages": pending_advantages,
                    "mean_reward": float(window_mean_reward),
                    "n_completions": n_completions_window,
                    "active_completions": active_count,
                    "active_tokens": active_tokens,
                    "rollout_logp_mae": sum(rollout_logp_mae)/len(rollout_logp_mae) if rollout_logp_mae else None,
                    "clip_fraction": sum(clip_fractions)/len(clip_fractions) if clip_fractions else None,
                    "optimizer_update_diagnostics": {k: v for k, v in (optimizer_stats or {}).items() if k in {"changed_elements", "changed_fraction", "master_update_l2", "quantized_update_l2"}},
                    "n_groups": len(pending_group_stats),
                    "loss": float(pending_loss_sum),
                    "kl_scaled_term_sum": float(pending_kl_scaled_sum),
                    "grad_norm_raw": grad_norm_raw,
                    "grad_norm_clipped": grad_norm_clipped,
                    "clip_coef": clip_coef,
                    "params_with_grad": params_with_grad,
                    "gradient_finite": gradient_finite,
                    "gradients_present": bool(gradients_present),
                    "skipped_zero_gradient_update": bool(not actual_update),
                    "optimizer_update_attempted": bool(gradients_present),
                    "optimizer_update_time_s": optimizer_update_time,
                    "tokens_generated": pending_generation_tokens,
                    "scored_response_tokens": pending_scored_tokens,
                    "generation_time_s": pending_gen_time,
                    "scoring_time_s": pending_score_time,
                    "step_phase_time_s": pending_gen_time + pending_score_time + optimizer_update_time,
                    "generation_tokens_per_s": pending_generation_tokens / max(pending_gen_time, 1e-9),
                    "scoring_tokens_per_s": pending_scored_tokens / max(pending_score_time, 1e-9),
                    "optimizer_updates_per_s": (1.0 / optimizer_update_time) if actual_update and optimizer_update_time > 0 else None,
                    "window_gpu_peak_current_bytes": pending_window_gpu_current,
                    "window_gpu_peak_driver_bytes": pending_window_gpu_driver,
                    "window_gpu_peak_driver_mb": pending_window_gpu_driver / 1e6,
                    "window_ram_peak_used_bytes": pending_window_ram,
                    "window_process_rss_peak_bytes": pending_window_rss,
                    "cumulative_gpu_peak_current_bytes": cumulative["cumulative_peak_gpu_current_bytes"],
                    "cumulative_gpu_peak_driver_bytes": cumulative["cumulative_peak_gpu_driver_bytes"],
                    "cumulative_gpu_peak_driver_mb": cumulative["cumulative_peak_gpu_driver_bytes"] / 1e6,
                    "cumulative_ram_peak_used_bytes": cumulative["cumulative_peak_ram_used_bytes"],
                    "cumulative_process_rss_peak_bytes": cumulative["cumulative_peak_process_rss_bytes"],
                    "gpu_current_bytes": gm["current_bytes"],
                    "gpu_driver_bytes": gm["driver_bytes"],
                    "gpu_recommended_max_bytes": gm["recommended_max_bytes"],
                    "ram_used_bytes": sm["ram_used_bytes"],
                    "ram_percent": sm["ram_percent"],
                    "process_rss_bytes": sm["process_rss_bytes"],
                    "optimizer_state_ram_bytes": optimizer_state_ram_bytes,
                    "policy_gpu_bytes": policy_gpu_bytes,
                    "cumulative_completed_questions": cumulative["completed_questions"],
                    "cumulative_completed_groups": cumulative["completed_groups"],
                    "cumulative_completed_completions": cumulative["completed_completions"],
                    "cumulative_reward_sum": cumulative["cumulative_reward_sum"],
                    "cumulative_mean_reward": (
                        cumulative["cumulative_reward_sum"] / cumulative["completed_completions"]
                        if cumulative["completed_completions"] > 0 else 0.0
                    ),
                    "cumulative_generated_tokens": cumulative["cumulative_generated_tokens"],
                    "cumulative_scored_tokens": cumulative["cumulative_scored_tokens"],
                    "cumulative_loss_sum": cumulative["cumulative_loss_sum"],
                    "cumulative_optimizer_steps": optimizer.step_count,
                    "cumulative_mean_loss_per_update": (
                        cumulative["cumulative_loss_sum"] / optimizer.step_count
                        if optimizer.step_count > 0 else None
                    ),
                    "cumulative_skipped_zero_grad_updates": cumulative["cumulative_skipped_zero_grad_updates"],
                    "cumulative_gen_time_s": cumulative["cumulative_gen_time_s"],
                    "cumulative_scoring_time_s": cumulative["cumulative_scoring_time_s"],
                    "cumulative_optimizer_time_s": cumulative["cumulative_optimizer_time_s"],
                    "cumulative_training_time_s": cumulative["cumulative_training_time_s"],
                    "cumulative_checkpoint_time_s": cumulative["cumulative_checkpoint_time_s"],
                    "cumulative_generation_tokens_per_s": (
                        cumulative["cumulative_generated_tokens"] / cumulative["cumulative_gen_time_s"]
                        if cumulative["cumulative_gen_time_s"] > 0 else 0.0
                    ),
                    "cumulative_scoring_tokens_per_s": (
                        cumulative["cumulative_scored_tokens"] / cumulative["cumulative_scoring_time_s"]
                        if cumulative["cumulative_scoring_time_s"] > 0 else 0.0
                    ),
                    "cumulative_training_tokens_per_s": (
                        cumulative["cumulative_generated_tokens"] / cumulative["cumulative_training_time_s"]
                        if cumulative["cumulative_training_time_s"] > 0 else 0.0
                    ),
                }
                optimizer_logged = (
                    (not actual_update)
                    or (optimizer.step_count % cfg.log_every_steps == 0)
                )
                if optimizer_logged:
                    metrics_file.write(json.dumps(optimizer_event, ensure_ascii=False) + "\n")
                    metrics_file.flush()
                total_new_optimizer_attempts += 1
                if verbose and optimizer_logged:
                    print(
                        f"[{event_type}] step={optimizer.step_count} epoch={epoch} "
                        f"completions={n_completions_window} mean_reward={window_mean_reward:.4f} "
                        f"loss={pending_loss_sum:.6f} grad_raw={grad_norm_raw} "
                        f"grad_clipped={grad_norm_clipped} clip={clip_coef} "
                        f"GPU_driver_peak={pending_window_gpu_driver/1e6:.1f}MB "
                        f"RAM={sm['ram_percent']:.1f}% "
                        f"gen={pending_gen_time:.2f}s score={pending_score_time:.2f}s opt={optimizer_update_time:.2f}s",
                        flush=True,
                    )

                # Optional additional clipped optimization iterations. The recorded
                # behavior log-probs and frozen reference scores never change.
                # Only checkpoint after the complete rollout window.
                window_start_step = optimizer.step_count - int(actual_update)
                if actual_update and pending_rollouts:
                    for iteration in range(1, cfg.policy_iterations):
                        if cfg.max_optimizer_steps is not None and optimizer.step_count >= cfg.max_optimizer_steps:
                            break
                        reuse_loss = 0.0
                        reuse_time = 0.0
                        reuse_tokens = 0
                        fractions = []
                        for prompt, response, adv, old, ref in pending_rollouts:
                            result = _score_completion(model, ref_model, prompt, response, adv, cfg,
                                                       dtype, old_logps=old, reference_logps=ref)
                            if cpu_grad_buffers is not None:
                                _offload_accumulated_grads(params, cpu_grad_buffers)
                            reuse_loss += result["loss_scaled"] * loss_multiplier
                            reuse_time += result["score_time"]
                            reuse_tokens += len(response)
                            fractions.append(result["clip_fraction"])
                            observe_resources()
                        torch.mps.synchronize()
                        opt_start = time.perf_counter()
                        new_stats = optimizer.step(grad_clip=cfg.grad_clip, grads_cpu=cpu_grad_buffers,
                                                   grad_multiplier=multiplier)
                        optimizer.zero_grad(set_to_none=True)
                        if cpu_grad_buffers is not None:
                            cpu_grad_buffers = [None] * len(params)
                        torch.mps.synchronize()
                        opt_time = time.perf_counter() - opt_start
                        cumulative["cumulative_scored_tokens"] += reuse_tokens
                        cumulative["cumulative_scoring_time_s"] += reuse_time
                        cumulative["cumulative_optimizer_time_s"] += opt_time
                        cumulative["cumulative_training_time_s"] += reuse_time + opt_time
                        if new_stats.get("skipped_zero_grad"):
                            cumulative["cumulative_skipped_zero_grad_updates"] += 1
                        else:
                            cumulative["cumulative_loss_sum"] += reuse_loss
                        metrics_file.write(json.dumps({
                            "event": "optimizer_reuse_update_skipped" if new_stats.get("skipped_zero_grad") else "optimizer_reuse_update",
                            "optimizer_step": optimizer.step_count, "policy_iteration": iteration + 1,
                            "train_row_indices": [g["train_row_index"] for g in pending_group_stats],
                            "loss": reuse_loss, "clip_fraction": sum(fractions) / len(fractions),
                            "scoring_time_s": reuse_time, "optimizer_update_time_s": opt_time,
                            "scored_response_tokens": reuse_tokens, **new_stats,
                        }) + "\n")
                        metrics_file.flush()
                        observe_resources()
                        if new_stats.get("skipped_zero_grad"):
                            break
                # Reset gradient accumulation window.
                accum_count = 0
                active_count = 0
                active_tokens = 0
                pending_rollouts = []
                rollout_logp_mae = []
                clip_fractions = []
                pending_rewards = []
                pending_group_stats = []
                pending_group_rewards = []
                pending_advantages = []
                pending_generation_tokens = 0
                pending_scored_tokens = 0
                pending_gen_time = 0.0
                pending_score_time = 0.0
                pending_loss_sum = 0.0
                pending_kl_scaled_sum = 0.0
                pending_window_gpu_current = 0
                pending_window_gpu_driver = 0
                pending_window_ram = 0
                pending_window_rss = 0

                if (cfg.model_checkpoint_every_steps and optimizer.step_count > window_start_step
                        and optimizer.step_count // cfg.model_checkpoint_every_steps > window_start_step // cfg.model_checkpoint_every_steps):
                    model_dir = os.path.join(cfg.output_dir, "model_checkpoints", f"step_{optimizer.step_count:06d}")
                    light_start = time.perf_counter()
                    model.save_pretrained(model_dir, safe_serialization=True)
                    tokenizer.save_pretrained(model_dir)
                    elapsed = time.perf_counter() - light_start
                    cumulative["cumulative_checkpoint_time_s"] += elapsed
                    metrics_file.write(json.dumps({"event": "model_checkpoint", "path": model_dir,
                                                    "optimizer_step": optimizer.step_count,
                                                    "save_time_s": elapsed}) + "\n")
                    metrics_file.flush()
                    _prune_checkpoints(cfg, os.path.dirname(model_dir), model_dir)
                if (optimizer.step_count > window_start_step and
                    optimizer.step_count // cfg.checkpoint_every_steps > window_start_step // cfg.checkpoint_every_steps):
                    save_checkpoint(
                        model, tokenizer, optimizer, cfg,
                        checkpoint_dir_abs, epoch, pos, cumulative,
                        metrics_file, is_final=False, reuse_existing=False,
                        stopped_by_max=False, verbose=verbose,
                    )

        if stopped_by_max_steps:
            break
        epoch += 1
        pos = 0

    assert accum_count == 0, "Cannot save a final checkpoint with pending gradients"
    # Final checkpoint: reuse an existing checkpoint at the same optimizer step if valid;
    # otherwise write a fresh checkpoint.
    reuse_final = False
    if optimizer.step_count >= 0:
        final_path = os.path.abspath(
            os.path.join(checkpoint_dir_abs, f"step_{optimizer.step_count:06d}")
        )
        if os.path.isdir(final_path):
            opt_file = os.path.join(final_path, "optimizer_state.pt")
            state_file = os.path.join(final_path, "trainer_state.json")
            if os.path.exists(opt_file) and os.path.exists(state_file):
                try:
                    existing_state = json.load(open(state_file, "r", encoding="utf-8"))
                    reuse_final = (
                        int(existing_state.get("optimizer_step", -1)) == optimizer.step_count
                        and any(
                            os.path.exists(os.path.join(final_path, name))
                            for name in os.listdir(final_path)
                            if name.endswith(".safetensors") or name.endswith(".bin")
                        )
                        and os.path.exists(os.path.join(final_path, "config.json"))
                    )
                except Exception:
                    reuse_final = False

    checkpoint_event = save_checkpoint(
        model, tokenizer, optimizer, cfg,
        checkpoint_dir_abs, epoch, pos, cumulative,
        metrics_file, is_final=True, reuse_existing=reuse_final,
        stopped_by_max=stopped_by_max_steps, verbose=verbose,
    )
    final_checkpoint_path = checkpoint_event["path"]

    # Final numerical stability and parameter-update verification.
    final_consistency = verify_policy_master(model, optimizer, params)
    weights_finite = bool(
        final_consistency["master_finite"] and final_consistency["policy_finite"]
    )

    mean_loss_per_update = (
        cumulative["cumulative_loss_sum"] / optimizer.step_count
        if optimizer.step_count > 0 else None
    )
    cumulative_completions = cumulative["completed_completions"]
    cumulative_mean_reward = (
        cumulative["cumulative_reward_sum"] / cumulative_completions
        if cumulative_completions > 0 else 0.0
    )
    cumulative_correct_rate = (
        cumulative["cumulative_correct_completions"] / cumulative_completions
        if cumulative_completions > 0 else 0.0
    )
    total_runtime = cumulative["cumulative_training_time_s"] + cumulative["cumulative_checkpoint_time_s"]

    summary = {
        "config": config_to_dict(cfg),
        "resumed_from": resume_from,
        "final_checkpoint_path": final_checkpoint_path,
        "checkpoint_dir": checkpoint_dir_abs,
        "trainer_state_path": os.path.join(final_checkpoint_path, "trainer_state.json"),
        "optimizer_steps": int(optimizer.step_count),
        "optimizer_updates": int(optimizer.step_count),
        "skipped_zero_gradient_updates": int(cumulative["cumulative_skipped_zero_grad_updates"]),
        "completed_questions": int(cumulative["completed_questions"]),
        "completed_groups": int(cumulative["completed_groups"]),
        "completed_completions": int(cumulative["completed_completions"]),
        "cumulative_reward_sum": float(cumulative["cumulative_reward_sum"]),
        "cumulative_correct_completions": int(cumulative["cumulative_correct_completions"]),
        "mean_reward": float(cumulative_mean_reward),
        "correct_reward_rate": float(cumulative_correct_rate),
        "cumulative_generated_tokens": int(cumulative["cumulative_generated_tokens"]),
        "cumulative_scored_tokens": int(cumulative["cumulative_scored_tokens"]),
        "cumulative_loss_sum": float(cumulative["cumulative_loss_sum"]),
        "mean_loss_per_optimizer_update": mean_loss_per_update,
        "cumulative_gen_time_s": float(cumulative["cumulative_gen_time_s"]),
        "cumulative_scoring_time_s": float(cumulative["cumulative_scoring_time_s"]),
        "cumulative_optimizer_time_s": float(cumulative["cumulative_optimizer_time_s"]),
        "cumulative_training_time_s": float(cumulative["cumulative_training_time_s"]),
        "cumulative_checkpoint_time_s": float(cumulative["cumulative_checkpoint_time_s"]),
        "cumulative_total_run_time_s": float(total_runtime),
        "cumulative_generation_tokens_per_s": (
            cumulative["cumulative_generated_tokens"] / cumulative["cumulative_gen_time_s"]
            if cumulative["cumulative_gen_time_s"] > 0 else 0.0
        ),
        "cumulative_scoring_tokens_per_s": (
            cumulative["cumulative_scored_tokens"] / cumulative["cumulative_scoring_time_s"]
            if cumulative["cumulative_scoring_time_s"] > 0 else 0.0
        ),
        "cumulative_training_tokens_per_s": (
            cumulative["cumulative_generated_tokens"] / cumulative["cumulative_training_time_s"]
            if cumulative["cumulative_training_time_s"] > 0 else 0.0
        ),
        "cumulative_optimizer_updates_per_s": (
            optimizer.step_count / cumulative["cumulative_optimizer_time_s"]
            if cumulative["cumulative_optimizer_time_s"] > 0 else 0.0
        ),
        "cumulative_peak_gpu_current_bytes": int(cumulative["cumulative_peak_gpu_current_bytes"]),
        "cumulative_peak_gpu_current_mb": cumulative["cumulative_peak_gpu_current_bytes"] / 1e6,
        "cumulative_peak_gpu_driver_bytes": int(cumulative["cumulative_peak_gpu_driver_bytes"]),
        "cumulative_peak_gpu_driver_mb": cumulative["cumulative_peak_gpu_driver_bytes"] / 1e6,
        "gpu_recommended_max_bytes": int(torch.mps.recommended_max_memory()),
        "gpu_recommended_max_mb": torch.mps.recommended_max_memory() / 1e6,
        "within_vram_limit": bool(
            cumulative["cumulative_peak_gpu_driver_bytes"] <= torch.mps.recommended_max_memory()
        ),
        "cumulative_peak_ram_used_bytes": int(cumulative["cumulative_peak_ram_used_bytes"]),
        "cumulative_peak_ram_used_percent": cumulative["cumulative_peak_ram_used_bytes"] / psutil.virtual_memory().total * 100.0,
        "cumulative_peak_process_rss_bytes": int(cumulative["cumulative_peak_process_rss_bytes"]),
        "optimizer_state_ram_bytes": optimizer_state_ram_bytes,
        "optimizer_state_ram_gb": optimizer_state_ram_bytes / 1e9,
        "policy_gpu_bytes": policy_gpu_bytes,
        "policy_gpu_gb": policy_gpu_bytes / 1e9,
        "trainable_parameter_count": len(params),
        "trainable_numel": numel_total,
        "gradient_checkpointing_enabled": bool(model.is_gradient_checkpointing),
        "gradient_checkpointing_use_reentrant": bool(cfg.gradient_checkpointing_use_reentrant),
        "microbatch_size": cfg.microbatch_size,
        "group_size": cfg.group_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "stopped_by_max_optimizer_steps": bool(stopped_by_max_steps),
        "weights_finite": weights_finite,
        "final_policy_master_consistency": final_consistency,
        "start_policy_master_consistency": resume_start_consistency,
        "metrics_path": metrics_path,
        "training_samples_path": samples_path,
        "summary_path": os.path.join(cfg.output_dir, "summary.json"),
    }

    with open(os.path.join(cfg.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    metrics_file.close()
    samples_file.close()

    if verbose:
        print("[train summary]")
        print(json.dumps(summary, indent=2))

    if not weights_finite:
        raise RuntimeError("Numerical stability check failed: non-finite weights detected.")
    if not final_consistency["policy_matches_fp32_master_quantized"]:
        raise RuntimeError("GPU policy parameters do not match quantized FP32 master weights.")
    if not summary["within_vram_limit"]:
        raise RuntimeError(
            f"Observed GPU driver peak ({summary['cumulative_peak_gpu_driver_bytes']} bytes) "
            "exceeded recommended VRAM limit."
        )
    return summary


if __name__ == "__main__":
    import argparse
    from .config import load_config

    parser = argparse.ArgumentParser(description="Full-parameter GRPO training for Qwen3 GSM8K")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume-from", default=None, help="Checkpoint directory to resume from.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument("--max-optimizer-steps", type=int, default=None, help="Optional optimizer-step limit.")
    parser.add_argument("--lr", type=float, default=None, help="Override optimizer learning rate.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
        cfg.checkpoint_dir = os.path.join(args.output_dir, "checkpoints")
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.max_optimizer_steps is not None:
        cfg.max_optimizer_steps = args.max_optimizer_steps
    if args.lr is not None:
        cfg.optimizer_lr = args.lr
    from .config import validate_config
    validate_config(cfg)
    train(cfg, resume_from=args.resume_from)
