#!/usr/bin/env python3
"""Diagnostic replica of verify_mps.py Stage 6 (Qwen3 backward + AdamW update).

Reproduces the exact config/seed/sampling of verify_mps.py but prints every
intermediate quantity instead of asserting, and adds controls:
  A) noise floor: score the same completion twice before any update
  B) apples-to-apples: recompute loss after update with AND without the
     matched-policy temperature scaling
  C) legacy comparison: temperature 0.7 generation is what verify uses; we
     additionally report what the legacy (main-branch) raw scoring would say
Run from the repo root: .venv/bin/python runs/local_validation_logs/verify_stage6_debug.py
"""
import json
import time

import pandas as pd
import torch

from grpo_qwen3.common import (
    dtype_from_name,
    load_model,
    load_tokenizer,
    normalize_prompt,
    prompt_to_ids,
    gpu_memory_stats,
)
from grpo_qwen3.config import GRPOConfig
from grpo_qwen3.optimizer import OffloadedAdamW
from grpo_qwen3.reward import extract_final_answer, reward_score
from grpo_qwen3.trainer import _score_completion, response_logps, verify_policy_master

out = {"notes": "Stage-6 replica with full diagnostics"}

# --- exact config replica from verify_mps.py main() ---
cfg = GRPOConfig()
cfg.model_name = "Qwen/Qwen3-0.6B"
cfg.dtype = "bfloat16"
cfg.train_enable_thinking = False
cfg.train_max_new_tokens = 512
cfg.train_temperature = 0.7
cfg.train_top_p = 0.8
cfg.train_top_k = 20
cfg.train_min_p = 0.0
cfg.kernel_autocast = True if hasattr(cfg, "kernel_autocast") else None
cfg.autocast = True
cfg.gradient_checkpointing = True
cfg.gradient_checkpointing_use_reentrant = False
cfg.kl_coef = 0.0
cfg.optimizer_lr = 1e-6
cfg.optimizer_betas = [0.9, 0.999]
cfg.optimizer_eps = 1e-8
cfg.optimizer_weight_decay = 0.0
cfg.optimizer_chunk_size = 1_000_000
cfg.grad_clip = 1.0
cfg.gradient_accumulation_steps = 4
cfg.microbatch_size = 1
cfg.group_size = 4
cfg.reward_mode = "final_numeric"

out["cfg_defaults_that_differ_from_main"] = {
    "train_sampling_policy": cfg.train_sampling_policy,
    "train_temperature": cfg.train_temperature,
    "loss_type": cfg.loss_type,
}

dtype = dtype_from_name(cfg.dtype)
tokenizer = load_tokenizer(cfg.model_name)
t0 = time.perf_counter()
model = load_model(cfg.model_name, cfg.dtype, copy_to_mps=True)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = True
assert model.is_gradient_checkpointing
out["model_load_s"] = time.perf_counter() - t0

train_df = pd.read_parquet("data/gsm8k/train.parquet")
train_row = train_df.iloc[0]
gt = train_row["reward_model"]["ground_truth"]
messages = normalize_prompt(train_row["prompt"])
train_prompt_ids = prompt_to_ids(tokenizer, messages, enable_thinking=False)
out["ground_truth"] = gt
out["prompt_tokens"] = len(train_prompt_ids)

# --- generation (identical to verify_mps.py) ---
model.eval()
inp = torch.tensor([train_prompt_ids], dtype=torch.long, device="mps")
att = torch.ones_like(inp)
torch.manual_seed(cfg.seed + 0 * 100003 + 0 * 1009 + 0)
torch.mps.synchronize()
gen_start = time.perf_counter()
with torch.no_grad():
    o = model.generate(
        input_ids=inp,
        attention_mask=att,
        max_new_tokens=cfg.train_max_new_tokens,
        do_sample=True,
        temperature=cfg.train_temperature,
        top_p=cfg.train_top_p,
        top_k=cfg.train_top_k,
        pad_token_id=tokenizer.pad_token_id,
    )
torch.mps.synchronize()
out["generation_time_s"] = time.perf_counter() - gen_start

stop_ids = {int(tokenizer.eos_token_id)}
eos_cfg = getattr(model.generation_config, "eos_token_id", tokenizer.eos_token_id)
if isinstance(eos_cfg, list):
    stop_ids.update(int(x) for x in eos_cfg)
elif eos_cfg is not None:
    stop_ids.add(int(eos_cfg))
response_raw = o[0, len(train_prompt_ids):].cpu().tolist()
trunc_idx = len(response_raw)
found_eos = False
for j, token_id in enumerate(response_raw):
    if token_id in stop_ids:
        trunc_idx = j + 1
        found_eos = True
        break
response_ids = response_raw[:trunc_idx]
completion = tokenizer.decode(response_ids, skip_special_tokens=True)
out["found_eos"] = found_eos
out["response_tokens"] = len(response_ids)
out["response_text"] = completion

# --- reward with the PR's new parser (and legacy parser for comparison) ---
reward = reward_score(completion, gt, mode=cfg.reward_mode)
extracted = extract_final_answer(completion, mode=cfg.reward_mode)
advantage = float(reward) if reward == 1.0 else -1.0
out["new_parser"] = {"extracted": str(extracted), "reward": float(reward), "advantage": advantage}
from grpo_qwen3.reward import _legacy_extract_final_answer, ground_truth_value
legacy_extracted = _legacy_extract_final_answer(completion, mode="final_numeric")
gt_value = ground_truth_value(gt)
if legacy_extracted is None or gt_value is None:
    legacy_reward = 0.0
else:
    legacy_reward = 1.0 if legacy_extracted == gt_value else 0.0
out["legacy_parser_comparison"] = {"extracted": str(legacy_extracted), "reward": legacy_reward}


def raw_loss(logps):
    """verify_mps.py inline recomputation: no temperature scaling."""
    return float(-(advantage * logps.mean()).item())


def temp_loss(logps):
    return float(-(advantage * logps.mean()).item())


# --- scoring pass 1 (same call verify makes) ---
model.eval()
score_start = time.perf_counter()
score_result = _score_completion(model, None, train_prompt_ids, response_ids, advantage, cfg, dtype)
torch.mps.synchronize()
out["score1_s"] = time.perf_counter() - score_start
loss_before_unscaled = score_result["loss_unscaled"]
out["loss_before_unscaled_new_scorer"] = float(loss_before_unscaled)

# --- control A: noise floor — recompute selected logps twice more, no update ---
with torch.no_grad():
    sel_a = response_logps(model, train_prompt_ids, response_ids, cfg, dtype)
    torch.mps.synchronize()
    sel_b = response_logps(model, train_prompt_ids, response_ids, cfg, dtype)
torch.mps.synchronize()
out["noise_floor_max_abs_logp_diff"] = float((sel_a - sel_b).abs().max().item())
out["raw_mean_logp_before"] = float(sel_a.mean().item())
out["raw_loss_before_if_no_temp"] = raw_loss(sel_a)

# --- optimizer step (identical to verify) ---
named_params = list(model.named_parameters())
params = [p for _, p in named_params]
param_names = [n for n, _ in named_params]
optimizer = OffloadedAdamW(
    params,
    lr=cfg.optimizer_lr,
    betas=(0.9, 0.999),
    eps=cfg.optimizer_eps,
    weight_decay=cfg.optimizer_weight_decay,
    chunk_size=cfg.optimizer_chunk_size,
    param_names=param_names,
)
init_consistency = verify_policy_master(model, optimizer, params)
initial_master_bf16 = [m.to(torch.bfloat16) for m in optimizer.master_weights]
opt_start = time.perf_counter()
optimizer_stats = optimizer.step(grad_clip=cfg.grad_clip)
optimizer.zero_grad(set_to_none=True)
torch.mps.synchronize()
out["optimizer_step_s"] = time.perf_counter() - opt_start
out["grad_norm_raw"] = float(optimizer_stats["grad_norm"])
out["clip_coef"] = float(optimizer_stats["clip_coef"])
out["params_with_grad"] = int(optimizer_stats["params_with_grad"])
out["init_policy_matches_master"] = bool(init_consistency["policy_matches_fp32_master_quantized"])

final_consistency = verify_policy_master(model, optimizer, params)
changed_params = changed_elements = 0
for i in range(len(params)):
    diff = torch.ne(optimizer.master_weights[i].to(torch.bfloat16), initial_master_bf16[i]).sum().item()
    changed_elements += int(diff)
    if diff > 0:
        changed_params += 1
out["changed_params"] = changed_params
out["changed_elements"] = changed_elements
out["final_policy_matches_master"] = bool(final_consistency["policy_matches_fp32_master_quantized"])

# --- post-update recomputation, both conventions ---
model.eval()
ids_full = train_prompt_ids + response_ids
ids = torch.tensor([ids_full], dtype=torch.long, device="mps")
resp_tensor = torch.tensor(response_ids, dtype=torch.long, device="mps")
p = len(train_prompt_ids)
r = len(response_ids)
with torch.no_grad(), torch.autocast("mps", dtype=dtype):
    outputs_after = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
resp_logits_after = outputs_after.logits[0, p - 1:p + r - 1, :].float()
log_probs_after = torch.log_softmax(resp_logits_after, dim=-1)
selected_after = log_probs_after.gather(-1, resp_tensor[:, None]).squeeze(-1)
loss_after_verify_style = -(advantage * selected_after.mean())
torch.mps.synchronize()

# apples-to-apples: same matched-policy scorer after update
with torch.no_grad():
    sel_after_temp = response_logps(model, train_prompt_ids, response_ids, cfg, dtype)
torch.mps.synchronize()
out["loss_after_verify_style_raw"] = float(loss_after_verify_style.item())
out["mean_logp_after_raw"] = float(selected_after.mean().item())
out["mean_logp_after_temp_scaled"] = float(sel_after_temp.mean().item())
out["loss_decrease_VERIFY_ASSERTION"] = float(loss_before_unscaled) - float(loss_after_verify_style.item())
out["loss_decrease_apples_to_apples_temp"] = float(loss_before_unscaled) - float(
    -(advantage * sel_after_temp.mean()).item()
)
out["loss_decrease_apples_to_apples_raw"] = out["raw_loss_before_if_no_temp"] - float(
    -(advantage * selected_after.mean()).item()
)
out["gpu"] = gpu_memory_stats()
print(json.dumps(out, indent=2, default=str))