#!/usr/bin/env python3
"""Verify AMD MPS acceleration via torch-mps-amd: inference, backpropagation,
parameter updates, Qwen3 inference parity, gradient checkpointing, and a real
Qwen3 optimizer update.

Run after installing torch-mps-amd:
    cd grpo-qwen3
    ../grpo-qwen3/.venv/bin/python verify_mps.py
"""

import json
import os
import time
import torch
import torch.nn as nn
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM

from grpo_qwen3.common import (
    dtype_from_name,
    gpu_memory_stats,
    load_model,
    load_tokenizer,
    normalize_prompt,
    prompt_to_ids,
    system_memory_stats,
)
from grpo_qwen3.config import GRPOConfig, validate_config
from grpo_qwen3.optimizer import OffloadedAdamW
from grpo_qwen3.reward import extract_final_answer, reward_score
from grpo_qwen3.trainer import _score_completion, response_logps, verify_policy_master
from grpo_qwen3.objective import sequence_denominator


def observe_memory(cfg_peaks=None):
    gm = gpu_memory_stats()
    sm = system_memory_stats()
    if cfg_peaks is not None:
        cfg_peaks["peak_gpu_current_bytes"] = max(cfg_peaks["peak_gpu_current_bytes"], gm["current_bytes"])
        cfg_peaks["peak_gpu_driver_bytes"] = max(cfg_peaks["peak_gpu_driver_bytes"], gm["driver_bytes"])
        cfg_peaks["peak_ram_used_bytes"] = max(cfg_peaks["peak_ram_used_bytes"], sm["ram_used_bytes"])
        cfg_peaks["peak_process_rss_bytes"] = max(cfg_peaks["peak_process_rss_bytes"], sm["process_rss_bytes"])
    return gm, sm


def cosine_similarity(a, b):
    dot = torch.dot(a, b).item()
    na = torch.linalg.norm(a).item()
    nb = torch.linalg.norm(b).item()
    return dot / (na * nb + 1e-12)


def verification_objective(model, prompt_ids, response_ids, advantage, cfg):
    """The same fixed-completion, no-KL teaching objective as the backward pass.

    Use identical eval-mode forwards before/after to isolate the weight update
    from train/eval mode differences, and the trainer's own response scorer.
    """
    model.eval()
    with torch.no_grad():
        selected = response_logps(model, prompt_ids, response_ids, cfg,
                                  dtype_from_name(cfg.dtype))
        denominator = sequence_denominator(cfg.loss_type, len(response_ids),
                                           cfg.train_max_new_tokens)
        return float(((-advantage * selected).sum() / denominator).item())


def main():
    torch.backends.mps.matmul.allow_fp16_accumulation = False
    environment = {
        "torch_version": torch.__version__,
        "torchvision_version": __import__("torchvision").__version__,
        "transformers_version": __import__("transformers").__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_core_count": int(torch._C._mps_get_core_count()),
        "recommended_max_memory_bytes": int(torch.mps.recommended_max_memory()),
        "allow_fp16_accumulation": bool(torch.backends.mps.matmul.allow_fp16_accumulation),
    }
    print("Environment:", json.dumps(environment, indent=2))
    assert environment["mps_available"], "MPS backend is unavailable."

    results = {
        "environment": environment,
        "stages": {},
        "all_checks_passed": True,
    }
    memory_peaks = {
        "peak_gpu_current_bytes": 0,
        "peak_gpu_driver_bytes": 0,
        "peak_ram_used_bytes": 0,
        "peak_process_rss_bytes": 0,
    }

    # ------------------------------------------------------------------
    # Stage 1: synthetic inference parity CPU BF16 vs MPS BF16
    # ------------------------------------------------------------------
    torch.manual_seed(101)
    x = torch.randn(32, 1024, dtype=torch.bfloat16)
    w = torch.randn(3072, 1024, dtype=torch.bfloat16) * 0.02
    cpu_y = torch.nn.functional.linear(x, w).float()
    x_mps = x.to("mps")
    w_mps = w.to("mps")
    mps_y = torch.nn.functional.linear(x_mps, w_mps).float().cpu()
    max_abs = (cpu_y - mps_y).abs().max().item()
    mean_abs = (cpu_y - mps_y).abs().mean().item()
    cpu_top1 = cpu_y.argmax(dim=-1)
    mps_top1 = mps_y.argmax(dim=-1)
    top1_agreement = int((cpu_top1 == mps_top1).sum().item())
    # FP32 reference from the same BF16 weights/inputs, rounded to BF16.
    ref_fp32 = torch.nn.functional.linear(x.float(), w.float())
    ref_bf16 = ref_fp32.to(torch.bfloat16)
    max_abs_ref = (ref_bf16.float() - mps_y).abs().max().item()
    inference_stage = {
        "shape_input": [32, 1024],
        "shape_weight": [3072, 1024],
        "cpu_mps_max_abs_diff": max_abs,
        "cpu_mps_mean_abs_diff": mean_abs,
        "top1_agreement_rows": top1_agreement,
        "rows": 32,
        "fp32_reference_max_abs_diff_vs_bf16_rounding": max_abs_ref,
    }
    assert top1_agreement == 32, "MPS inference argmax parity failed."
    assert max_abs < 0.20, f"MPS inference parity mismatch too large: {max_abs}"
    results["stages"]["synthetic_inference"] = inference_stage
    print("Synthetic inference parity:", json.dumps(inference_stage, indent=2))

    # ------------------------------------------------------------------
    # Stage 2: synthetic backpropagation gradient parity CPU vs MPS
    # ------------------------------------------------------------------
    torch.manual_seed(102)
    x_cpu = torch.randn(16, 64, dtype=torch.bfloat16, requires_grad=True)
    w_cpu = (torch.randn(32, 64, dtype=torch.bfloat16) * 0.05).detach().requires_grad_(True)
    target_cpu = torch.randn(16, 32, dtype=torch.bfloat16)
    y_cpu = torch.nn.functional.linear(x_cpu, w_cpu)
    loss_cpu = torch.nn.functional.mse_loss(y_cpu, target_cpu)
    loss_cpu.backward()

    # Copy the exact CPU tensors to MPS so gradient parity compares the same weights/inputs.
    x_mps_g = x_cpu.detach().clone().to("mps").requires_grad_(True)
    w_mps_g = w_cpu.detach().clone().to("mps").requires_grad_(True)
    target_mps = target_cpu.to("mps")
    y_mps = torch.nn.functional.linear(x_mps_g, w_mps_g)
    loss_mps = torch.nn.functional.mse_loss(y_mps, target_mps)
    loss_mps.backward()
    torch.mps.synchronize()

    grad_w_cpu = w_cpu.grad.float().cpu()
    grad_w_mps = w_mps_g.grad.float().cpu()
    grad_x_cpu = x_cpu.grad.float().cpu()
    grad_x_mps = x_mps_g.grad.float().cpu()
    grad_w_diff_max = (grad_w_cpu - grad_w_mps).abs().max().item()
    grad_x_diff_max = (grad_x_cpu - grad_x_mps).abs().max().item()
    grad_w_rel = torch.linalg.norm(grad_w_cpu - grad_w_mps).item() / (torch.linalg.norm(grad_w_cpu).item() + 1e-12)
    grad_x_rel = torch.linalg.norm(grad_x_cpu - grad_x_mps).item() / (torch.linalg.norm(grad_x_cpu).item() + 1e-12)
    grad_w_nonzero = bool(grad_w_mps.abs().max().item() > 0.0)
    grad_x_nonzero = bool(grad_x_mps.abs().max().item() > 0.0)
    grad_finite = bool(torch.isfinite(grad_w_mps).all().item() and torch.isfinite(grad_x_mps).all().item())
    gm, sm = observe_memory(memory_peaks)
    backprop_stage = {
        "loss_cpu": loss_cpu.item(),
        "loss_mps": loss_mps.item(),
        "grad_w_max_abs_diff": grad_w_diff_max,
        "grad_x_max_abs_diff": grad_x_diff_max,
        "grad_w_relative_diff": grad_w_rel,
        "grad_x_relative_diff": grad_x_rel,
        "grad_w_nonzero": grad_w_nonzero,
        "grad_x_nonzero": grad_x_nonzero,
        "gradients_finite": grad_finite,
        "gpu_current_mb": gm["current_mb"],
        "gpu_driver_mb": gm["driver_mb"],
    }
    assert grad_finite and grad_w_nonzero and grad_x_nonzero, "MPS backward gradients invalid."
    assert grad_w_rel < 0.05 and grad_x_rel < 0.05, "MPS gradient parity mismatch."
    results["stages"]["synthetic_backprop"] = backprop_stage
    print("Synthetic backprop parity:", json.dumps(backprop_stage, indent=2))

    # ------------------------------------------------------------------
    # Stage 3: OffloadedAdamW parameter-update formula parity vs CPU AdamW
    # ------------------------------------------------------------------
    torch.manual_seed(103)
    shapes = [(64, 64), (32, 64), (32,)]
    init_cpu_fp32 = [torch.randn(*shape).float() * 0.05 for shape in shapes]
    policy_params = []
    for v in init_cpu_fp32:
        p = v.to("mps", dtype=torch.bfloat16).clone()
        p.requires_grad_(True)
        policy_params.append(p)
    manual_grads_fp32 = [torch.randn(*shape).float() * 0.01 for shape in shapes]
    manual_grads_gpu = [g.to("mps", dtype=torch.bfloat16) for g in manual_grads_fp32]
    for p, g in zip(policy_params, manual_grads_gpu):
        p.grad = g.clone()

    optimizer = OffloadedAdamW(
        policy_params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        chunk_size=1_000_000,
        param_names=["w1", "w2", "b"],
    )
    reference_params = [m.clone() for m in optimizer.master_weights]
    ref_optimizer = torch.optim.AdamW(
        reference_params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
    )
    # OffloadedAdamW reads gradients from GPU BF16 tensors and converts them to
    # CPU FP32, so the CPU reference must receive the same BF16-quantized values.
    reference_grads_fp32 = [g.detach().cpu().float() for g in manual_grads_gpu]
    for rp, g in zip(reference_params, reference_grads_fp32):
        rp.grad = g.clone()

    # Initial policy values (BF16 snapshot) and GPU gradient norm check.
    initial_policy_snapshots = [p.detach().cpu().to(torch.bfloat16) for p in policy_params]
    stats = optimizer.step(grad_clip=None)
    ref_optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.mps.synchronize()

    master_diff_max = max((optimizer.master_weights[i] - reference_params[i]).abs().max().item() for i in range(len(shapes)))
    moments_diff_max = max(
        (optimizer.exp_avg[i] - ref_optimizer.state[reference_params[i]]["exp_avg"]).abs().max().item()
        for i in range(len(shapes))
    )
    moments_sq_diff_max = max(
        (optimizer.exp_avg_sq[i] - ref_optimizer.state[reference_params[i]]["exp_avg_sq"]).abs().max().item()
        for i in range(len(shapes))
    )
    policy_matches_master = True
    changed_params = 0
    changed_elements = 0
    for i, p in enumerate(policy_params):
        quantized = optimizer.master_weights[i].to(torch.bfloat16)
        policy_cpu = p.detach().cpu().to(torch.bfloat16)
        if not torch.equal(quantized, policy_cpu):
            policy_matches_master = False
        diff = torch.ne(quantized, initial_policy_snapshots[i]).sum().item()
        changed_elements += int(diff)
        if diff > 0:
            changed_params += 1
    gm, sm = observe_memory(memory_peaks)
    optimizer_formula_stage = {
        "param_shapes": shapes,
        "grad_norm": stats["grad_norm"],
        "params_with_grad": stats["params_with_grad"],
        "master_fp32_max_diff_vs_cpu_adamw": master_diff_max,
        "exp_avg_max_diff_vs_cpu_adamw": moments_diff_max,
        "exp_avg_sq_max_diff_vs_cpu_adamw": moments_sq_diff_max,
        "policy_bf16_matches_quantized_master_all_params": policy_matches_master,
        "changed_params": changed_params,
        "changed_elements": changed_elements,
        "optimizer_step_count": optimizer.step_count,
        "gpu_current_mb": gm["current_mb"],
        "gpu_driver_mb": gm["driver_mb"],
    }
    assert stats["params_with_grad"] == len(shapes) and stats["grad_norm"] > 0.0
    assert master_diff_max < 1e-6 and moments_diff_max < 1e-6 and moments_sq_diff_max < 1e-6
    assert policy_matches_master, "GPU policy BF16 parameters do not match quantized FP32 master weights."
    assert changed_params == len(shapes) and changed_elements > 0, "Parameter update did not change all parameters."
    assert optimizer.step_count == 1
    results["stages"]["optimizer_formula_parity"] = optimizer_formula_stage
    print("OffloadedAdamW formula parity:", json.dumps(optimizer_formula_stage, indent=2))

    # ------------------------------------------------------------------
    # Stage 4: end-to-end synthetic MLP training loop (forward, backward,
    # AdamW update, loss decrease) on MPS with RAM-offloaded optimizer state.
    # ------------------------------------------------------------------
    torch.manual_seed(104)
    mlp = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 8),
    ).to("mps").to(torch.bfloat16)
    mlp_params = [p for p in mlp.parameters()]
    mlp_optimizer = OffloadedAdamW(
        mlp_params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        chunk_size=1_000_000,
        param_names=[f"mlp_param_{i}" for i in range(len(mlp_params))],
    )
    x_train = torch.randn(8, 16, dtype=torch.bfloat16, device="mps")
    target_train = torch.randn(8, 8, dtype=torch.bfloat16, device="mps")
    losses = []
    grad_norms = []
    initial_policy_snapshots = [p.detach().cpu().to(torch.bfloat16) for p in mlp_params]
    for step in range(5):
        mlp.train()
        with torch.autocast("mps", dtype=torch.bfloat16):
            out = mlp(x_train)
        loss = torch.nn.functional.mse_loss(out, target_train)
        loss.backward()
        stats = mlp_optimizer.step(grad_clip=None)
        mlp_optimizer.zero_grad(set_to_none=True)
        torch.mps.synchronize()
        losses.append(float(loss.item()))
        grad_norms.append(float(stats["grad_norm"]))
    mlp_final_consistency = verify_policy_master(mlp, mlp_optimizer, mlp_params)
    mlp_changed_params = 0
    mlp_changed_elements = 0
    for i, p in enumerate(mlp_params):
        quantized = mlp_optimizer.master_weights[i].to(torch.bfloat16)
        diff = torch.ne(quantized, initial_policy_snapshots[i]).sum().item()
        mlp_changed_elements += int(diff)
        if diff > 0:
            mlp_changed_params += 1
    gm, sm = observe_memory(memory_peaks)
    mlp_stage = {
        "losses": losses,
        "grad_norms": grad_norms,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_decrease": losses[0] - losses[-1],
        "optimizer_steps": mlp_optimizer.step_count,
        "trainable_params": len(mlp_params),
        "final_master_finite": mlp_final_consistency["master_finite"],
        "final_policy_finite": mlp_final_consistency["policy_finite"],
        "policy_bf16_matches_quantized_master_all_params": mlp_final_consistency["policy_matches_fp32_master_quantized"],
        "changed_params": mlp_changed_params,
        "changed_elements": mlp_changed_elements,
        "gpu_current_mb": gm["current_mb"],
        "gpu_driver_mb": gm["driver_mb"],
    }
    assert all(torch.isfinite(torch.tensor(losses))) and losses[-1] < losses[0], "MLP loss did not decrease."
    assert mlp_changed_params == len(mlp_params) and mlp_changed_elements > 0, "MLP parameters were not updated."
    assert mlp_final_consistency["master_finite"] and mlp_final_consistency["policy_finite"]
    assert mlp_final_consistency["policy_matches_fp32_master_quantized"]
    results["stages"]["synthetic_mlp_training"] = mlp_stage
    print("Synthetic MLP training:", json.dumps(mlp_stage, indent=2))

    # ------------------------------------------------------------------
    # Stage 5: Qwen3 inference parity CPU vs AMD/MPS using cached official
    # Qwen/Qwen3-0.6B BF16 weights, then MPS generation.
    # ------------------------------------------------------------------
    cfg = GRPOConfig()
    cfg.model_name = "Qwen/Qwen3-0.6B"
    cfg.dtype = "bfloat16"
    cfg.train_enable_thinking = False
    cfg.train_max_new_tokens = 512
    # Preserve the historical truncated sampler for this hardware-only
    # teaching test. It is not an on-policy GRPO rollout experiment.
    cfg.train_sampling_policy = "legacy"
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
    validate_config(cfg)

    tokenizer = load_tokenizer(cfg.model_name)
    messages = [
        {"role": "user", "content": 'What is 2 + 2? Let\'s think step by step and output the final answer after "####".'}
    ]
    prompt_ids = prompt_to_ids(tokenizer, messages, enable_thinking=False)

    CPU_model_start = time.perf_counter()
    cpu_model = load_model(cfg.model_name, cfg.dtype, copy_to_mps=False)
    cpu_model.eval()
    cpu_model.config.use_cache = True
    ids_cpu = torch.tensor([prompt_ids], dtype=torch.long)
    att_cpu = torch.ones_like(ids_cpu)
    with torch.no_grad():
        cpu_out = cpu_model(input_ids=ids_cpu, attention_mask=att_cpu, use_cache=False)
    cpu_logits = cpu_out.logits[0, -1, :].detach().float().cpu()
    cpu_top5 = cpu_logits.topk(5).indices.tolist()
    cpu_forward_time = time.perf_counter() - CPU_model_start

    # Move the same model object to AMD/MPS; CPU BF16 weights become GPU BF16 weights.
    move_start = time.perf_counter()
    cpu_model.to("mps")
    move_time = time.perf_counter() - move_start
    model = cpu_model
    ids_mps = ids_cpu.to("mps")
    att_mps = att_cpu.to("mps")
    torch.mps.synchronize()
    mps_start = time.perf_counter()
    with torch.no_grad():
        mps_out = model(input_ids=ids_mps, attention_mask=att_mps, use_cache=False)
    torch.mps.synchronize()
    mps_forward_time = time.perf_counter() - mps_start
    mps_logits = mps_out.logits[0, -1, :].detach().float().cpu()
    mps_top5 = mps_logits.topk(5).indices.tolist()
    logits_max_abs_diff = (cpu_logits - mps_logits).abs().max().item()
    logits_mean_abs_diff = (cpu_logits - mps_logits).abs().mean().item()
    logits_cosine = cosine_similarity(cpu_logits, mps_logits)
    top1_same = cpu_top5[0] == mps_top5[0]
    top5_overlap = len(set(cpu_top5) & set(mps_top5))
    gm, sm = observe_memory(memory_peaks)
    qwen_inference_stage = {
        "prompt_tokens": len(prompt_ids),
        "cpu_bf16_forward_time_s": cpu_forward_time,
        "move_to_mps_time_s": move_time,
        "mps_bf16_forward_time_s": mps_forward_time,
        "cpu_logits_max_abs": cpu_logits.abs().max().item(),
        "logits_max_abs_diff": logits_max_abs_diff,
        "logits_mean_abs_diff": logits_mean_abs_diff,
        "logits_cosine_similarity": logits_cosine,
        "cpu_top1_token_id": cpu_top5[0],
        "mps_top1_token_id": mps_top5[0],
        "top1_same": top1_same,
        "cpu_top5_token_ids": cpu_top5,
        "mps_top5_token_ids": mps_top5,
        "top5_overlap": top5_overlap,
        "gpu_current_mb": gm["current_mb"],
        "gpu_driver_mb": gm["driver_mb"],
    }
    assert torch.isfinite(mps_logits).all().item()
    assert top1_same, f"Qwen3 CPU/MPS top-1 token mismatch: CPU={cpu_top5[0]}, MPS={mps_top5[0]}"
    assert logits_cosine > 0.999, f"Qwen3 CPU/MPS logits cosine similarity too low: {logits_cosine}"
    assert top5_overlap >= 4, f"Qwen3 CPU/MPS top-5 overlap too low: {top5_overlap}/5"
    results["stages"]["qwen3_inference_parity"] = qwen_inference_stage
    print("Qwen3 inference parity:", json.dumps(qwen_inference_stage, indent=2))

    # Qwen3 MPS generation (batch size 1, sequential decode).
    model.eval()
    torch.manual_seed(12345)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device="mps")
    att = torch.ones_like(inp)
    torch.mps.synchronize()
    gen_start = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            input_ids=inp,
            attention_mask=att,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    torch.mps.synchronize()
    gen_time = time.perf_counter() - gen_start
    response_ids = out[0, len(prompt_ids):].cpu().tolist()
    response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
    gm, sm = observe_memory(memory_peaks)
    qwen_generation_stage = {
        "max_new_tokens": 64,
        "generated_tokens": len(response_ids),
        "generation_time_s": gen_time,
        "tokens_per_s": len(response_ids) / max(gen_time, 1e-9),
        "response_text": response_text,
        "response_nonempty": bool(response_text.strip()),
        "gpu_current_mb": gm["current_mb"],
        "gpu_driver_mb": gm["driver_mb"],
    }
    assert len(response_ids) > 0 and response_text.strip(), "Qwen3 MPS generation produced empty response."
    results["stages"]["qwen3_mps_generation"] = qwen_generation_stage
    print("Qwen3 MPS generation:", json.dumps(qwen_generation_stage, indent=2))

    # Rule-based reward parser verification cases.
    reward_unit_cases = [
        ("#### 18", "18", True),
        ("#### $70,000", "70000", True),
        ("3####", "3", True),
        ("### Final Answer:\n$$\n\\boxed{18}\n$$", "18", True),
        ("#### Final Answer: 180 meters", "180", True),
        ("#### 7", "9", False),
        ("no final numerical answer", "18", False),
    ]
    reward_unit_results = []
    reward_unit_pass = True
    for text, gt, expected in reward_unit_cases:
        got = reward_score(text, gt, mode="final_numeric")
        expected_score = 1.0 if expected else 0.0
        reward_unit_results.append({
            "text": text,
            "ground_truth": gt,
            "expected": expected_score,
            "got": got,
            "extracted": str(extract_final_answer(text, mode="final_numeric")) if extract_final_answer(text, mode="final_numeric") is not None else None,
        })
        if got != expected_score:
            reward_unit_pass = False
    assert reward_unit_pass, "Rule-based GSM8K reward parser failed unit cases."
    results["stages"]["reward_rule_unit_tests"] = {
        "all_passed": reward_unit_pass,
        "cases": reward_unit_results,
    }
    print("Reward rule unit tests passed:", reward_unit_pass)

    # ------------------------------------------------------------------
    # Stage 6: real Qwen3 gradient-checkpointing backward + OffloadedAdamW
    # parameter update on an actual GSM8K-style completion.
    # ------------------------------------------------------------------
    train_df = pd.read_parquet("data/gsm8k/train.parquet")
    train_row = train_df.iloc[0]
    gt = train_row["reward_model"]["ground_truth"]
    messages = normalize_prompt(train_row["prompt"])
    train_prompt_ids = prompt_to_ids(tokenizer, messages, enable_thinking=False)

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.config.use_cache = True
    assert model.is_gradient_checkpointing

    # Generate one real completion sequentially (microbatch 1) with training sampling settings.
    model.eval()
    inp = torch.tensor([train_prompt_ids], dtype=torch.long, device="mps")
    att = torch.ones_like(inp)
    torch.manual_seed(cfg.seed + 0 * 100003 + 0 * 1009 + 0)
    torch.mps.synchronize()
    gen_start = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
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
    gen_time = time.perf_counter() - gen_start

    stop_ids = {int(tokenizer.eos_token_id)}
    eos_cfg = getattr(model.generation_config, "eos_token_id", tokenizer.eos_token_id)
    if isinstance(eos_cfg, list):
        stop_ids.update(int(x) for x in eos_cfg)
    elif eos_cfg is not None:
        stop_ids.add(int(eos_cfg))
    response_raw = out[0, len(train_prompt_ids):].cpu().tolist()
    trunc_idx = len(response_raw)
    found_eos = False
    for j, token_id in enumerate(response_raw):
        if token_id in stop_ids:
            trunc_idx = j + 1
            found_eos = True
            break
    response_ids = response_raw[:trunc_idx]
    completion = tokenizer.decode(response_ids, skip_special_tokens=True)
    reward = reward_score(completion, gt, mode=cfg.reward_mode)
    extracted = extract_final_answer(completion, mode=cfg.reward_mode)
    # Use the rule reward's sign as a nonzero teaching advantage for verification.
    advantage = float(reward) if reward == 1.0 else -1.0
    gm, sm = observe_memory(memory_peaks)

    # Measure before and after using the exact same scoring function/mode.
    # Keep the actual training-mode backward loss separately for diagnostics.
    loss_before_unscaled = verification_objective(
        model, train_prompt_ids, response_ids, advantage, cfg)
    gm, sm = observe_memory(memory_peaks)

    # Full-parameter gradient checkpointing backward.
    score_result = _score_completion(
        model, None, train_prompt_ids, response_ids, advantage, cfg, dtype_from_name(cfg.dtype)
    )
    gm, sm = observe_memory(memory_peaks)

    named_params = list(model.named_parameters())
    params = [p for _, p in named_params]
    param_names = [n for n, _ in named_params]
    numel_total = sum(p.numel() for p in params)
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
    gm, sm = observe_memory(memory_peaks)
    # Initial quantized master snapshots (BF16 CPU) before the AdamW update.
    initial_master_bf16 = [m.to(torch.bfloat16) for m in optimizer.master_weights]

    opt_start = time.perf_counter()
    optimizer_stats = optimizer.step(grad_clip=cfg.grad_clip)
    optimizer.zero_grad(set_to_none=True)
    torch.mps.synchronize()
    optimizer_time = time.perf_counter() - opt_start
    gm, sm = observe_memory(memory_peaks)

    final_consistency = verify_policy_master(model, optimizer, params)
    gm, sm = observe_memory(memory_peaks)
    changed_params = 0
    changed_elements = 0
    for i in range(len(params)):
        quantized = optimizer.master_weights[i].to(torch.bfloat16)
        diff = torch.ne(quantized, initial_master_bf16[i]).sum().item()
        changed_elements += int(diff)
        if diff > 0:
            changed_params += 1

    # Recompute the same teacher-forced objective after the optimizer update.
    torch.mps.synchronize()
    post_start = time.perf_counter()
    loss_after_unscaled = verification_objective(
        model, train_prompt_ids, response_ids, advantage, cfg)
    torch.mps.synchronize()
    post_time = time.perf_counter() - post_start
    gm, sm = observe_memory(memory_peaks)

    loss_decrease_unscaled = loss_before_unscaled - loss_after_unscaled
    raw_grad_norm = float(optimizer_stats["grad_norm"])
    clip_coef = float(optimizer_stats["clip_coef"])
    clipped_grad_norm = raw_grad_norm * clip_coef if clip_coef < 1.0 else raw_grad_norm

    qwen_backward_update_stage = {
        "train_row_index": 0,
        "ground_truth": gt,
        "sampling_settings": {
            "policy": cfg.train_sampling_policy,
            "enable_thinking": cfg.train_enable_thinking,
            "temperature": cfg.train_temperature,
            "top_p": cfg.train_top_p,
            "top_k": cfg.train_top_k,
            "max_new_tokens": cfg.train_max_new_tokens,
        },
        "response_tokens": len(response_ids),
        "found_eos": found_eos,
        "truncated": bool((not found_eos) and len(response_raw) >= cfg.train_max_new_tokens),
        "generation_time_s": gen_time,
        "completion_chars": len(completion),
        "extracted_answer": str(extracted) if extracted is not None else None,
        "rule_reward": float(reward),
        "advantage_sign_used": advantage,
        "gradient_checkpointing_enabled": bool(model.is_gradient_checkpointing),
        "gradient_checkpointing_use_reentrant": False,
        "params_with_grad": optimizer_stats["params_with_grad"],
        "grad_norm_raw": raw_grad_norm,
        "clip_coef": clip_coef,
        "grad_norm_clipped": clipped_grad_norm,
        "gradient_finite": bool(torch.isfinite(torch.tensor(raw_grad_norm)).item()),
        "gradient_nonzero": raw_grad_norm > 0.0,
        "loss_measurement_mode": "eval_before_and_after",
        "loss_unscaled_training_backward": score_result["loss_unscaled"],
        "loss_unscaled_before_update": loss_before_unscaled,
        "loss_unscaled_after_update": loss_after_unscaled,
        "loss_decrease_after_update": loss_decrease_unscaled,
        "optimizer_step_count": optimizer.step_count,
        "optimizer_init_time_s": None,
        "optimizer_update_time_s": optimizer_time,
        "optimizer_state_ram_bytes": 3 * numel_total * 4,
        "trainable_params": len(params),
        "trainable_numel": numel_total,
        "initial_master_finite": init_consistency["master_finite"],
        "initial_policy_finite": init_consistency["policy_finite"],
        "initial_policy_matches_quantized_master": init_consistency["policy_matches_fp32_master_quantized"],
        "final_master_finite": final_consistency["master_finite"],
        "final_policy_finite": final_consistency["policy_finite"],
        "final_policy_matches_quantized_master_all_params": final_consistency["policy_matches_fp32_master_quantized"],
        "changed_params": changed_params,
        "changed_quantized_elements": changed_elements,
        "post_update_forward_time_s": post_time,
        "gpu_current_mb": gm["current_mb"],
        "gpu_driver_mb": gm["driver_mb"],
        "gpu_recommended_max_mb": gm["recommended_max_mb"],
        "ram_percent": sm["ram_percent"],
    }
    # Print the measurements even when a verification assertion fails.
    print("Qwen3 gradient checkpointing backward + parameter update:", json.dumps(qwen_backward_update_stage, indent=2))
    assert optimizer_stats["params_with_grad"] == len(params), "Not all Qwen3 parameters received gradients."
    assert qwen_backward_update_stage["gradient_finite"] and qwen_backward_update_stage["gradient_nonzero"], "Qwen3 gradient invalid."
    assert init_consistency["master_finite"] and init_consistency["policy_finite"]
    assert init_consistency["policy_matches_fp32_master_quantized"]
    assert final_consistency["master_finite"] and final_consistency["policy_finite"]
    assert final_consistency["policy_matches_fp32_master_quantized"], "Qwen3 GPU policy does not match quantized FP32 master after update."
    assert changed_params > 0 and changed_elements > 0, "Qwen3 parameters did not change after optimizer update."
    assert torch.isfinite(torch.tensor([loss_before_unscaled, loss_after_unscaled])).all(), "Qwen3 objective nonfinite."
    assert loss_decrease_unscaled > 0.0, f"Qwen3 objective did not decrease after optimizer update: {loss_decrease_unscaled}"
    assert gm["driver_bytes"] <= gm["recommended_max_bytes"], "GPU driver peak exceeds recommended VRAM limit."
    results["stages"]["qwen3_gradient_checkpointing_backward_and_update"] = qwen_backward_update_stage

    results["memory_peaks"] = memory_peaks
    results["all_checks_passed"] = True
    results["check_summary"] = {
        "inference": True,
        "backpropagation": True,
        "parameter_updates": True,
        "qwen3_inference_parity": True,
        "qwen3_mps_generation": True,
        "qwen3_gradient_checkpointing_backward": True,
        "qwen3_offloaded_adamw_update": True,
    }

    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_mps_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Verification results saved to {output_path}")
    print("ALL MPS VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
