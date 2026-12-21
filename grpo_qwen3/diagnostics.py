"""Fixed-completion numerical diagnostic (NOT an RL benchmark).

Run CPU FP32 first, then each MPS precision with --reference-dir pointing at
that run. The reference stores first-step per-parameter gradients and updates
on disk; subsequent steps monitor policy drift and EOS, not exact parity.
"""
import json
import math
from pathlib import Path


def diagnose(args):
    import torch
    import pandas as pd
    from .common import load_model, load_tokenizer, prompt_to_ids, dtype_from_name
    from .config import GRPOConfig
    from .optimizer import OffloadedAdamW
    from .trainer import response_logps, verify_policy_master

    if args.steps < 1 or args.max_response_tokens < 2 or args.loss_scale < 1 or args.lr <= 0:
        raise ValueError("Positive steps/lr, loss_scale >=1 and >=2 response tokens required")
    if args.device == "cpu" and args.dtype != "float32":
        raise ValueError("Use FP32 for the CPU reference.")
    if args.device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        torch.backends.mps.matmul.allow_fp16_accumulation = False
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    reference = Path(args.reference_dir) if args.reference_dir else None
    if reference and reference.resolve() == output.resolve():
        raise ValueError("Reference and output directories must differ.")
    cfg = GRPOConfig(dtype=args.dtype, autocast=False, optimizer_lr=args.lr,
                     gradient_accumulation_steps=1, loss_scale=args.loss_scale)
    torch.manual_seed(cfg.seed)
    tokenizer = load_tokenizer(cfg.model_name)
    model = load_model(cfg.model_name, cfg.dtype, copy_to_mps=args.device == "mps")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    row = pd.read_parquet(cfg.train_parquet).iloc[0]
    prompt = prompt_to_ids(tokenizer, row["prompt"], False)
    # Fixed short, known answer, with EOS. This deliberately isolates the
    # teacher-forced gradient/update path rather than stochastic sampling.
    response = tokenizer("#### " + str(row["reward_model"]["ground_truth"]),
                         add_special_tokens=False).input_ids[:args.max_response_tokens - 1]
    response += [tokenizer.eos_token_id]
    metadata = {"prompt_ids": prompt, "response_ids": response, "lr": args.lr,
                "model": cfg.model_name, "device": args.device, "dtype": args.dtype}
    if reference:
        ref_meta = json.loads((reference / "metadata.json").read_text())
        for key in ("prompt_ids", "response_ids", "lr", "model"):
            if ref_meta[key] != metadata[key]:
                raise ValueError(f"Reference mismatch: {key}")
        if ref_meta["device"] != "cpu" or ref_meta["dtype"] != "float32":
            raise ValueError("Reference must be a CPU FP32 run.")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    names, params = zip(*model.named_parameters())
    optimizer = OffloadedAdamW(params, lr=args.lr, param_names=list(names),
                              update_diagnostics=True)
    # Disk use: ~4.8 GB for first-step CPU gradients and updates, plus metadata.
    tensors_dir = output / "first_step"
    if not reference:
        tensors_dir.mkdir(exist_ok=True)
    dtype = dtype_from_name(cfg.dtype)

    def probe():
        model.eval()
        ids = torch.tensor([prompt + response[:-1]], device=args.device)
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            logp = logits.log_softmax(-1).cpu()
        return logp

    def parity(actual, expected):
        x, y = actual.flatten().float(), expected.flatten().float()
        nx, ny = x.norm().item(), y.norm().item()
        return {"cosine": float(torch.dot(x, y).item() / (nx * ny)) if nx and ny else None,
                "relative_l2_error": float((x-y).norm().item() / ny) if ny else None,
                "actual_l2": nx, "reference_l2": ny}

    initial = probe()
    steps = []
    layer_metrics = []
    for step in range(args.steps):
        model.train()
        loss = -response_logps(model, prompt, response, cfg, dtype).mean()
        (loss * args.loss_scale).backward()
        if args.device == "mps":
            torch.mps.synchronize()
        before = None
        if step == 0:
            before = [p.detach().float().cpu().clone() for p in params]
            for i, (name, param) in enumerate(zip(names, params)):
                g = param.grad.detach().float().cpu() / args.loss_scale
                if reference:
                    expected = torch.load(reference / "first_step" / f"grad_{i}.pt",
                                          map_location="cpu", weights_only=True)
                    layer_metrics.append({"parameter": name, "gradient": parity(g, expected)})
                else:
                    torch.save(g, tensors_dir / f"grad_{i}.pt")
        stats = optimizer.step(grad_clip=1.0, grad_multiplier=1.0 / args.loss_scale)
        optimizer.zero_grad()
        if step == 0:
            for i, (name, param) in enumerate(zip(names, params)):
                delta = param.detach().float().cpu() - before[i]
                if reference:
                    expected = torch.load(reference / "first_step" / f"update_{i}.pt",
                                          map_location="cpu", weights_only=True)
                    layer_metrics[i]["effective_policy_update"] = parity(delta, expected)
                else:
                    torch.save(delta, tensors_dir / f"update_{i}.pt")
            del before
        current = probe()
        kl = (initial.exp() * (initial - current)).sum().item()
        report = {"step": step+1, "loss_before": float(loss.item()), **stats,
                  "fixed_prefix_kl_initial_to_current": kl,
                  "eos_probability": float(current[tokenizer.eos_token_id].exp().item()),
                  "eos_rank": int((current > current[tokenizer.eos_token_id]).sum().item()) + 1}
        if args.device == "mps":
            report["sampled_mps_driver_bytes"] = torch.mps.driver_allocated_memory()
        steps.append(report)
        print(json.dumps(report), flush=True)
        (output / "results.json").write_text(json.dumps({
            "initial_eos_probability": float(initial[tokenizer.eos_token_id].exp().item()),
            "steps": steps, "first_step_per_parameter_parity": layer_metrics}, indent=2))
    result = json.loads((output / "results.json").read_text())
    result["policy_master_consistency"] = verify_policy_master(model, optimizer, params)
    (output / "results.json").write_text(json.dumps(result, indent=2))
