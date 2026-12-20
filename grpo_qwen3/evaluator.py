"""GSM8K pass@1 evaluation on the official 1,319-question test split."""

import json
import math
import os
import time
import torch
import pandas as pd
import psutil

from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import (
    dtype_from_name,
    gpu_memory_stats,
    load_model,
    load_tokenizer,
    normalize_prompt,
    prompt_to_ids,
    system_memory_stats,
)
from .reward import extract_final_answer, reward_score


def _eval_settings_dict(cfg):
    return {
        "enable_thinking": bool(cfg.eval_enable_thinking),
        "do_sample": bool(cfg.eval_do_sample),
        "temperature": cfg.eval_temperature if cfg.eval_do_sample else None,
        "top_p": cfg.eval_top_p if cfg.eval_do_sample else None,
        "top_k": cfg.eval_top_k if cfg.eval_do_sample else None,
        "min_p": cfg.eval_min_p if cfg.eval_do_sample else None,
        "repetition_penalty": cfg.eval_repetition_penalty,
        "max_new_tokens": cfg.eval_max_new_tokens,
        "batch_size": cfg.eval_batch_size,
        "seed": cfg.eval_seed,
        "reward_mode": cfg.reward_mode,
    }


def evaluate(cfg, model_path=None, output_dir=None, verbose=True):
    """Evaluate model on all 1,319 GSM8K test examples with fixed settings."""
    model_path = model_path or cfg.model_path
    output_dir = output_dir or cfg.output_dir
    os.makedirs(output_dir, exist_ok=True)

    torch.backends.mps.matmul.allow_fp16_accumulation = False
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS backend is not available.")

    test_df = pd.read_parquet(cfg.test_parquet)
    if len(test_df) != 1319:
        raise RuntimeError(f"Expected 1319 GSM8K test questions, got {len(test_df)}.")
    # Hard guard: every evaluation example must be from the test split.
    for _, row in test_df.iterrows():
        extra = row["extra_info"]
        split = extra.get("split") if isinstance(extra, dict) else extra["split"]
        if split != "test":
            raise RuntimeError(f"Evaluation row is not from the test split: split={split}")
    train_df = pd.read_parquet(cfg.train_parquet)
    # GSM8K train and test each number their rows from 0 independently, so
    # numeric extra_info indices overlap across splits by coincidence. Check
    # separation by raw question text instead.
    train_questions = set()
    for _, row in train_df.iterrows():
        extra = row["extra_info"]
        train_questions.add(str(extra["question"]))
    test_ids = []
    for _, row in test_df.iterrows():
        extra = row["extra_info"]
        idx = int(extra["index"])
        if str(extra["question"]) in train_questions:
            raise RuntimeError(
                f"Test question index {idx} text overlaps with the training split."
            )
        test_ids.append(idx)

    tokenizer = load_tokenizer(model_path)
    model = load_model(model_path, cfg.dtype)
    model.eval()
    model.config.use_cache = True

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    eos_cfg = getattr(model.generation_config, "eos_token_id", tokenizer.eos_token_id)
    if isinstance(eos_cfg, list):
        stop_ids = set(int(x) for x in eos_cfg)
    else:
        stop_ids = {int(eos_cfg)}
    if tokenizer.eos_token_id is not None:
        stop_ids.add(int(tokenizer.eos_token_id))

    batch_size = cfg.eval_batch_size
    n = len(test_df)
    predictions_path = os.path.join(output_dir, "predictions.jsonl")
    batch_log_path = os.path.join(output_dir, "eval_log.jsonl")
    predictions = []
    batch_logs = []
    correct = 0
    strict_correct = 0
    total_response_tokens = 0
    truncated_count = 0
    no_answer_count = 0
    peak_driver_bytes = 0
    peak_current_bytes = 0
    peak_ram_used_bytes = 0
    total_gen_s = 0.0
    total_eval_s = 0.0
    eval_start = time.time()

    for batch_idx, start in enumerate(range(0, n, batch_size)):
        end = min(start + batch_size, n)
        rows = test_df.iloc[start:end]
        prompt_ids_list = []
        ground_truths = []
        questions_raw = []
        prompt_contents = []
        for _, row in rows.iterrows():
            prompt_ids = prompt_to_ids(tokenizer, row["prompt"], cfg.eval_enable_thinking)
            prompt_ids_list.append(prompt_ids)
            rm = row["reward_model"]
            ground_truths.append(rm["ground_truth"])
            extra = row["extra_info"]
            questions_raw.append(extra["question"])
            prompt_contents.append(normalize_prompt(row["prompt"])[0]["content"])

        bs = len(prompt_ids_list)
        lengths = [len(ids) for ids in prompt_ids_list]
        maxlen = max(lengths)

        # Left-pad prompts so a batch can be generated with one prompt tensor.
        inp_cpu = torch.full((bs, maxlen), pad_id, dtype=torch.long)
        att_cpu = torch.zeros((bs, maxlen), dtype=torch.long)
        for i, ids in enumerate(prompt_ids_list):
            inp_cpu[i, maxlen - len(ids):] = torch.tensor(ids, dtype=torch.long)
            att_cpu[i, maxlen - len(ids):] = 1
        inp = inp_cpu.to("mps")
        att = att_cpu.to("mps")

        # Identical seeding before each batch; batch index is identical before/after.
        torch.manual_seed(cfg.eval_seed + batch_idx)
        torch.mps.synchronize()
        t0 = time.time()
        gen_kwargs = {
            "max_new_tokens": cfg.eval_max_new_tokens,
            "pad_token_id": pad_id,
            "attention_mask": att,
            "input_ids": inp,
        }
        if cfg.eval_do_sample:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = cfg.eval_temperature
            gen_kwargs["top_p"] = cfg.eval_top_p
            gen_kwargs["top_k"] = cfg.eval_top_k
            if cfg.eval_min_p > 0.0:
                gen_kwargs["min_p"] = cfg.eval_min_p
            if cfg.eval_repetition_penalty is not None:
                gen_kwargs["repetition_penalty"] = cfg.eval_repetition_penalty
        else:
            gen_kwargs["do_sample"] = False
            if cfg.eval_repetition_penalty is not None:
                gen_kwargs["repetition_penalty"] = cfg.eval_repetition_penalty

        with torch.no_grad():
            out = model.generate(**gen_kwargs)
        torch.mps.synchronize()
        gen_time = time.time() - t0
        total_gen_s += gen_time

        mem_after = gpu_memory_stats()
        peak_driver_bytes = max(peak_driver_bytes, mem_after["driver_bytes"])
        peak_current_bytes = max(peak_current_bytes, mem_after["current_bytes"])
        if mem_after["driver_bytes"] > mem_after["recommended_max_bytes"]:
            raise RuntimeError(
                f"Evaluation batch exceeded VRAM limit: driver memory "
                f"{mem_after['driver_bytes']} bytes vs recommended "
                f"{mem_after['recommended_max_bytes']} bytes "
                f"(batch_size={batch_size}, max_new_tokens={cfg.eval_max_new_tokens}). "
                "Reduce eval_batch_size."
            )
        ram = system_memory_stats()
        peak_ram_used_bytes = max(peak_ram_used_bytes, ram["ram_used_bytes"])

        batch_correct = 0
        batch_strict = 0
        batch_tokens = 0
        batch_truncated = 0
        batch_no_answer = 0
        for i in range(bs):
            resp = out[i, maxlen:].cpu().tolist()
            trunc_idx = len(resp)
            found_eos = False
            for j, x in enumerate(resp):
                if x in stop_ids:
                    trunc_idx = j + 1
                    found_eos = True
                    break
            response_ids = resp[:trunc_idx]
            completion = tokenizer.decode(response_ids, skip_special_tokens=True)
            gt = ground_truths[i]
            pred = extract_final_answer(completion, mode=cfg.reward_mode)
            reward = reward_score(completion, gt, mode=cfg.reward_mode)
            strict_reward = reward_score(completion, gt, mode="strict_after_hash")
            batch_correct += int(reward)
            batch_strict += int(strict_reward)
            batch_tokens += len(response_ids)
            is_truncated = (not found_eos) and len(resp) >= cfg.eval_max_new_tokens
            if is_truncated:
                batch_truncated += 1
            if pred is None:
                batch_no_answer += 1
            predictions.append(
                {
                    "batch_index": batch_idx,
                    "position_in_batch": i,
                    "test_index": test_ids[start + i],
                    "split": "test",
                    "ground_truth": gt,
                    "prompt": prompt_contents[i],
                    "completion": completion,
                    "response_tokens": len(response_ids),
                    "found_eos": found_eos,
                    "truncated": is_truncated,
                    "extracted_answer": str(pred) if pred is not None else None,
                    "reward": float(reward),
                    "strict_format_reward": float(strict_reward),
                }
            )

        correct += batch_correct
        strict_correct += batch_strict
        total_response_tokens += batch_tokens
        truncated_count += batch_truncated
        no_answer_count += batch_no_answer

        batch_log = {
            "batch_index": batch_idx,
            "batch_start": start,
            "batch_size": bs,
            "generation_time_s": gen_time,
            "response_tokens": batch_tokens,
            "throughput_tokens_per_s": batch_tokens / max(gen_time, 1e-9),
            "batch_correct": batch_correct,
            "batch_strict_correct": batch_strict,
            "gpu_current_bytes": mem_after["current_bytes"],
            "gpu_driver_bytes": mem_after["driver_bytes"],
            "gpu_recommended_max_bytes": mem_after["recommended_max_bytes"],
            "ram_used_bytes": ram["ram_used_bytes"],
            "ram_percent": ram["ram_percent"],
            "process_rss_bytes": ram["process_rss_bytes"],
        }
        batch_logs.append(batch_log)
        if verbose:
            print(
                f"[eval batch {batch_idx}] range={start}-{end-1} "
                f"correct={batch_correct}/{bs} tokens={batch_tokens} "
                f"time={gen_time:.2f}s GPU(driver)={mem_after['driver_mb']:.1f}MB "
                f"RAM={ram['ram_percent']:.1f}%",
                flush=True,
            )

        del out, inp, att
        torch.mps.empty_cache()

    total_eval_s = time.time() - eval_start
    pass_at_1 = correct / n
    strict_pass_at_1 = strict_correct / n
    results = {
        "model_path": model_path,
        "test_size": n,
        "test_split": "test",
        "pass_at_1": pass_at_1,
        "pass_at_1_percent": pass_at_1 * 100.0,
        "correct": correct,
        "strict_format_pass_at_1": strict_pass_at_1,
        "strict_format_pass_at_1_percent": strict_pass_at_1 * 100.0,
        "strict_format_correct": strict_correct,
        "reward_mode": cfg.reward_mode,
        "eval_settings": _eval_settings_dict(cfg),
        "total_response_tokens": total_response_tokens,
        "avg_response_tokens": total_response_tokens / n,
        "truncated_count": truncated_count,
        "no_answer_count": no_answer_count,
        "total_generation_time_s": total_gen_s,
        "total_eval_time_s": total_eval_s,
        "avg_throughput_tokens_per_s": total_response_tokens / max(total_gen_s, 1e-9),
        "peak_gpu_current_bytes": peak_current_bytes,
        "peak_gpu_driver_bytes": peak_driver_bytes,
        "peak_gpu_driver_mb": peak_driver_bytes / 1e6,
        "gpu_recommended_max_bytes": torch.mps.recommended_max_memory(),
        "within_vram_limit": bool(peak_driver_bytes <= torch.mps.recommended_max_memory()),
        "peak_ram_used_bytes": peak_ram_used_bytes,
        "peak_ram_used_percent": peak_ram_used_bytes / psutil.virtual_memory().total * 100.0,
    }

    with open(predictions_path, "w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(batch_log_path, "w", encoding="utf-8") as f:
        for row in batch_logs:
            f.write(json.dumps(row) + "\n")
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    if verbose:
        print(
            f"GSM8K test pass@1 (final-answer numeric rule): "
            f"{correct}/{n} = {pass_at_1:.4f} ({pass_at_1 * 100:.2f}%)"
        )
        print(
            f"GSM8K strict-format pass@1 (diagnostic): "
            f"{strict_correct}/{n} = {strict_pass_at_1:.4f} ({strict_pass_at_1 * 100:.2f}%)"
        )
        print(
            f"Peak GPU driver memory observed: {peak_driver_bytes/1e6:.1f} MB; "
            f"avg response tokens: {total_response_tokens/n:.1f}; "
            f"eval wall time: {total_eval_s:.1f}s"
        )
    return results


if __name__ == "__main__":
    import argparse
    from .config import load_config

    parser = argparse.ArgumentParser(description="Evaluate Qwen3 on GSM8K test pass@1")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    evaluate(cfg, model_path=args.model_path, output_dir=args.output_dir)
