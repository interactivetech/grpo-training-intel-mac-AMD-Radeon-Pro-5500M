"""Shared utilities for Qwen3 model/tokenizer loading, prompt formatting, and resource metrics."""

import os
import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def dtype_from_name(name):
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def load_tokenizer(model_path):
    """Load tokenizer from a checkpoint directory or base model cache."""
    try:
        return AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)


def load_model(model_path, dtype_name, copy_to_mps=True):
    """Load a HuggingFace Qwen3 checkpoint. CPU load is temporary; policy lives on MPS."""
    dtype = dtype_from_name(dtype_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        local_files_only=True,
        low_cpu_mem_usage=False,
    )
    if copy_to_mps:
        model.to("mps")
    return model


def normalize_prompt(prompt):
    """Convert pandas/Arrow prompt representations to the chat-template message list."""
    if isinstance(prompt, dict):
        return [prompt]
    if isinstance(prompt, list):
        return prompt
    if hasattr(prompt, "tolist"):
        return prompt.tolist()
    if isinstance(prompt, tuple):
        return list(prompt)
    raise TypeError(f"Unsupported prompt type: {type(prompt)}")


def prompt_to_ids(tokenizer, prompt, enable_thinking=False):
    messages = normalize_prompt(prompt)
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tokenizer(text, add_special_tokens=False).input_ids


def gpu_memory_stats():
    current = torch.mps.current_allocated_memory() if torch.mps.is_available() else 0
    driver = torch.mps.driver_allocated_memory() if torch.mps.is_available() else 0
    recommended = torch.mps.recommended_max_memory() if torch.mps.is_available() else 0
    return {
        "current_bytes": int(current),
        "driver_bytes": int(driver),
        "recommended_max_bytes": int(recommended),
        "recommended_max_mb": recommended / 1e6,
        "current_mb": current / 1e6,
        "driver_mb": driver / 1e6,
    }


def system_memory_stats():
    vm = psutil.virtual_memory()
    proc = psutil.Process()
    rss = proc.memory_info().rss
    return {
        "ram_total_bytes": int(vm.total),
        "ram_available_bytes": int(vm.available),
        "ram_used_bytes": int(vm.used),
        "ram_percent": float(vm.percent),
        "process_rss_bytes": int(rss),
    }


def torch_dtype_name(dtype):
    return str(dtype).replace("torch.", "")


def ensure_workspace_path(path, base_dir):
    """Resolve config paths relative to base_dir and create parent dirs."""
    resolved = os.path.abspath(path)
    os.makedirs(resolved, exist_ok=True)
    return resolved
