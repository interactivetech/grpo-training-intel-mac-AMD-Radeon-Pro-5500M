#!/usr/bin/env python3
"""
GSM8K preprocessing adapted from verl's official script at commit
f46cf8c2efbc6109a33facfcd563931bbd0764c8:
https://github.com/verl-project/verl/blob/f46cf8c2efbc6109a33facfcd563931bbd0764c8/examples/data_preprocess/gsm8k.py

macOS-specific adaptations:
- Removes verl.utils.misc.hdfs_io (verl is CUDA/Linux-oriented and not needed).
- Keeps the official prompt instruction, ground-truth extraction, and split
  names, but writes the parquet files to a local directory instead of HDFS.
- Uses datasets + pyarrow directly, which work on macOS.
"""

import argparse
import glob
import os
import re
import shutil

import datasets


def extract_solution(solution_str):
    solution = re.search(r"#### (\-?[0-9\.\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution


def load_gsm8k(args, save_dir):
    """Load GSM8K, falling back to locally cached Arrow files in offline mode.

    datasets.map() writes temporary Arrow files beside the source Arrow file.
    For a cached GSM8K dataset that directory is under Hugging Face's cache,
    which can be read-only in a sandbox. We copy the cached Arrow files into
    the writable save directory before mapping them.
    """
    if args.local_dataset_path is not None:
        return datasets.load_dataset(args.local_dataset_path, "main")

    if args.offline:
        cache_root = os.path.expanduser("~/.cache/huggingface/datasets")
        candidates = glob.glob(
            os.path.join(cache_root, "openai___gsm8k", "main", "0.0.0", "*")
        )
        for cache_dir in candidates:
            train_arrow = os.path.join(cache_dir, "gsm8k-train.arrow")
            test_arrow = os.path.join(cache_dir, "gsm8k-test.arrow")
            if os.path.isfile(train_arrow) and os.path.isfile(test_arrow):
                print(f"Loading cached GSM8K Arrow files from {cache_dir}")
                local_cache = os.path.join(save_dir, "_hf_cache")
                os.makedirs(local_cache, exist_ok=True)
                train_copy = os.path.join(local_cache, "gsm8k-train.arrow")
                test_copy = os.path.join(local_cache, "gsm8k-test.arrow")
                shutil.copyfile(train_arrow, train_copy)
                shutil.copyfile(test_arrow, test_copy)
                return datasets.DatasetDict(
                    {
                        "train": datasets.Dataset.from_file(train_copy),
                        "test": datasets.Dataset.from_file(test_copy),
                    }
                )
        raise FileNotFoundError(
            "No cached GSM8K Arrow files found; remove --offline or pass --local_dataset_path."
        )

    return datasets.load_dataset("openai/gsm8k", "main")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local_dir",
        default=None,
        help="Deprecated; use --local_save_dir.",
    )
    parser.add_argument(
        "--local_save_dir",
        default="data/gsm8k",
        help="Directory for train.parquet and test.parquet.",
    )
    parser.add_argument(
        "--local_dataset_path",
        default=None,
        help="Optional local raw dataset path instead of downloading openai/gsm8k.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load from Hugging Face cache/offline mode.",
    )
    args = parser.parse_args()

    if args.local_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    save_dir = args.local_dir if args.local_dir is not None else args.local_save_dir
    save_dir = os.path.expanduser(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    data_source = "openai/gsm8k"
    dataset = load_gsm8k(args, save_dir)

    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    instruction_following = (
        'Let\'s think step by step and output the final answer after "####".'
    )

    def make_map_fn(split):
        def process_fn(example, idx):
            # Match the official verl script: remove the raw columns so the
            # preprocessed row contains only verl-style fields.
            question_raw = example.pop("question")
            question = question_raw + " " + instruction_following
            answer_raw = example.pop("answer")
            solution = extract_solution(answer_raw)
            return {
                "data_source": data_source,
                "prompt": [
                    {"role": "user", "content": question},
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer_raw,
                    "question": question_raw,
                },
            }
        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)

    train_path = os.path.join(save_dir, "train.parquet")
    test_path = os.path.join(save_dir, "test.parquet")
    train_dataset.to_parquet(train_path)
    test_dataset.to_parquet(test_path)

    print(f"Train examples: {len(train_dataset)} -> {train_path}")
    print(f"Test examples:  {len(test_dataset)} -> {test_path}")
    if len(test_dataset) != 1319:
        raise RuntimeError(f"Expected 1319 GSM8K test questions, got {len(test_dataset)}")


if __name__ == "__main__":
    main()
