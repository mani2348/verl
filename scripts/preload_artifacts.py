#!/usr/bin/env python3
"""
Comprehensive artifact preloading for VERL GRPO training.
Preloads model, tokenizer, dataset, and LoRA adapters to minimize startup time.
"""
import os
import sys
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def preload_model(model_path: str, cache_dir: str, dtype: str = "bfloat16"):
    """Preload base model to local cache."""
    print(f"[1/4] Preloading model from {model_path}...")
    start = time.time()

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        cache_dir=cache_dir,
        torch_dtype=dtype_map.get(dtype, torch.bfloat16),
        low_cpu_mem_usage=True,
        device_map=None,  # Don't load to GPU
    )

    elapsed = time.time() - start
    print(f"✓ Model loaded in {elapsed:.2f}s")
    print(f"  Cached to: {cache_dir}")

    return model


def preload_tokenizer(tokenizer_path: str, cache_dir: str):
    """Preload tokenizer to local cache."""
    print(f"[2/4] Preloading tokenizer from {tokenizer_path}...")
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        cache_dir=cache_dir,
        trust_remote_code=True
    )

    elapsed = time.time() - start
    print(f"✓ Tokenizer loaded in {elapsed:.2f}s")

    return tokenizer


def preload_lora_adapter(adapter_path: str, base_model, cache_dir: str):
    """Preload LoRA adapter if specified."""
    if not adapter_path:
        print("[3/4] No LoRA adapter specified, skipping...")
        return None

    print(f"[3/4] Preloading LoRA adapter from {adapter_path}...")
    start = time.time()

    # Load adapter
    model_with_adapter = PeftModel.from_pretrained(
        base_model,
        adapter_path,
        torch_dtype=torch.bfloat16,
    )

    elapsed = time.time() - start
    print(f"✓ LoRA adapter loaded in {elapsed:.2f}s")

    return model_with_adapter


def preload_dataset(data_path: str, tokenizer, max_length: int, cache_dir: str):
    """Preload and tokenize dataset."""
    print(f"[4/4] Preloading dataset from {data_path}...")
    start = time.time()

    from datasets import load_dataset

    # Determine file type
    if data_path.endswith('.parquet'):
        dataset = load_dataset('parquet', data_files=data_path, cache_dir=cache_dir)
    elif data_path.endswith('.json') or data_path.endswith('.jsonl'):
        dataset = load_dataset('json', data_files=data_path, cache_dir=cache_dir)
    else:
        dataset = load_dataset(data_path, cache_dir=cache_dir)

    # Tokenize and filter
    def tokenize_and_filter(examples):
        prompts = examples.get('prompt', examples.get('text', []))
        tokens = tokenizer(prompts, truncation=False, add_special_tokens=True)
        lengths = [len(ids) for ids in tokens['input_ids']]

        # Filter by length
        valid_indices = [i for i, l in enumerate(lengths) if l <= max_length]
        return {k: [v[i] for i in valid_indices] for k, v in examples.items()}

    # Process dataset
    if 'train' in dataset:
        dataset = dataset['train']

    processed = dataset.map(
        tokenize_and_filter,
        batched=True,
        num_proc=8,
        desc="Tokenizing and filtering"
    )

    elapsed = time.time() - start
    print(f"✓ Dataset processed in {elapsed:.2f}s")
    print(f"  Examples: {len(processed)}")
    print(f"  Cached to: {cache_dir}")

    return processed


def preload_all(args):
    """Preload all artifacts in parallel where possible."""
    print("=" * 60)
    print("VERL Artifact Preloader for GRPO LoRA Training")
    print("=" * 60)

    cache_base = Path(args.cache_dir).expanduser()
    model_cache = cache_base / "models"
    data_cache = cache_base / "datasets"

    model_cache.mkdir(parents=True, exist_ok=True)
    data_cache.mkdir(parents=True, exist_ok=True)

    total_start = time.time()

    # Step 1 & 2: Load model and tokenizer in parallel
    with ThreadPoolExecutor(max_workers=2) as executor:
        model_future = executor.submit(
            preload_model, args.model_path, str(model_cache), args.dtype
        )
        tokenizer_future = executor.submit(
            preload_tokenizer, args.tokenizer_path or args.model_path, str(model_cache)
        )

        model = model_future.result()
        tokenizer = tokenizer_future.result()

    # Step 3: Load LoRA adapter if specified
    if args.lora_adapter_path:
        preload_lora_adapter(args.lora_adapter_path, model, str(model_cache))
    else:
        print("[3/4] No LoRA adapter specified, skipping...")

    # Step 4: Preload dataset
    if args.data_path:
        preload_dataset(
            args.data_path,
            tokenizer,
            args.max_prompt_length,
            str(data_cache)
        )
    else:
        print("[4/4] No dataset specified, skipping...")

    total_elapsed = time.time() - total_start

    print("=" * 60)
    print(f"✓ All artifacts preloaded in {total_elapsed:.2f}s")
    print("=" * 60)
    print("\nCache locations:")
    print(f"  Models:   {model_cache}")
    print(f"  Datasets: {data_cache}")
    print("\nUpdate your training config to use these local paths:")
    print(f"  model_path: {model_cache}")
    print(f"  data.train_files: {data_cache}")
    print("  use_shm: true")
    print("\nYou can now start training with minimal startup time!")


def main():
    parser = argparse.ArgumentParser(
        description="Preload all artifacts for VERL GRPO training"
    )

    parser.add_argument(
        "--model_path",
        required=True,
        help="HuggingFace model name or path"
    )
    parser.add_argument(
        "--tokenizer_path",
        help="Tokenizer path (defaults to model_path)"
    )
    parser.add_argument(
        "--lora_adapter_path",
        help="Path to pretrained LoRA adapter (optional)"
    )
    parser.add_argument(
        "--data_path",
        help="Path to training dataset (parquet/json)"
    )
    parser.add_argument(
        "--max_prompt_length",
        type=int,
        default=1024,
        help="Maximum prompt length for filtering"
    )
    parser.add_argument(
        "--cache_dir",
        default="~/.cache/verl",
        help="Base cache directory"
    )
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
        help="Model dtype"
    )

    args = parser.parse_args()

    preload_all(args)


if __name__ == "__main__":
    main()
