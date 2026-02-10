#!/usr/bin/env python3
"""
Pre-process and cache dataset to avoid startup delay.
Run this once before training to tokenize and filter prompts.
"""
import os
from transformers import AutoTokenizer
from datasets import load_dataset
from verl.utils.dataset.rl_dataset import RLHFDataset

def preload_dataset(
    data_path: str,
    tokenizer_path: str,
    max_prompt_length: int = 1024,
    cache_dir: str = "~/.cache/verl/rlhf",
    num_workers: int = 8
):
    """Preload and cache the dataset with tokenization and filtering."""

    cache_dir = os.path.expanduser(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    print(f"Loading dataset from {data_path}...")

    # Create RLHFDataset which handles filtering
    dataset = RLHFDataset(
        data_source=data_path,
        tokenizer=tokenizer,
        max_prompt_length=max_prompt_length,
        cache_dir=cache_dir,
        filter_prompts=True,
        num_workers=num_workers
    )

    print(f"Dataset loaded and cached with {len(dataset)} examples")
    print(f"Cache location: {cache_dir}")

    # Force materialization by accessing first item
    _ = dataset[0]

    return dataset

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True, help="Path to dataset")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer path/name")
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--cache_dir", default="~/.cache/verl/rlhf")
    parser.add_argument("--num_workers", type=int, default=8)

    args = parser.parse_args()

    preload_dataset(
        data_path=args.data_path,
        tokenizer_path=args.tokenizer,
        max_prompt_length=args.max_prompt_length,
        cache_dir=args.cache_dir,
        num_workers=args.num_workers
    )

    print("✓ Dataset preprocessing complete!")
