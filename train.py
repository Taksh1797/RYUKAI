#!/usr/bin/env python3
"""Main training script for RYUKAI."""

import argparse
import torch
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src import (
    create_tokenizer,
    create_dataloader,
    create_model,
    create_trainer,
    load_text_files,
    create_sample_data,
)


def main():
    parser = argparse.ArgumentParser(description="RYUKAI GPT Training")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--vocab_size", type=int, default=256, help="Vocabulary size (exactly 256 for byte-level)")
    parser.add_argument("--context_length", type=int, default=256, help="Context length")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--n_layer", type=int, default=4, help="Number of layers")
    parser.add_argument("--n_head", type=int, default=4, help="Number of heads")
    parser.add_argument("--n_embd", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--max_steps", type=int, default=1000, help="Max training steps")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu)")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Output directory")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--create_sample", action="store_true", help="Create sample data")
    parser.add_argument("--sample_size_mb", type=int, default=10, help="Sample data size in MB")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads")

    args = parser.parse_args()

    # Set CPU threads
    torch.set_num_threads(args.threads)
    print(f"Using {args.threads} CPU threads")

    # Create sample data if requested
    if args.create_sample:
        sample_path = os.path.join(args.data_dir, "sample.txt")
        os.makedirs(args.data_dir, exist_ok=True)
        create_sample_data(sample_path, args.sample_size_mb)

    # Load data
    print(f"Loading data from {args.data_dir}...")
    text = load_text_files(args.data_dir)
    print(f"Loaded {len(text)} characters")

    if len(text) == 0:
        print("No data found. Use --create_sample to generate sample data.")
        return

    # Create tokenizer
    print("Training tokenizer...")
    tokenizer = create_tokenizer([text], vocab_size=args.vocab_size)
    print(f"Vocabulary size: {len(tokenizer)}")

    # Save tokenizer
    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer.save(os.path.join(args.output_dir, "tokenizer.json"))

    # Encode text
    print("Encoding text...")
    tokens = tokenizer.encode(text)
    print(f"Encoded {len(tokens)} tokens")

    # Split train/val (90/10)
    split_idx = int(0.9 * len(tokens))
    train_tokens = tokens[:split_idx]
    val_tokens = tokens[split_idx:]

    # Validate training split has enough tokens for at least one sample
    # Need at least (context_length + 1) tokens for sliding window with stride=1
    min_train_tokens = args.context_length + 1
    if len(train_tokens) < min_train_tokens:
        raise ValueError(
            f"Training split too short: {len(train_tokens)} tokens, "
            f"need at least {min_train_tokens} (context_length + 1). "
            f"Use --create_sample or provide more data."
        )

    # Create dataloaders
    train_loader = create_dataloader(
        train_tokens,
        context_length=args.context_length,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    val_loader = create_dataloader(
        val_tokens,
        context_length=args.context_length,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        allow_empty=True,
    )

    # Create model
    print("Creating model...")
    model = create_model(
        vocab_size=len(tokenizer),
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        block_size=args.context_length,
    )
    print(f"Model parameters: {model.get_num_params():,}")

    # Create trainer
    trainer = create_trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=args.learning_rate,
        device=args.device,
        output_dir=args.output_dir,
    )

    # Train
    results = trainer.train(args.max_steps)

    print("\n=== Training Summary ===")
    for k, v in results.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()