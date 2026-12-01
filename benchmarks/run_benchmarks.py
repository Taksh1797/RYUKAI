#!/usr/bin/env python3
"""CPU benchmarks for RYUKAI at 4, 6, 8 threads with fixed seeds."""

import os
import sys
import json
import time
import torch

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src import (
    create_model,
    create_dataloader,
    create_trainer,
)


def set_seed(seed=42):
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def benchmark_config(
    threads: int,
    vocab_size: int = 256,
    context_length: int = 256,
    batch_size: int = 4,
    n_layer: int = 4,
    n_head: int = 4,
    n_embd: int = 128,
    max_steps: int = 20,
    seed: int = 42,
) -> dict:
    """Run a single benchmark configuration."""
    set_seed(seed)
    torch.set_num_threads(threads)

    print(f"\n{'='*60}")
    print(f"Benchmark: {threads} threads")
    print(f"{'='*60}")
    print(f"Config: vocab={vocab_size}, ctx={context_length}, bs={batch_size}")
    print(f"        layers={n_layer}, heads={n_head}, embd={n_embd}")
    print(f"        steps={max_steps}, seed={seed}")
    print(f"Torch threads: {torch.get_num_threads()}")

    # Create model and data
    model = create_model(
        vocab_size=vocab_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        block_size=context_length,
    )

    # Generate deterministic token data
    import random as _random
    _random.seed(seed)
    tokens = [_random.randint(0, vocab_size - 1) for _ in range(5000)]

    loader = create_dataloader(
        tokens,
        context_length=context_length,
        batch_size=batch_size,
        stride=128,
        shuffle=False,
        num_workers=0,
    )

    trainer = create_trainer(
        model,
        loader,
        learning_rate=3e-4,
        device="cpu",
        output_dir=f"checkpoints_bench_{threads}t",
    )

    print(f"Model params: {model.get_num_params():,}")

    # Warmup step
    warmup_loader = create_dataloader(
        tokens,
        context_length=context_length,
        batch_size=batch_size,
        stride=128,
        shuffle=False,
        num_workers=0,
    )
    batch = next(iter(warmup_loader))
    _ = trainer.train_step(batch)

    # Benchmark with fresh loader to ensure full dataset iteration
    bench_loader = create_dataloader(
        tokens,
        context_length=context_length,
        batch_size=batch_size,
        stride=128,
        shuffle=False,
        num_workers=0,
    )
    loader_iter = iter(bench_loader)

    start_time = time.perf_counter()
    losses = []

    for step in range(max_steps):
        try:
            batch = next(loader_iter)
        except StopIteration:
            # Restart iterator if we've exhausted the dataset
            loader_iter = iter(bench_loader)
            batch = next(loader_iter)
        loss = trainer.train_step(batch)
        losses.append(loss)

    total_time = time.perf_counter() - start_time

    # Calculate throughput: tokens processed per second
    tokens_per_step = batch_size * context_length
    total_tokens = tokens_per_step * max_steps
    tokens_per_sec = total_tokens / total_time

    # Also calculate: samples per second
    total_samples = batch_size * max_steps
    samples_per_sec = total_samples / total_time

    results = {
        "threads": threads,
        "vocab_size": vocab_size,
        "context_length": context_length,
        "batch_size": batch_size,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_embd": n_embd,
        "max_steps": max_steps,
        "seed": seed,
        "model_params": model.get_num_params(),
        "total_time_sec": total_time,
        "total_tokens": total_tokens,
        "total_samples": total_samples,
        "tokens_per_sec": tokens_per_sec,
        "samples_per_sec": samples_per_sec,
        "final_loss": losses[-1],
        "losses": losses,
    }

    print(f"\nResults:")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Tokens processed: {total_tokens:,}")
    print(f"  Throughput: {tokens_per_sec:.0f} tokens/sec")
    print(f"  Samples/sec: {samples_per_sec:.2f}")
    print(f"  Total samples: {total_samples}")
    print(f"  Final loss: {losses[-1]:.4f}")

    return results


def main():
    """Run benchmarks at 4, 6, 8 threads."""
    print("RYUKAI CPU Benchmarks")
    print("Fixed seed (42), corrected throughput calculation")
    print("=" * 60)

    configs = [
        {"threads": 4, "max_steps": 20},
        {"threads": 6, "max_steps": 20},
        {"threads": 8, "max_steps": 20},
    ]

    all_results = []

    for cfg in configs:
        try:
            result = benchmark_config(
                threads=cfg["threads"],
                max_steps=cfg["max_steps"],
                seed=42,
            )
            all_results.append(result)
        except Exception as e:
            print(f"ERROR at {cfg['threads']} threads: {e}")
            import traceback
            traceback.print_exc()

    # Save results
    output_path = os.path.join(project_root, "benchmark_results.json")
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Threads':<10} {'Time(s)':<10} {'Tokens/s':<12} {'Samples/s':<12} {'Total Samples':<15} {'Final Loss':<12}")
    print("-" * 60)

    for r in all_results:
        print(f"{r['threads']:<10} {r['total_time_sec']:<10.2f} {r['tokens_per_sec']:<12.0f} {r['samples_per_sec']:<12.2f} {r['total_samples']:<15} {r['final_loss']:<12.4f}")

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
