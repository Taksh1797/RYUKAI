#!/usr/bin/env python3
"""Generation script for RYUKAI."""

import argparse
import torch
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src import BPETokenizer, create_model


def main():
    parser = argparse.ArgumentParser(description="RYUKAI Text Generation")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--tokenizer", type=str, required=True, help="Tokenizer path")
    parser.add_argument("--prompt", type=str, default="The quick brown fox", help="Generation prompt")
    parser.add_argument("--max_new_tokens", type=int, default=100, help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads")

    args = parser.parse_args()

    # Set CPU threads
    torch.set_num_threads(args.threads)
    print(f"Using {args.threads} CPU threads")

    # Load tokenizer
    print(f"Loading tokenizer from {args.tokenizer}...")
    tokenizer = BPETokenizer.load(args.tokenizer)
    print(f"Vocabulary size: {len(tokenizer)}")

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=args.device)

    model_config = checkpoint.get("model_config", {})
    vocab_size = model_config.get("vocab_size", len(tokenizer))
    n_layer = model_config.get("n_layer", 4)
    n_head = model_config.get("n_head", 4)
    n_embd = model_config.get("n_embd", 128)
    block_size = model_config.get("block_size", 256)

    # Create model
    model = create_model(
        vocab_size=vocab_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        block_size=block_size,
    )

    # Load weights
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(args.device)
    model.eval()

    print(f"Model parameters: {model.get_num_params():,}")
    print(f"Step: {checkpoint.get('step', 'unknown')}")
    print(f"Best val loss: {checkpoint.get('best_val_loss', 'unknown')}")

    # Encode prompt
    print(f"\nPrompt: {args.prompt}")
    input_ids = tokenizer.encode(args.prompt)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=args.device)

    # Generate
    print(f"Generating {args.max_new_tokens} tokens...")
    with torch.no_grad():
        output = model.generate(
            input_tensor,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )

    # Decode
    generated_ids = output[0].tolist()
    generated_text = tokenizer.decode(generated_ids)

    print(f"\n=== Generated Text ===")
    print(generated_text)


if __name__ == "__main__":
    main()