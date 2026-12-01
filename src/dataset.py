"""Minimal dataset loader for RYUKAI."""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Iterator, Optional
import random
from pathlib import Path


class TextDataset(Dataset):
    """Dataset for language modeling with sliding window."""

    def __init__(
        self,
        tokens: List[int],
        context_length: int = 256,
        stride: int = 128,
    ):
        self.tokens = tokens
        self.context_length = context_length
        self.stride = stride

        # Calculate number of samples
        # Each sample needs context_length+1 tokens (input + one target)
        self.num_samples = max(0, (len(tokens) - context_length - 1) // stride + 1)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        start = idx * self.stride
        end = start + self.context_length + 1  # +1 for target

        if end > len(self.tokens):
            raise ValueError(
                f"Index {idx} out of bounds: request end={end} exceeds token count={len(self.tokens)}. "
                f"This indicates a misconfigured dataset (tokens too short for context_length/stride)."
            )

        chunk = self.tokens[start:end]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)

        return {"input_ids": x, "labels": y}


def create_dataloader(
    tokens: List[int],
    context_length: int = 256,
    batch_size: int = 4,
    stride: int = 128,
    shuffle: bool = True,
    num_workers: int = 0,
    allow_empty: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """Create a DataLoader for training."""
    dataset = TextDataset(tokens, context_length, stride)
    if len(dataset) == 0:
        if allow_empty:
            import warnings
            warnings.warn(
                f"Validation dataset is empty: {len(tokens)} tokens, "
                f"need at least {context_length + 1} tokens "
                f"for context_length={context_length} and stride={stride}. "
                f"Got 0 samples. Validation will return inf."
            )
            # Return a DataLoader that won't crash on empty dataset
            # Use SequentialSampler to avoid RandomSampler requirement for num_samples > 0
            from torch.utils.data import SequentialSampler
            return DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=False,
                sampler=SequentialSampler(dataset),
                drop_last=drop_last,
            )
        else:
            raise ValueError(
                f"Dataset too short: {len(tokens)} tokens, "
                f"need at least {context_length + 1} tokens "
                f"for context_length={context_length} and stride={stride}. "
                f"Got {len(dataset)} samples."
            )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=drop_last,
    )


def load_text_files(data_dir: str) -> str:
    """Load all text files from a directory."""
    path = Path(data_dir)
    texts = []
    for file_path in path.rglob("*.txt"):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                texts.append(f.read())
        except Exception as e:
            print(f"Warning: Could not read {file_path}: {e}")
    return "\n".join(texts)


def create_sample_data(output_path: str, size_mb: int = 10) -> None:
    """Create sample training data."""
    # Simple repetitive text for testing
    base_text = (
        "The quick brown fox jumps over the lazy dog. "
        "Hello world, this is a test of the RYUKAI language model. "
        "Machine learning is fascinating. Neural networks learn patterns. "
        "Transformers use attention mechanisms. "
        "Training requires patience and compute. "
        "Small models can still learn useful representations. "
    )

    # Repeat to reach desired size
    target_bytes = size_mb * 1024 * 1024
    repeats = max(1, target_bytes // len(base_text.encode('utf-8')))
    full_text = base_text * repeats

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(full_text)

    print(f"Created sample data at {output_path} ({len(full_text)} chars)")