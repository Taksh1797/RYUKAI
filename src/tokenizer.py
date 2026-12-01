"""Minimal byte-level tokenizer for RYUKAI."""

import json
import os
from typing import List, Dict, Optional


class BPETokenizer:
    """Deterministic byte-level tokenizer (exactly 256 tokens, no BPE merges)."""

    def __init__(self, vocab_size: int = 256):
        if vocab_size != 256:
            raise ValueError(f"vocab_size must be exactly 256, got {vocab_size}")
        self.vocab_size = 256
        # Build vocabulary: direct byte-to-id mapping (0-255)
        self.vocab: Dict[int, bytes] = {}
        self.inv_vocab: Dict[bytes, int] = {}
        self._build_vocab()

    def _build_vocab(self) -> None:
        """Build deterministic vocabulary with exactly 256 entries (bytes 0-255)."""
        for i in range(256):
            self.vocab[i] = bytes([i])
            self.inv_vocab[bytes([i])] = i

    def train(self, texts: List[str]) -> None:
        """No training needed for deterministic byte tokenizer."""
        pass

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs (byte-level)."""
        if not text:
            return []
        # Direct byte-to-id mapping - deterministic, no fallback needed
        return [self.inv_vocab[bytes([b])] for b in text.encode('utf-8')]

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs to text. Raises ValueError for invalid token IDs."""
        if not ids:
            return ""
        parts = []
        for idx in ids:
            if not isinstance(idx, int):
                raise ValueError(f"token ID must be int, got {type(idx).__name__}")
            if idx < 0 or idx >= 256:
                raise ValueError(f"token ID {idx} out of valid range [0, 255]")
            parts.append(self.vocab[idx])
        return b''.join(parts).decode('utf-8', errors='replace')

    def save(self, path: str) -> None:
        """Save tokenizer to file."""
        data = {
            "vocab_size": self.vocab_size,
        }
        with open(path, 'w') as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> 'BPETokenizer':
        """Load tokenizer from file. Raises ValueError for legacy vocab_size != 256."""
        with open(path, 'r') as f:
            data = json.load(f)
        vocab_size = data.get("vocab_size", 256)
        if vocab_size != 256:
            raise ValueError(
                f"Legacy checkpoint has vocab_size={vocab_size}. "
                f"RYUKAI now requires exactly 256. "
                f"Regenerate checkpoint with current tokenizer."
            )
        tokenizer = cls(vocab_size)
        # Rebuild vocabulary (deterministic, same every time)
        tokenizer._build_vocab()
        return tokenizer

    def __len__(self) -> int:
        return len(self.vocab)


def create_tokenizer(texts: List[str], vocab_size: int = 256) -> BPETokenizer:
    """Create and initialize a tokenizer."""
    tokenizer = BPETokenizer(vocab_size)
    tokenizer.train(texts)
    return tokenizer
