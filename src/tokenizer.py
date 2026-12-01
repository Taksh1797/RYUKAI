"""Minimal byte-level tokenizer for RYUKAI."""

import json
from typing import List, Dict, Optional


class BPETokenizer:
    """Deterministic byte-level tokenizer (simplified BPE)."""

    def __init__(self, vocab_size: int = 256):
        # vocab_size must be at least 256 for full byte coverage
        assert vocab_size >= 256, f"vocab_size must be >= 256, got {vocab_size}"
        self.vocab_size = vocab_size  # effective vocabulary size
        self.merges: Dict[tuple, int] = {}  # kept for API compat
        # No actual special tokens - bytes encode everything deterministically
        self._reserved_ids = []  # reserved but unused ids
        # Build vocabulary: direct byte-to-id mapping
        self.vocab: Dict[int, bytes] = {}
        self.inv_vocab: Dict[bytes, int] = {}
        self._build_vocab()

    def _build_vocab(self) -> None:
        """Build deterministic vocabulary with exactly vocab_size entries."""
        # Map each byte value to its natural id (0-255)
        for i in range(256):
            self.vocab[i] = bytes([i])
            self.inv_vocab[bytes([i])] = i
        # Fill remaining slots with placeholder sequences
        # This ensures len(vocab) == vocab_size
        for i in range(256, self.vocab_size):
            placeholder = f"<placeholder_{i}>".encode('utf-8')
            self.vocab[i] = placeholder
            self.inv_vocab[placeholder] = i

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
        """Decode token IDs to text."""
        if not ids:
            return ""
        # Only decode bytes 0-255 (not placeholders)
        parts = []
        for idx in ids:
            if idx < 256 and idx in self.vocab:
                parts.append(self.vocab[idx])
        return b''.join(parts).decode('utf-8', errors='ignore')

    def save(self, path: str) -> None:
        """Save tokenizer to file."""
        data = {
            "vocab_size": self.vocab_size,
        }
        with open(path, 'w') as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> 'BPETokenizer':
        """Load tokenizer from file."""
        with open(path, 'r') as f:
            data = json.load(f)
        tokenizer = cls(data["vocab_size"])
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
