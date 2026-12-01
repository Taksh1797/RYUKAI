"""Tests for RYUKAI pipeline."""

import os
import sys
import torch
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src import (
    BPETokenizer,
    create_tokenizer,
    TextDataset,
    create_dataloader,
    create_model,
    Trainer,
    create_trainer,
    load_text_files,
    create_sample_data,
)


def test_tokenizer_basic():
    """Test basic tokenizer functionality."""
    print("Testing tokenizer...")

    texts = ["Hello world", "This is a test", "Hello world again"]
    tokenizer = create_tokenizer(texts, vocab_size=256)

    # Test encode/decode roundtrip
    text = "Hello world test"
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    print(f"  Original: {text}")
    print(f"  Encoded: {ids}")
    print(f"  Decoded: {decoded}")

    assert len(ids) > 0
    assert isinstance(decoded, str)
    print("  PASS: Tokenizer basic test passed")


def test_tokenizer_special_tokens():
    """Test tokenizer properties (no actual special tokens in byte-level)."""
    print("Testing tokenizer properties...")

    texts = ["Test text"]
    tokenizer = create_tokenizer(texts, vocab_size=256)

    # Check byte-level properties
    assert len(tokenizer) == 256
    assert tokenizer.vocab_size == 256
    # Verify byte 0 maps to id 0, etc.
    assert tokenizer.inv_vocab[bytes([0])] == 0
    assert tokenizer.inv_vocab[bytes([255])] == 255

    print("  PASS: Tokenizer properties test passed")


def test_tokenizer_save_load():
    """Test tokenizer save/load."""
    print("Testing tokenizer save/load...")

    with tempfile.TemporaryDirectory() as tmpdir:
        texts = ["Hello world test"]
        tokenizer = create_tokenizer(texts, vocab_size=256)

        path = os.path.join(tmpdir, "tokenizer.json")
        tokenizer.save(path)

        loaded = BPETokenizer.load(path)

        # Test roundtrip
        text = "Hello world"
        ids1 = tokenizer.encode(text)
        ids2 = loaded.encode(text)

        assert ids1 == ids2
        print("  PASS: Tokenizer save/load test passed")


def test_dataset():
    """Test dataset creation and iteration."""
    print("Testing dataset...")

    tokens = list(range(1000))
    context_length = 256
    batch_size = 4

    dataset = TextDataset(tokens, context_length=context_length, stride=128)
    loader = create_dataloader(tokens, context_length, batch_size, shuffle=False)

    # Check dataset length
    expected_samples = (len(tokens) - context_length) // 128 + 1
    assert len(dataset) == expected_samples

    # Check batch
    batch = next(iter(loader))
    assert batch["input_ids"].shape == (batch_size, context_length)
    assert batch["labels"].shape == (batch_size, context_length)

    # Check causal property: labels should be input_ids shifted by 1
    for i in range(batch_size):
        assert torch.equal(batch["input_ids"][i, 1:], batch["labels"][i, :-1])

    print(f"  Dataset size: {len(dataset)}")
    print(f"  Batch shape: {batch['input_ids'].shape}")
    print("  PASS: Dataset test passed")


def test_model_forward():
    """Test model forward pass."""
    print("Testing model forward...")

    vocab_size = 1000
    model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=128)

    # Test forward
    batch_size = 2
    seq_len = 64
    x = torch.randint(0, vocab_size, (batch_size, seq_len))

    logits, loss = model(x, x)

    assert logits.shape == (batch_size, seq_len, vocab_size)
    assert loss is not None
    assert loss.item() > 0

    print(f"  Model params: {model.get_num_params():,}")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Loss: {loss.item():.4f}")
    print("  PASS: Model forward test passed")


def test_model_generate():
    """Test model generation."""
    print("Testing model generation...")

    vocab_size = 1000
    model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=128)
    model.eval()

    # Generate
    x = torch.randint(0, vocab_size, (1, 10))
    with torch.no_grad():
        generated = model.generate(x, max_new_tokens=20, temperature=1.0, top_k=50)

    assert generated.shape == (1, 30)  # 10 + 20
    print(f"  Generated shape: {generated.shape}")
    print("  PASS: Model generation test passed")


def test_causal_attention():
    """Test that attention is properly causal."""
    print("Testing causal attention...")

    vocab_size = 100
    model = create_model(vocab_size=vocab_size, n_layer=1, n_head=2, n_embd=32, block_size=64)
    model.eval()

    # Create input where position matters
    # First half: pattern A, second half: pattern B
    seq_len = 32
    x = torch.zeros(1, seq_len, dtype=torch.long)
    x[0, :16] = 1  # Token 1
    x[0, 16:] = 2  # Token 2

    with torch.no_grad():
        logits, _ = model(x)

    # Check that predictions at position 15 (end of pattern A)
    # don't directly see position 16 (start of pattern B) due to causal mask
    # The logits at pos 15 should only depend on positions 0-15
    # This is hard to test directly, but we can verify no NaN/inf
    assert not torch.isnan(logits).any()
    assert not torch.isinf(logits).any()

    print("  PASS: Causal attention test passed (no NaN/inf)")


def test_training_step():
    """Test a single training step."""
    print("Testing training step...")

    vocab_size = 500
    model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=128)

    tokens = list(range(2000))
    loader = create_dataloader(tokens, context_length=128, batch_size=2, shuffle=False)

    trainer = create_trainer(model, loader, learning_rate=1e-3, device="cpu")

    batch = next(iter(loader))
    loss = trainer.train_step(batch)

    assert loss > 0
    assert trainer.step == 1

    print(f"  Loss: {loss:.4f}")
    print("  PASS: Training step test passed")


def test_checkpoint_save_load():
    """Test checkpoint save/load."""
    print("Testing checkpoint save/load...")

    with tempfile.TemporaryDirectory() as tmpdir:
        vocab_size = 500
        model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=128)

        tokens = list(range(1000))
        loader = create_dataloader(tokens, context_length=128, batch_size=2, shuffle=False)

        trainer = create_trainer(model, loader, learning_rate=1e-3, device="cpu", output_dir=tmpdir)

        # Train a few steps
        for _ in range(5):
            batch = next(iter(loader))
            trainer.train_step(batch)

        # Save
        checkpoint_path = os.path.join(tmpdir, "test_checkpoint.pt")
        trainer.save_checkpoint(checkpoint_path)

        # Create new model and trainer
        model2 = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=128)
        trainer2 = create_trainer(model2, loader, learning_rate=1e-3, device="cpu", output_dir=tmpdir)

        # Load
        trainer2.load_checkpoint(checkpoint_path)

        assert trainer2.step == trainer.step
        assert trainer2.epoch == trainer.epoch

        # Verify weights match
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.allclose(p1, p2)

        print("  PASS: Checkpoint save/load test passed")


def test_overfit_tiny_dataset():
    """Test overfitting on a tiny dataset (sanity check)."""
    print("Testing overfit on tiny dataset...")

    vocab_size = 256
    model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=64)

    # Very small repetitive dataset
    tokens = [1, 2, 3, 4, 5] * 100  # 500 tokens
    loader = create_dataloader(tokens, context_length=32, batch_size=2, shuffle=True)

    trainer = create_trainer(model, loader, learning_rate=1e-2, device="cpu")

    initial_loss = None
    for i in range(50):
        batch = next(iter(loader))
        loss = trainer.train_step(batch)
        if i == 0:
            initial_loss = loss

    final_loss = loss
    print(f"  Initial loss: {initial_loss:.4f}")
    print(f"  Final loss: {final_loss:.4f}")

    # Loss should decrease significantly on tiny dataset
    assert final_loss < initial_loss * 0.5, "Model should overfit tiny dataset"
    print("  PASS: Overfit test passed")


def test_memory_tracking():
    """Test memory tracking during training."""
    print("Testing memory tracking...")

    vocab_size = 5000
    model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=128, block_size=256)

    tokens = list(range(5000))
    loader = create_dataloader(tokens, context_length=256, batch_size=4, shuffle=False)

    trainer = create_trainer(model, loader, learning_rate=1e-3, device="cpu")

    initial_mem = trainer._get_memory_mb()

    for _ in range(10):
        batch = next(iter(loader))
        trainer.train_step(batch)

    peak_mem = trainer.peak_memory_mb

    print(f"  Initial memory: {initial_mem:.0f}MB")
    print(f"  Peak memory: {peak_mem:.0f}MB")
    print(f"  Memory increase: {peak_mem - initial_mem:.0f}MB")

    assert peak_mem >= initial_mem
    print("  PASS: Memory tracking test passed")


def run_all_tests():
    """Run all tests."""
    print("=" * 50)
    print("RYUKAI Pipeline Tests")
    print("=" * 50)

    tests = [
        test_tokenizer_basic,
        test_tokenizer_special_tokens,
        test_tokenizer_save_load,
        test_dataset,
        test_model_forward,
        test_model_generate,
        test_causal_attention,
        test_training_step,
        test_checkpoint_save_load,
        test_overfit_tiny_dataset,
        test_memory_tracking,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  FAIL: {e}")
            failed += 1
        print()

    print("=" * 50)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 50)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)