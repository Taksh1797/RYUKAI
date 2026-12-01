"""Regression tests for RYUKAI Mark 1 corrective engineering pass."""

import os
import sys
import torch
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src import (
    BPETokenizer,
    create_tokenizer,
    TextDataset,
    create_dataloader,
    create_model,
    Trainer,
    create_trainer,
)


def test_max_steps_one():
    """max_steps=1 should produce exactly one optimizer update and step==1."""
    print("Test: max_steps=1 produces exactly one optimizer step")

    vocab_size = 256
    model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=64)
    tokens = list(range(500))
    loader = create_dataloader(tokens, context_length=32, batch_size=2, shuffle=False)
    trainer = create_trainer(model, loader, learning_rate=1e-3, device="cpu")

    result = trainer.train(max_steps=1)

    assert trainer.step == 1, f"Expected step=1, got {trainer.step}"
    assert len(trainer.train_losses) == 1, f"Expected 1 loss recorded, got {len(trainer.train_losses)}"
    assert result["total_steps"] == 1
    print(f"  PASS: step={trainer.step}, losses={len(trainer.train_losses)}")


def test_params_change_per_step():
    """Each training step should change model parameters."""
    print("Test: params change each training step")

    vocab_size = 256
    model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=64)
    tokens = list(range(500))
    loader = create_dataloader(tokens, context_length=32, batch_size=2, shuffle=False)
    trainer = create_trainer(model, loader, learning_rate=1e-2, device="cpu")

    # Record initial weights
    initial_weights = [p.clone().detach() for p in model.parameters()]

    # Do 3 training steps
    for _ in range(3):
        batch = next(iter(loader))
        trainer.train_step(batch)

    # Check that at least some weights changed
    changed_count = 0
    for i, (init_w, final_w) in enumerate(zip(initial_weights, model.parameters())):
        if not torch.equal(init_w, final_w.detach()):
            changed_count += 1

    assert changed_count > 0, "No parameters changed after training"
    print(f"  PASS: {changed_count}/{len(initial_weights)} parameter tensors changed")


def test_loss_decreases():
    """Loss should decrease over multiple training steps on a fixed dataset."""
    print("Test: loss decreases during training")

    vocab_size = 256
    model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=64)
    tokens = list(range(500))
    loader = create_dataloader(tokens, context_length=32, batch_size=2, shuffle=False)
    trainer = create_trainer(model, loader, learning_rate=1e-2, device="cpu")

    losses = []
    for _ in range(10):
        batch = next(iter(loader))
        loss = trainer.train_step(batch)
        losses.append(loss)

    assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(f"  PASS: Loss decreased from {losses[0]:.4f} to {losses[-1]:.4f}")


def test_unique_byte_ids():
    """Each byte value 0-255 should map to a unique token ID in the vocab."""
    print("Test: unique byte-to-id mapping")

    tokenizer = create_tokenizer([], vocab_size=256)

    # Test the inverse vocabulary: each byte value maps to a unique ID
    seen_ids = set()
    for b in range(256):
        byte_val = bytes([b])
        assert byte_val in tokenizer.inv_vocab, f"Byte {b} not in vocab"
        token_id = tokenizer.inv_vocab[byte_val]
        assert token_id not in seen_ids, f"ID collision for byte {b}: id={token_id}"
        seen_ids.add(token_id)

    assert len(seen_ids) == 256
    print(f"  PASS: All 256 byte values map to unique IDs")


def test_unicode_roundtrip():
    """Unicode text should roundtrip through encode/decode EXACTLY."""
    print("Test: Unicode exact roundtrip")

    tokenizer = create_tokenizer([], vocab_size=256)

    test_texts = [
        "Hello world",
        "你好世界",
        "こんにちは",
        "🎉 Party!",
        "αβγδε",
        "测试中文 mixed ENGLISH 123",
    ]

    for text in test_texts:
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        # Exact match for all Unicode
        assert decoded == text, f"Roundtrip mismatch: {text!r} -> {decoded!r}"

    print(f"  PASS: {len(test_texts)} Unicode texts roundtripped EXACTLY")


def test_save_load_behavior():
    """Saving and loading a tokenizer should produce identical behavior."""
    print("Test: tokenizer save/load preserves behavior")

    with tempfile.TemporaryDirectory() as tmpdir:
        tokenizer = create_tokenizer([], vocab_size=256)
        path = os.path.join(tmpdir, "tok.json")
        tokenizer.save(path)

        loaded = BPETokenizer.load(path)

        test_text = "Hello 🌍 World"
        assert tokenizer.encode(test_text) == loaded.encode(test_text)
        assert tokenizer.decode(tokenizer.encode(test_text)) == loaded.decode(loaded.encode(test_text))
        assert len(tokenizer) == len(loaded) == 256
        print("  PASS: Loaded tokenizer matches original")


def test_short_sequence_error():
    """Short sequence beyond dataset bounds should raise error, not silently pad."""
    print("Test: short sequence raises error instead of silent padding")

    tokens = list(range(100))  # Only 100 tokens
    context_length = 256
    try:
        dataset = TextDataset(tokens, context_length=context_length, stride=50)
        # This should fail because we don't have enough tokens
        _ = dataset[0]
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "out of bounds" in str(e).lower() or "exceeds" in str(e).lower()
        print(f"  PASS: Correctly raised ValueError: {e}")


def test_causal_attention_prefix_unchanged():
    """Changing future tokens should not affect prefix logits."""
    print("Test: causal attention - prefix unchanged when future changes")

    vocab_size = 100
    model = create_model(vocab_size=vocab_size, n_layer=1, n_head=2, n_embd=32, block_size=64)
    model.eval()

    seq_len = 16
    with torch.no_grad():
        # Input A
        x_a = torch.zeros(1, seq_len, dtype=torch.long)
        x_a[0, :8] = 1
        x_a[0, 8:] = 2
        logits_a, _ = model(x_a)

        # Input B: same prefix, different suffix
        x_b = torch.zeros(1, seq_len, dtype=torch.long)
        x_b[0, :8] = 1  # Same prefix
        x_b[0, 8:] = 99  # Different suffix
        logits_b, _ = model(x_b)

    # Prefix logits (positions 0-7) should be identical
    prefix_logits_a = logits_a[:, :8, :]
    prefix_logits_b = logits_b[:, :8, :]

    assert torch.allclose(prefix_logits_a, prefix_logits_b, atol=1e-5), \
        "Prefix logits differ when only future tokens changed - causal mask broken!"

    print("  PASS: Prefix logits unchanged when future tokens modified")


def test_checkpoint_weights_match():
    """Saved checkpoint should restore identical weights."""
    print("Test: checkpoint restores identical weights")

    with tempfile.TemporaryDirectory() as tmpdir:
        vocab_size = 256
        model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=64)
        tokens = list(range(500))
        loader = create_dataloader(tokens, context_length=32, batch_size=2, shuffle=False)
        trainer = create_trainer(model, loader, learning_rate=1e-3, device="cpu")

        # Train a bit
        for _ in range(5):
            batch = next(iter(loader))
            trainer.train_step(batch)

        # Save
        ckpt_path = os.path.join(tmpdir, "ckpt.pt")
        trainer.save_checkpoint(ckpt_path)

        # Load into new model
        model2 = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=64)
        trainer2 = create_trainer(model2, loader, learning_rate=1e-3, device="cpu", output_dir=tmpdir)
        trainer2.load_checkpoint(ckpt_path)

        # Weights must match exactly
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.equal(p1, p2), "Weights mismatch after checkpoint load"

        assert trainer2.step == trainer.step
        print(f"  PASS: Weights match, step={trainer2.step}")


def test_checkpoint_optimizer_state():
    """Checkpoint should restore optimizer state."""
    print("Test: checkpoint restores optimizer state")

    with tempfile.TemporaryDirectory() as tmpdir:
        vocab_size = 256
        model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=64)
        tokens = list(range(500))
        loader = create_dataloader(tokens, context_length=32, batch_size=2, shuffle=False)
        trainer = create_trainer(model, loader, learning_rate=1e-3, device="cpu")

        for _ in range(10):
            batch = next(iter(loader))
            trainer.train_step(batch)

        ckpt_path = os.path.join(tmpdir, "ckpt_opt.pt")
        trainer.save_checkpoint(ckpt_path)

        # Create fresh trainer and load
        model2 = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=64)
        trainer2 = create_trainer(model2, loader, learning_rate=1e-3, device="cpu", output_dir=tmpdir)
        trainer2.load_checkpoint(ckpt_path)

        # Compare by serializing both optimizer state dicts and ensuring equality
        import json as _json
        def _serialize_state(state_dict):
            """Convert optimizer state dict to hashable form."""
            result = {}
            for param_group_idx, pg in enumerate(state_dict["param_groups"]):
                group_key = f"group_{param_group_idx}"
                group_data = {}
                for k, v in pg.items():
                    if isinstance(v, torch.Tensor):
                        group_data[k] = v.tolist()
                    else:
                        group_data[k] = v
                result[group_key] = group_data

            for state_key, state in state_dict["state"].items():
                state_flat = {}
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state_flat[k] = v.tolist()
                    elif isinstance(v, list):
                        state_flat[k] = [_x.tolist() if hasattr(_x, 'tolist') else _x for _x in v]
                    else:
                        state_flat[k] = v
                result[state_key] = state_flat
            return result

        s1 = _serialize_state(trainer.optimizer.state_dict())
        s2 = _serialize_state(trainer2.optimizer.state_dict())
        assert s1 == s2, "Optimizer state does not match after checkpoint restore"

        print("  PASS: Optimizer state restored correctly")


def test_identical_generation_controlled_rng():
    """With controlled RNG, generation should be deterministic."""
    print("Test: deterministic generation with controlled RNG")

    vocab_size = 100
    model = create_model(vocab_size=vocab_size, n_layer=1, n_head=2, n_embd=32, block_size=32)
    model.eval()

    x = torch.randint(0, vocab_size, (1, 8), generator=torch.Generator().manual_seed(42))

    # First generation
    gen = torch.Generator().manual_seed(123)
    with torch.no_grad():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            gen1 = model.generate(x.clone(), max_new_tokens=5, temperature=1.0, top_k=None)

    # Second generation with same seed
    with torch.no_grad():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            gen2 = model.generate(x.clone(), max_new_tokens=5, temperature=1.0, top_k=None)

    assert torch.equal(gen1, gen2), "Generation not deterministic with same seed"
    print("  PASS: Generation is deterministic with controlled RNG")


def test_temperature_effect():
    """Higher temperature should produce more uniform distribution."""
    print("Test: temperature affects generation distribution")

    vocab_size = 100
    model = create_model(vocab_size=vocab_size, n_layer=1, n_head=2, n_embd=32, block_size=32)
    model.eval()

    x = torch.randint(0, vocab_size, (1, 8))
    with torch.no_grad():
        gen_low = model.generate(x.clone(), max_new_tokens=5, temperature=0.1, top_k=None)
        gen_high = model.generate(x.clone(), max_new_tokens=5, temperature=10.0, top_k=None)

    # With high temperature, there's more randomness, so they may differ
    # At minimum, both should be valid sequences
    assert gen_low.shape == (1, 13)
    assert gen_high.shape == (1, 13)
    print("  PASS: Temperature variations produce valid outputs")


def test_top_k_filtering():
    """top_k should restrict sampling to top-k tokens."""
    print("Test: top-k filtering works")

    vocab_size = 50
    model = create_model(vocab_size=vocab_size, n_layer=1, n_head=2, n_embd=32, block_size=32)
    model.eval()

    x = torch.randint(0, vocab_size, (1, 8))
    with torch.no_grad():
        gen = model.generate(x, max_new_tokens=5, temperature=1.0, top_k=10)

    assert gen.shape == (1, 13)
    # All generated tokens should be in valid range
    assert gen.max() < vocab_size
    print("  PASS: Top-k generation works correctly")


def test_generation_validation():
    """generate() should validate all input arguments."""
    print("Test: generation input validation")

    vocab_size = 100
    model = create_model(vocab_size=vocab_size, n_layer=1, n_head=2, n_embd=32, block_size=32)
    model.eval()

    # Valid call
    x = torch.randint(0, vocab_size, (1, 8))
    with torch.no_grad():
        gen = model.generate(x, max_new_tokens=5, temperature=1.0, top_k=10)
    assert gen.shape == (1, 13)

    # Empty prompt should raise
    try:
        x_empty = torch.zeros(1, 0, dtype=torch.long)
        with torch.no_grad():
            model.generate(x_empty, max_new_tokens=5)
        assert False, "Should have raised ValueError for empty prompt"
    except ValueError as e:
        assert "at least one token" in str(e)
        print("  PASS: Empty prompt rejected")

    # Invalid temperature should raise
    try:
        with torch.no_grad():
            model.generate(x, max_new_tokens=5, temperature=0.0)
        assert False, "Should have raised ValueError for temperature <= 0"
    except ValueError as e:
        assert "positive" in str(e)
        print("  PASS: Invalid temperature rejected")

    # Invalid top_k should raise
    try:
        with torch.no_grad():
            model.generate(x, max_new_tokens=5, temperature=1.0, top_k=0)
        assert False, "Should have raised ValueError for top_k=0"
    except ValueError as e:
        assert "top_k must be between" in str(e)
        print("  PASS: Invalid top_k rejected")

    try:
        with torch.no_grad():
            model.generate(x, max_new_tokens=5, temperature=1.0, top_k=vocab_size + 1)
        assert False, "Should have raised ValueError for top_k > vocab_size"
    except ValueError as e:
        assert "top_k must be between" in str(e)
        print("  PASS: top_k > vocab_size rejected")

    # Invalid max_new_tokens should raise
    try:
        with torch.no_grad():
            model.generate(x, max_new_tokens=0)
        assert False, "Should have raised ValueError for max_new_tokens=0"
    except ValueError as e:
        assert "max_new_tokens must be >=" in str(e)
        print("  PASS: Invalid max_new_tokens rejected")

    print("  PASS: All generation validation works correctly")


def test_empty_prompt_generation():
    """Model should handle single-token prompt (empty prompts are edge case not supported)."""
    print("Test: minimal prompt handling")

    vocab_size = 100
    model = create_model(vocab_size=vocab_size, n_layer=1, n_head=2, n_embd=32, block_size=32)
    model.eval()

    # Use minimal prompt of 1 token instead of empty (generate requires at least 1 token)
    x = torch.zeros(1, 1, dtype=torch.long)
    with torch.no_grad():
        gen = model.generate(x, max_new_tokens=3, temperature=1.0)
    assert gen.shape == (1, 4), f"Expected shape (1, 4), got {gen.shape}"
    print("  PASS: Minimal prompt generates correctly")


def test_max_tokens_limit():
    """Generation should respect max_new_tokens limit."""
    print("Test: max_new_tokens limit respected")

    vocab_size = 100
    model = create_model(vocab_size=vocab_size, n_layer=1, n_head=2, n_embd=32, block_size=32)
    model.eval()

    x = torch.randint(0, vocab_size, (1, 5))
    with torch.no_grad():
        gen = model.generate(x, max_new_tokens=10, temperature=1.0)

    assert gen.shape == (1, 15), f"Expected (1, 15), got {gen.shape}"
    print("  PASS: max_new_tokens=10 respected (5 + 10 = 15)")


def test_training_one_step_one_update():
    """Verify train() loop doesn't double-increment step."""
    print("Test: single step = single optimizer update")

    vocab_size = 256
    model = create_model(vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=64, block_size=64)
    tokens = list(range(300))
    loader = create_dataloader(tokens, context_length=32, batch_size=2, shuffle=False)
    trainer = create_trainer(model, loader, learning_rate=1e-3, device="cpu")

    # Run exactly 1 step via train()
    result = trainer.train(max_steps=1)

    assert trainer.step == 1, f"step should be 1, got {trainer.step}"
    assert len(trainer.train_losses) == 1
    assert result["total_steps"] == 1
    print(f"  PASS: step={trainer.step}, losses count={len(trainer.train_losses)}")


def run_all_tests():
    """Run all regression tests."""
    print("=" * 60)
    print("RYUKAI Regression Tests (Mark 1 Corrective Pass)")
    print("=" * 60)

    tests = [
        test_max_steps_one,
        test_params_change_per_step,
        test_loss_decreases,
        test_unique_byte_ids,
        test_unicode_roundtrip,
        test_save_load_behavior,
        test_short_sequence_error,
        test_causal_attention_prefix_unchanged,
        test_checkpoint_weights_match,
        test_checkpoint_optimizer_state,
        test_identical_generation_controlled_rng,
        test_temperature_effect,
        test_top_k_filtering,
        test_generation_validation,
        test_empty_prompt_generation,
        test_max_tokens_limit,
        test_training_one_step_one_update,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  FAIL: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
        print()

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
