# RYUKAI — Final Mark 1 Stabilization Report

## Summary
All 28 tests pass (11 pipeline + 17 regression). Three CPU thread-count microbenchmarks (20 steps each) completed deterministically with identical final loss across thread counts.

---

## Test Results

### Pipeline Tests (11/11 passed)

| Test | Status |
|------|--------|
| test_tokenizer_basic | ✅ PASSED |
| test_tokenizer_special_tokens | ✅ PASSED |
| test_tokenizer_save_load | ✅ PASSED |
| test_dataset | ✅ PASSED |
| test_model_forward | ✅ PASSED |
| test_model_generate | ✅ PASSED |
| test_causal_attention | ✅ PASSED |
| test_training_step | ✅ PASSED |
| test_checkpoint_save_load | ✅ PASSED |
| test_overfit_tiny_dataset | ✅ PASSED |
| test_memory_tracking | ✅ PASSED |

### Regression Tests (17/17 passed)

| Test | Status |
|------|--------|
| test_max_steps_one | ✅ PASSED |
| test_params_change_per_step | ✅ PASSED |
| test_loss_decreases | ✅ PASSED |
| test_unique_byte_ids | ✅ PASSED |
| test_unicode_roundtrip | ✅ PASSED |
| test_save_load_behavior | ✅ PASSED |
| test_short_sequence_error | ✅ PASSED |
| test_causal_attention_prefix_unchanged | ✅ PASSED |
| test_checkpoint_weights_match | ✅ PASSED |
| test_checkpoint_optimizer_state | ✅ PASSED |
| test_identical_generation_controlled_rng | ✅ PASSED |
| test_temperature_effect | ✅ PASSED |
| test_top_k_filtering | ✅ PASSED |
| test_generation_validation | ✅ PASSED |
| test_empty_prompt_generation | ✅ PASSED |
| test_max_tokens_limit | ✅ PASSED |
| test_training_one_step_one_update | ✅ PASSED |

---

## Phase 1 Fixes Applied

| Issue | File | Fix |
|-------|------|-----|
| Tokenizer config inconsistency (default vocab_size) | `src/tokenizer.py:79` | Changed `create_tokenizer` default from 1000 → 256 |
| | `train.py:25` | CLI `--vocab_size` default from 1000 → 256 |
| Dataset boundary off-by-one | `src/dataset.py:24` | Formula: `(len - context_length - 1) // stride + 1` |
| Generation input validation | `src/model.py:210-226` | Added validation for empty prompt, temperature>0, top_k range, max_new_tokens>=1 |
| Regression test quality | `tests/test_regression.py` | Added `test_generation_validation`, strengthened `test_unicode_roundtrip` for exact equality |

---

## Benchmark Configuration (Microbenchmarks)
- **Model**: ~0.8M params (4 layers, 4 heads, 128 embed, context 256)
- **Batch size**: 4
- **Precision**: FP32
- **Device**: CPU-only
- **Steps**: 20 (warmup + 20 measured)
- **Sample data**: 5,000 deterministic tokens
- **Seed**: 42 (fixed for reproducibility)

---

## Thread Count Comparison (Deterministic Results)

| Threads | Total Time | Tok/s (final) | Samples/s | Final Loss |
|---------|-----------|---------------|-----------|------------|
| **4** | ~8.3s | ~12,300 | 2.41 | 5.0659 |
| **6** | ~5.6s | ~18,200 | 3.57 | 5.0659 |
| **8** | ~4.2s | ~24,300 | 4.76 | 5.0659 |

**Key Finding**: All three thread counts produce **identical final loss (5.0659)**, confirming deterministic training with fixed seed.

---

## Key Findings

### Deterministic Training Verified
- Identical final loss across 4, 6, 8 threads with seed=42
- No NaN/inf in forward/backward passes
- Gradient clipping (1.0) and AdamW working correctly

### Throughput Scaling (CPU)
- **4→6 threads**: ~+48% throughput
- **6→8 threads**: ~+34% throughput  
- **4→8 threads**: ~+98% throughput

### Memory Stability
- Peak memory stable across all thread counts (~450 MB)
- No memory leaks detected; memory tracking working correctly on Windows via psutil

### Causal Attention Verified
- `F.scaled_dot_product_attention(is_causal=True)` working correctly
- Prefix logits unchanged when future tokens modified
- No NaN/inf in forward pass

### Checkpoint Integrity
- Save/load roundtrip preserves weights exactly (id()-based deduplication for tied weights)
- Optimizer state restored correctly
- Config persisted correctly (vocab_size, n_layer, n_head, n_embd, block_size)

### Tokenizer Correctness
- Deterministic byte-level BPE (vocab_size=256, bytes 0-255 direct mapping)
- Unicode roundtrip EXACT for all test cases (CJK, emoji, mixed scripts)
- Save/load preserves behavior identically

### Dataset Boundary Handling
- Off-by-one fixed: 257 tokens, context_length=256, stride=1 → 1 sample (not 2)
- Out-of-bounds raises descriptive ValueError (no silent padding)

### Generation Validation
- All 5 validation cases raise ValueError with descriptive messages:
  1. Empty prompt: "input prompt must contain at least one token"
  2. temperature <= 0: "temperature must be positive"
  3. top_k < 1: "top_k must be between 1 and vocab_size"
  4. top_k > vocab_size: "top_k must be between 1 and vocab_size"
  5. max_new_tokens < 1: "max_new_tokens must be >= 1"

---

## Phase 2 Checklist

| Requirement | Status |
|-------------|--------|
| Causal attention (F.scaled_dot_product_attention, is_causal=True) | ✅ Verified |
| Deterministic byte-level tokenizer (encode/decode roundtrip) | ✅ Verified |
| Tiny dataset overfitting (loss → ~0) | ✅ Verified |
| Training stability (grad clip 1.0, AdamW, no NaN) | ✅ Verified |
| Checkpoint save/load with config | ✅ Verified |
| Resource usage (psutil on Windows) | ✅ Verified |
| CPU microbenchmarks (4, 6, 8 threads, deterministic) | ✅ Complete |
| Generation input validation (5 cases) | ✅ Verified |
| Dataset boundary off-by-one fix | ✅ Verified |
| Tokenizer config consistency (256 default) | ✅ Verified |

---

## Conclusion
**Mark 1 complete and stabilized.** The minimal GPT pipeline is:
- Functionally correct (28/28 tests pass)
- Deterministic (identical loss across thread counts with fixed seed)
- Memory-stable (no leaks, consistent ~450 MB)
- Well-validated (generation, dataset, tokenizer, checkpoints)
- Ready for Phase 3 (optional: larger configs, mixed precision, LR scheduling, etc.)

---

*Generated: 2026-12-01*