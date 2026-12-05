# Mark 4.3 Real-World Validation Plan

**Status**: Planning document — no code changes, no commits, no fabricated results  
**Date**: 2026-12-05  
**Based on**: Mark 4.2 completion (344 tests passing, all baseline evaluation + incompatibility gate fixes verified)

---

## 1. Baseline Checkpoint Selection

### Recommended Baseline
| Property | Value |
|----------|-------|
| **Checkpoint file** | `checkpoints/final_step_1000.pt` (10.3 MB) |
| **Training steps** | 1000 |
| **Final val loss** | 5.452033996582031 (from benchmark_results.json) |
| **Model architecture** | vocab=256, n_layer=4, n_head=4, n_embd=128, block_size=256 |
| **Tokenizer** | `checkpoints/tokenizer.json` (must accompany checkpoint) |

**Rationale**: This is the most trained checkpoint available with known-good metrics. The benchmark_results.json confirms reproducible loss ≈ 5.452 across 4/6/8 threads at 20 steps; final_step_1000.pt represents 1000 steps of the same architecture.

### Alternative Baseline
| Property | Value |
|----------|-------|
| **Checkpoint file** | `checkpoints/best_model.pt` (10.3 MB) |
| **Use case** | If final_step_1000.pt fails validator; same architecture, likely same or better loss |

### Validation Dataset
- **Path**: `data/val.txt` (must exist; used by baseline evaluation in rsi.py `_evaluate_baseline_checkpoint`)
- **Hash**: Computed via `config.dataset_hash(config.dataset.validation_path)` — recorded in baseline record as `val_dataset_hash` and used by the incompatibility gate

---

## 2. RSI Session Specification (CPU-Only, Conservative Budgets)

```json
{
  "name": "validation-cpu",
  "baseline_checkpoint": "checkpoints/final_step_1000.pt",
  "metric": "final_val_loss",
  "max_iterations": 3,
  "max_candidates": 15,
  "max_runs": 15,
  "max_total_time_sec": 600,
  "tiebreaker": "perplexity",
  "seed": 42,
  "params": [
    {
      "name": "training.learning_rate",
      "type": "log_uniform",
      "values": { "low": -4.0, "high": -2.0, "samples": 5 }
    },
    {
      "name": "training.batch_size",
      "type": "categorical",
      "values": [2, 4, 8]
    }
  ]
}
```

### Budget Justification
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `max_iterations` | 3 | Minimum to demonstrate carry-forward (iter 1→2→3 weight lineage) |
| `max_candidates` | 15 | 5 LR × 3 BS = 15 unique configs; fits in single study manifest |
| `max_runs` | 15 | All candidates can run; no truncation |
| `max_total_time_sec` | 600 | 10 min wall-clock ceiling; benchmark shows ~1.6–2.2s per 20-step run at 4 threads; 15 runs × ~30s (with eval) ≈ 450s + overhead |
| `metric` | `final_val_loss` | Minimize; registered in `METRIC_REGISTRY`, incompatibility-gate compatible |
| `tiebreaker` | `perplexity` | Minimize; derived from val_loss, also registered |

### Critical Constraints (from rsi.py source)
- **Weight carry-forward only**: Iteration i+1 candidates initialize from iteration i winner's checkpoint **weights** (not optimizer state, not step counter) — enforced by `parent_checkpoint` in SweepDefinition → ExperimentRunner
- **Incompatibility gate**: First iteration winner **must** strictly improve over measured baseline (`beats_previous: true` required). Metric, direction, val_dataset_hash, and eval_config must match exactly.
- **Checkpoint integrity gates**: Winner checkpoint must exist, pass validator against its config, yield non-empty SHA-256
- **Session-wide budgets**: `max_candidates` / `max_runs` are cumulative across all iterations
- **max_total_time_sec**: Best-effort, **invocation-scoped** (resets on resume via `rsi run`)
- **No auto-promotion**: Engine writes only session file under `<runs_dir>/rsi/`

---

## 3. Exact CLI Commands

### Prerequisites
```bash
# Verify data exists
ls data/train.txt data/val.txt checkpoints/final_step_1000.pt checkpoints/tokenizer.json

# Verify baseline config (create if missing)
python -m src.research.cli init --name validation-baseline \
    --train-data data/train.txt \
    --output configs/validation_baseline.json
```

### Baseline Config (`configs/validation_baseline.json`)
Must match the checkpoint architecture exactly:
```json
{
  "experiment_name": "validation-baseline",
  "seed": 42,
  "model": {
    "vocab_size": 256,
    "n_layer": 4,
    "n_head": 4,
    "n_embd": 128,
    "block_size": 256,
    "dropout": 0.0,
    "bias": true
  },
  "dataset": {
    "train_path": "data/train.txt",
    "validation_path": "data/val.txt"
  },
  "training": {
    "max_steps": 20,
    "batch_size": 4,
    "learning_rate": 3e-3,
    "weight_decay": 0.1,
    "betas": [0.9, 0.95],
    "grad_clip": 1.0,
    "num_threads": 4,
    "log_interval": 10,
    "eval_interval": 10,
    "save_interval": 100
  },
  "evaluation": {
    "eval_batches": 10
  }
}
```

### RSI Spec File (`configs/rsi_validation_spec.json`)
```json
{
  "name": "validation-cpu",
  "baseline_checkpoint": "checkpoints/final_step_1000.pt",
  "metric": "final_val_loss",
  "max_iterations": 3,
  "max_candidates": 15,
  "max_runs": 15,
  "max_total_time_sec": 600,
  "tiebreaker": "perplexity",
  "seed": 42,
  "params": [
    {
      "name": "training.learning_rate",
      "type": "log_uniform",
      "values": { "low": -4.0, "high": -2.0, "samples": 5 }
    },
    {
      "name": "training.batch_size",
      "type": "categorical",
      "values": [2, 4, 8]
    }
  ]
}
```

### Command Sequence

```bash
# 1. Create RSI session
python -m src.research.cli rsi create \
  --baseline configs/validation_baseline.json \
  --spec configs/rsi_validation_spec.json \
  --runs-dir experiments/runs

# Output: Created RSI session: rsi-<id>  (e.g., rsi-a1b2c3d4)
# Note the session_id

# 2. Run RSI session (blocks until terminal status)
python -m src.research.cli rsi run rsi-<id> --runs-dir experiments/runs

# 3. Inspect final status (read-only, safe to run anytime)
python -m src.research.cli rsi status rsi-<id> --runs-dir experiments/runs
```

### Resume Capability
If the run is interrupted (Ctrl-C, timeout, crash):
```bash
# Re-run the SAME command — engine resumes from persisted session file
python -m src.research.cli rsi run rsi-<id> --runs-dir experiments/runs
```

---

## 4. Reproduction & Verification Steps

### Pre-Flight Checks
```bash
# 1. Verify all tests pass (baseline)
python -m pytest tests/ -v --tb=short 2>&1 | tail -20
# Expected: 344 passed, 0 failed

# 2. Verify baseline config is valid
python -m src.research.cli validate-config configs/validation_baseline.json

# 3. Verify spec JSON is valid
python -c "import json; print(json.load(open('configs/rsi_validation_spec.json')))"

# 4. Verify checkpoint loads
python -c "
import torch
ckpt = torch.load('checkpoints/final_step_1000.pt', map_location='cpu')
print('Keys:', ckpt.keys())
print('Model config:', ckpt.get('config', {}).get('model', {}))
"
```

### During Execution — Observability
```bash
# Watch session file updates (in another terminal)
watch -n 2 'cat experiments/rsi/rsi-*.json | jq .status'

# Watch run directories appear
watch -n 2 'ls -la experiments/runs/ | head -30'
```

### Post-Execution Verification

#### A. Session Status = Completed
```bash
python -m src.research.cli rsi status rsi-<id> --runs-dir experiments/runs
# Expected output:
# RSI session: rsi-<id>
# Status: completed
#   iter 1: winner cand_00X (final_val_loss=Y.YYYY, beats_previous=true)
#   iter 2: winner cand_00Y (final_val_loss=Z.ZZZZ, beats_previous=true)
#   iter 3: winner cand_00Z (final_val_loss=W.WWWW, beats_previous=true)
# Best: iter 3 cand_00Z (final_val_loss=W.WWWW)
```

#### B. Baseline Record Exists & Correct
```bash
cat experiments/rsi/rsi-<id>.json | jq .baseline
# Expected keys: checkpoint_sha256, metric_value (~5.452), val_dataset_hash, compatibility_fingerprint
```

#### C. Weight Lineage Intact (Carry-Forward Evidence)
```bash
# Check iteration 1 winner's run metadata for initialized_from
cat experiments/runs/<iter1_winner_run_id>/metadata.json | jq .initialized_from
# Expected: { "checkpoint": "checkpoints/final_step_1000.pt", "initial_model_state_sha256": "..." }

# Check iteration 2 winner's run metadata for initialized_from pointing to iter 1 winner checkpoint
cat experiments/runs/<iter2_winner_run_id>/metadata.json | jq .initialized_from
# Expected: checkpoint = experiments/runs/<iter1_winner_run_id>/checkpoint.pt
```

#### D. Improvement Verified
```bash
# Extract metric progression
cat experiments/rsi/rsi-<id>.json | jq '.iterations[] | {iteration: (.winner.candidate_id // "none"), metric: .winner.metric_value, beats: .winner.beats_previous}'

# Baseline metric_value should be ~5.452
# Each iteration winner metric_value should be < previous (strict improvement for final_val_loss)
```

#### E. Budgets Respected
```bash
# Count total candidates generated across all iterations
cat experiments/rsi/rsi-<id>.json | jq '.iterations[] | .candidates | length' | awk '{sum+=$1} END{print "Total candidates:", sum}'
# Should be ≤ 15

# Count total runs executed
cat experiments/rsi/rsi-<id>.json | jq '.iterations[] | [.candidates[] | select(.status=="completed")] | length' | awk '{sum+=$1} END{print "Completed runs:", sum}'
# Should be ≤ 15
```

#### F. No Auto-Promotion
```bash
# Verify no versions were created
ls experiments/versions/  # Should be empty or unchanged from before
```

---

## 5. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| **Checkpoint architecture mismatch** | Medium | High (hard fail on iter 1) | Baseline config MUST match checkpoint exactly (n_layer=4, n_head=4, n_embd=128, block_size=256, vocab=256). Sweep params only vary LR and batch_size — safe. |
| **Validation dataset missing** | Low | High (baseline eval fails) | Verify `data/val.txt` exists pre-flight; baseline eval uses same val_dataset_hash as candidates |
| **Incompatibility gate rejects valid winner** | Low | Medium (session stops) | Fixed in Mark 4.2: baseline val_hash now computed from real val data (not hardcoded). Ensure metric=final_val_loss, direction=minimize in both baseline and spec. |
| **Budget exhaustion before improvement** | Medium | Medium (session ends early) | Conservative budgets (15 candidates, 600s) allow full grid; can extend max_total_time_sec on resume if needed |
| **CPU time limit invocation-scoped** | Medium | Low (resets on resume) | Document: `max_total_time_sec` resets each `rsi run` invocation. For long runs, use single invocation or accept reset. |
| **Checkpoint validator rejects carry-forward** | Low | High (iter n+1 fails) | Validator checks model_config compatibility (schema, seed, arch, dataset hashes). Sweep params exclude arch keys — safe. |
| **Seed drift across iterations** | Low | Low | Seed fixed at session level (42); each candidate gets deterministic derived seed via study_fingerprint |
| **Stale RUNNING records on resume** | Low | Low | `run_study` marks orphan RUNNING as interrupted; preserved artifacts, clean reload |

---

## 6. Expected Timeline (Wall-Clock Estimate)

| Phase | Estimated Time |
|-------|----------------|
| Pre-flight checks | 30s |
| Baseline evaluation (1 run × ~30s) | 30s |
| Iteration 1: 5 LR × 3 BS = 15 candidates (but max_runs=15 across ALL iterations) | ~150–300s |
| Iteration 2: candidates generated from iter 1 winner; runs until budget | ~150–300s |
| Iteration 3: same | ~150–300s |
| **Total** | **~8–12 minutes** |

> Note: `max_total_time_sec=600` is a soft ceiling per invocation. With 3 iterations × up to 15 runs, actual time depends on early termination when budgets exhausted.

---

## 7. Success Criteria (Definition of Done)

1. ✅ `rsi create` succeeds, emits session_id
2. ✅ `rsi run` terminates with `status: "completed"` (not "incomplete", "cancelled", "baseline_failed")
3. ✅ Baseline record present with `metric_value ≈ 5.452`, valid `checkpoint_sha256`, matching `val_dataset_hash`
4. ✅ Exactly 3 iterations executed (or fewer if budget exhausted — document actual count)
5. ✅ Each iteration winner has `beats_previous: true` (strict improvement chain)
6. ✅ `initialized_from` chain intact: baseline checkpoint → iter1 winner checkpoint → iter2 winner checkpoint → iter3 winner checkpoint
7. ✅ Total candidates ≤ 15, total runs ≤ 15 (session-wide budgets enforced)
8. ✅ No versions auto-created in `experiments/versions/`
9. ✅ `rsi status` output matches session file (read-only verification)
10. ✅ Resume test: interrupt `rsi run` (Ctrl-C), re-run same command → continues from persisted state without data loss

---

## 8. Files to Create (Pre-Run)

| File | Purpose |
|------|---------|
| `configs/validation_baseline.json` | Baseline experiment config matching checkpoint architecture |
| `configs/rsi_validation_spec.json` | RSI session specification (params, budgets, metric) |

> No code changes. No commits. No tags. No pushes. Pure execution of existing Mark 4.2 infrastructure.

---

## 9. Post-Validation: Mark 4.4 Considerations

If validation succeeds, natural next steps (NOT part of this plan):

- **Stress test**: Increase `max_iterations` to 5–10, `max_total_time_sec` to 3600+
- **Parameter expansion**: Add `n_layer`, `n_head`, `n_embd` to sweep (requires compatibility fingerprint handling)
- **Metric exploration**: Test `perplexity`, `tokens_per_sec`, `samples_per_sec` as primary metrics
- **GPU validation**: Same spec on CUDA (thread count, memory, speed)
- **Promotion workflow**: Manual `study promotion-propose/approve` for best RSI candidate

---

**End of Mark 4.3 Validation Plan**