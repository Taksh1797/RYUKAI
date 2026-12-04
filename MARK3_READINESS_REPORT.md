# RYUKAI — Mark 3 Readiness Report

**Date:** 2026-12-02
**Commit baseline:** `9ac74ee`
**Tag:** `mark-2-final` (pushed to origin)
**Phase:** 1A — Repository Readiness Assessment (superseded by 1B spec review)
**Status:** ⏸ DRAFT — Spec under adversarial review; awaiting user approval before implementation

---

## Executive Summary

The RYUKAI codebase is **ready for Mark 3 specification**. Phase 1A inspection found no genuine blockers. All three production bugs from Mark 2.1 are fixed and tested. The full 111-test suite passes. Architecture is coherent and Ponytail principles have been consistently applied throughout.

An adversarial architectural review was conducted against 14 failure modes. The original spec draft contained several issues that have been corrected:
- Automatic promotion replaced with **approval-gated** promotion (system recommends, human decides)
- Statistical claims (t-tests, p-values) removed — reports are descriptive-only with INCONCLUSIVE flags
- Ablation targets bounded by verified model capabilities (`tie_word_embeddings` confirmed absent as config option)
- Checkpoint resume reframed as **best-effort** with explicit limitation statement
- Timeline separated from training-convergence semantics
- Roadmap rationalized into six incremental stages (3.1–3.6)

---

## Codebase State

### Version History (last 5 commits)
| SHA | Message | Date |
|-----|---------|------|
| 9ac74ee | fix: update benchmark results for total time and performance metrics | Dec 2 |
| f58cbd7 | fix: complete Mark 2.1 corrective engineering pass | Dec 2 |
| 7d64784 | fix: improve CLI output for final validation results and metrics | Dec 2 |
| e712bc7 | docs: correct README test counts (102→105) and finalize FREEZE_READINESS_REPORT | Dec 2 |
| b3d9d7c | feat: Final Mark 2 freeze cleanup — CLI regression tests, benchmark doc sync | Dec 2 |

Tag `mark-2-final` exists on remote and points to the freeze commit. Main branch is in sync with origin/main.

### Working Tree
```
 M benchmark_results.json        # Pre-existing, unrelated
 M checkpoints/final_step_1.pt   # Pre-existing, unrelated
?? MARK3_READINESS_REPORT.md    # This file
?? MARK3_SPEC.md               # Under revision (corrected per 14-point review)
```
No stray generated files or unintended modifications.

---

## Test Suite Coverage

| Module | File | Tests | Status |
|--------|------|-------|--------|
| Research | test_research.py | 61 | ✅ All passing |
| CLI Regression | test_cli_regression.py | 3 | ✅ All passing |
| Pipeline | test_pipeline.py | 11 | ✅ All passing |
| Regression | test_regression.py | 36 | ✅ All passing |
| **Total** | | **111** | **✅ Green** |

Run time: ~16 seconds

### Key Coverage Areas Verified
- ExperimentRunner end-to-end execution with config validation
- Registry persistence with JSON round-trip integrity
- Evaluator falsy-zero preservation (`is not None` checks)
- Comparator compatibility fingerprint matching
- VersionManager promotion safety chain
- Tokenizer deterministic byte-level encoding/decoding
- Model generation with top-k sampling and NaN guards
- DataLoader edge cases (empty validation sets, zero tokens)

---

## Architecture Map

### Core Training Stack
```
src/model.py      → GPT causal transformer (wte + wpe embeddings, hard-tied lm_head)
src/dataset.py    → TextDataset sliding window, create_dataloader() factory
src/tokenizer.py  → BPETokenizer deterministic byte-level (exactly 256 tokens)
src/train.py      → Trainer class with evaluate(max_batches), train(), save_checkpoint(), load_checkpoint()
src/__init__.py   → Public API exports
```

### Research Layer (Mark 2 Complete)
```
src/research/config.py     → ExperimentConfig with schema validation + compatibility_fingerprint
src/research/runner.py     → ExperimentRunner executes full experiment lifecycle
src/research/evaluator.py  → evaluate_experiment() with falsy-zero-safe metric extraction
src/research/registry.py   → ExperimentRegistry filesystem-backed index with RunRecord
src/research/comparator.py → compare_runs() + format_comparison_table() + compute_differences()
src/research/version_manager.py → VersionManager with safe promote() rollback chain
src/research/cli.py        → 10 subcommands (init, run, list, show, evaluate, compare, promote, versions, config-hash, validate-config)
```

### Data Flow
```
Config → Runner.run() → metadata.json + summary.json + checkpoint.pt
                        ↓
                 Registry.register_run()
                        ↓
                 Evaluator.evaluate_experiment()
                        ↓
                 Comparator.compare_runs()
                        ↓
                 VersionManager.promote()          (manual, never auto)
```

---

## Production Fixes Delivered (Mark 2.1)

| Fix | File | Lines | Test Coverage |
|-----|------|-------|---------------|
| Falsy-zero bug | evaluator.py | 113–118 | 3 tests |
| Promoted version tracking | registry.py | 35 | 2 tests |
| Eval batches wiring | runner.py, train.py | 304, 310, 139–167 | 1 strengthened test |

All fixes use explicit `is not None` checks, maintain atomic writes, preserve backward compatibility.

---

## Verified Model Constraints for Mark 3

The following were inspected in `src/model.py` to bound the ablation framework and prevent fabricated assumptions:

| Feature | Present? | Configurable? | Notes |
|---------|----------|---------------|-------|
| Attention dropout (`attn_dropout`) | ✅ Yes (line 34) | Via `model.dropout` | Shared with MLP dropout |
| MLP dropout (`dropout` in MLP) | ✅ Yes (line 79) | Via `model.dropout` | Cannot be set independently |
| `tie_word_embeddings` | ✅ Exists | ❌ No (hard-coded line 146) | Not a valid ablation target |
| `n_layer` | ✅ Yes | ✅ Yes | Controls transformer block count |
| `block_size` | ✅ Yes | ✅ Yes | Context length |
| `vocab_size` | ✅ Yes | ✅ Yes (must equal 256) | Hard constraint from tokenizer |

**Implication for ablation framework:** Only `model.dropout` and `model.n_layer` are valid independent ablation targets among common parameters. `tie_word_embeddings` must NOT appear in any ablation definition.

---

## Known Limitations (Not Blockers)

### 1. Trainer.train() CLI Path
The standalone `trainer.train()` method does NOT accept `max_batches`. This is **intentional**:
- It belongs to the high-level CLI training API, separate from the research lifecycle
- Research experiments use `ExperimentRunner` which calls `trainer.evaluate(max_batches=...)` directly
- Adding it would require modifying `create_trainer()` signature — unnecessary coupling

**Recommendation:** Document as "by design" in Mark 3 spec.

### 2. Memory Tracking Platform Dependency
`Trainer._get_memory_mb()` tries Linux `/proc`, macOS `resource`, Windows `psutil`, falls back to 0.

**Risk:** Low — graceful degradation, non-critical metric.

### 3. Empty Validation Loader Warning
`dataset.py:62` emits UserWarning when validation set yields 0 samples. Behavior is correct (returns inf), but warning noise may clutter logs during automated testing.

**Risk:** None — already handled by 3 regression tests.

### 4. Checkpoint Resume Non-Determinism
`load_checkpoint()` does not restore random seeds or external RNG state. Exact replication after resume requires re-seeding with the same seed value.

**Mitigation:** Document explicitly; tag resumed runs with `resume_of`. Resume requires explicit `--resume <run_id>` flag — no force-resume override exists because the compatibility fingerprint is a hard constraint.

---

## Blocker Analysis

| Item | Status | Notes |
|------|--------|-------|
| Missing core infrastructure | ✅ Resolved | Full training loop present |
| Incomplete experiment lifecycle | ✅ Resolved | Config → Run → Evaluate → Registry → Compare → Version all implemented |
| Test-solid foundation | ✅ Verified | 111 tests green across 4 modules, 3 production bugs fixed |
| Git hygiene | ✅ Verified | Clean commit history, proper tagging (`mark-2-final` at `f58cbd7`; current HEAD at `9ac74ee`) |
| Test coverage adequate | ✅ Verified | 111 tests across 4 modules covering research module, CLI regression, pipeline, and general regression paths |
| Model ablation feasibility | ✅ Verified | Real capabilities mapped; fabricated targets identified and excluded |
| Promotion safety chain | ✅ Verified | Full rollback chain exists; approval gate added conceptually in spec |

**No blockers identified.**

---

## Recommendations for Mark 3 Design

1. **Leverage existing ExperimentRunner** as the execution backbone — do not rebuild the training loop
2. **Extend `ExperimentConfig`** rather than create parallel config classes
3. **Add new research capability modules** under `src/research/` following existing patterns (single responsibility, explicit None checks, atomic writes)
4. **Test-driven development mandatory** per Ponytail protocol — every new capability needs failing-then-passing test cycle
5. **Maintain falsy-zero discipline** established in Mark 2.1 — explicit `is not None` everywhere metrics are extracted
6. **Preserve CLI backward compatibility** — new commands should coexist with existing 10 subcommands
7. **Never auto-promote** — the recommendation API must return a ranked list without calling `VersionManager.promote()`
8. **Respect empirical model constraints** — do not invent ablation targets that don't exist in the codebase

---

## Conclusion

The RYUKAI codebase satisfies all readiness criteria. The Mark 2 foundation is solid, well-tested, and free of critical defects. The architecture supports extension without modification of existing code paths. Corrected specifications are documented in `MARK3_SPEC.md` with 14-point adversarial review completed.

**Phase 1A Status:** ✅ COMPLETE
**Phase 1B Spec Review:** ✅ COMPLETE
**Next Step:** Await user approval of `MARK3_SPEC.md` before any implementation begins.

---

*Report updated: 2026-12-02*
*Base commit: 9ac74ee*
*Tests: 111 passed, 0 failed*
