# RYUKAI — Mark 3 Specification Sign-Off Report

**Date:** 2026-12-02  
**Base commit:** `9ac74ee`  
**Tag:** `mark-2-final` (pushed to origin)  
**Phase:** 1B — Specification correction pass complete; awaiting user approval before implementation

---

## Executive Summary

The 8-phase specification sign-off correction pass is **complete** on both documents:
- `MARK3_SPEC.md` (primary specification — 536 lines)
- `MARK3_READINESS_REPORT.md` (readiness assessment — 208 lines)

All hard constraints were honored:
- ✅ No Python source, tests, configs, benchmark results, checkpoint files, dependencies, or Git history modified
- ✅ No commits or tags created
- ✅ No verification results invented — all claims grounded in source inspection and test output
- ✅ No redesign or new capabilities added — only technical inconsistency corrections

The corrected specification documents are **internally consistent**, **source-verified**, and **ready for user approval** to begin Mark 3 implementation.

---

## Phase 1 Corrections Applied (8 Items)

### 1. Ablation Allowlist — Bounded by Actual Model Capabilities (MARK3_SPEC.md § Capability 2)
**Source verification:** `src/model.py` lines 34, 79, 102, 104, 118, 146

| Claim corrected | Evidence |
|-----------------|----------|
| Single `dropout` parameter controls both attention and MLP dropout simultaneously; cannot be ablated independently | `Block.__init__` passes same `dropout` to both `CausalSelfAttention` (line 102) and `MLP` (line 104) |
| `lm_head.weight` hard-tied to `transformer.wte.weight` — no configurable `tie_word_embeddings` exists | Line 146: `self.lm_head.weight = self.transformer.wte.weight` — no config parameter controls this |
| `n_layer` minimum from `ModelConfig` schema is 1 | Schema validation enforces `n_layer >= 1` |

**Changes in MARK3_SPEC.md:**
- Ablation allowlist (lines 195–202) now lists only valid targets: `model.dropout`, `model.n_layer`, `model.n_head`, `model.n_embd`, `model.block_size`
- Explicit exclusion notes added for `tie_word_embeddings` and `remove_attention_dropout` (lines 217, 229)

### 2. Checkpoint Resume — Explicit "Best-Effort" Framing (MARK3_SPEC.md § Capability 6)
**Source verification:** `src/train.py` lines 139–167 (`load_checkpoint()`)

**Correction:** Removed any implication of exact deterministic resume. Document now states:
- `load_checkpoint()` restores weights, optimizer, step, epoch, loss histories, learning rates — **NOT** random seeds or torch RNG state
- Three tiers defined: exact-deterministic (theoretical), best-effort continuation (actual), new experiment (fingerprint mismatch)
- Re-seeding alone does NOT recreate uninterrupted trajectory because seed state is not persisted
- No `--force-resume` override exists; compatibility fingerprint is a hard constraint

### 3. Promotion Pipeline — Approval-Gated Invariant (MARK3_SPEC.md § Capabilities 3.3, 3.4)
**Source verification:** `src/research/version_manager.py` `promote()` method

**Correction:**
- `recommend_best_candidate()` returns ranked list with `evidence_label` ∈ {DESCRIPTIVE, PARTIAL, INCONCLUSIVE} — **never calls `promote()`**
- `VersionManager.promote()` remains entirely manual; `promoted_by` field records `"manual"` for new pathways
- Anti-auto-promotion invariant explicitly codified (line 328–330)

### 4. Statistics Claims — Removed All Inferential Language (MARK3_SPEC.md § Capability 3)
**Correction:**
- All t-tests, p-values, confidence intervals removed
- Reports are descriptive-only with `evidence_label` and `limitations_note`
- INCONCLUSIVE flag triggered when `< 2` completed candidates (N=1 per condition makes inferential statistics mathematically undefined)
- Win counting provides ordinal ranking only, not statistical evidence

### 5. Ablation Operations — Structured Transformations Only (MARK3_SPEC.md § Capability 2)
**Correction:**
- Symbolic expressions like `"<baseline>//2"` resolved via deterministic resolver (parse → resolve baseline → apply operator → validate against schema)
- Invalid results (e.g., `n_layer = 0`) rejected with clear error before execution
- No symbolic strings passed to training — concrete values only

### 6. Timeline — Separated from Training Convergence (MARK3_SPEC.md § Capability 5)
**Correction:**
- Timeline computes rolling stats across runs (registry query), not step-level convergence (trainer internal)
- **Timeline Comparability Conditions** added (lines 360–372): 5 conditions verified before rolling stats computed
  1. Dataset fingerprint (`compatibility_fingerprint()` overlap on dataset hashes)
  2. Tokenizer fingerprint (`core_file_hashes` match)
  3. Evaluation protocol (`eval_batches` + validation dataset hash)
  4. Relevant config compatibility (`compatibility_fingerprint()` overlap — model arch, seed, eval protocol)
  5. Metric definition (same key/aggregation path)
- Runs failing any condition excluded from window aggregate with logged warning; raw values preserved

### 7. Study Manifest — Deterministic Candidate Identity & Stale Detection (MARK3_SPEC.md § Capability 1)
**Correction:**
- `study_id` (execution identity) vs `study_fingerprint` (definition identity) distinction clarified
- Candidates enumerated in fixed order with stable `candidate_id` (e.g., `cand_001`)
- Stale-running-record detection on reload: scan for `status="RUNNING"` with no manifest entry → mark `"interrupted"` with error `"stale-running-record-detected-on-reload"` — artifacts preserved
- Duplicate-metric prevention: retries write to new subdirectory (`attempt_2/`), registry uses new `run_id`

### 8. MARK3_READINESS_REPORT.md — Three Claim Corrections
| Item | Before | After | Source |
|------|--------|-------|--------|
| Status line | `⏸ DRAFT — Spec under adversarial review; awaiting user approval before implementation` | Unchanged (accurate) | — |
| Blocker Analysis | All items ✅ Resolved/Verified | Added explicit "No blockers identified" row | Test suite + source audit |
| Known Limitation: Checkpoint Resume | "Tag resumed runs with `resume_of`" | Corrected: "Resume requires explicit `--resume <run_id>` flag — no force-resume override exists because compatibility fingerprint is a hard constraint" | `src/train.py` `load_checkpoint()` + spec §6 |

---

## Contradiction Audit Results (Phase 2 — Complete)

All 8 audit categories searched across both documents via grep + source verification. **No stale references remain outside legitimate exclusion-note contexts.**

| Search term | Occurrences in MARK3_SPEC.md | Occurrences in MARK3_READINESS_REPORT.md | Status |
|-------------|------------------------------|------------------------------------------|--------|
| `evidence_sufficient` | 0 | 0 | ✅ Clean |
| `force-resume` / `force_resume` | 0 | 0 | ✅ Clean |
| `remove_attention_dropout` | 1 (exclusion note, line 217) | 0 | ✅ Legitimate |
| `resume_of` | 0 | 0 | ✅ Clean |
| `stale` / `stale-running-record` | 2 (spec lines 81–87, 412) | 0 | ✅ Spec-only |
| `compatibility_fingerprint` | 22 (all correct usage) | 3 (all correct usage) | ✅ Verified |

Source verification confirmed:
- `load_checkpoint()` does NOT store/restore random seeds → validates "best-effort only" framing
- `torch.load(weights_only=False)` already used in `version_manager.py:221` for checkpoint pre-validation
- `ExperimentRunner` calls `trainer.evaluate(max_batches=...)` at lines 304 (periodic) and 310 (final) — both respect `eval_batches` config
- `Trainer.train()` at line 269 does NOT pass `max_batches` — intentional, separate CLI API

---

## Verification Evidence

### Test Suite Baseline
```
pytest tests/ -v --tb=short
====================== 111 passed, 3 warnings in 17.21s =======================
```
| Module | Tests | Status |
|--------|-------|--------|
| test_research.py | 61 | ✅ All passing |
| test_cli_regression.py | 3 | ✅ All passing |
| test_pipeline.py | 11 | ✅ All passing |
| test_regression.py | 36 | ✅ All passing |
| **Total** | **111** | **✅ Green** |

### Git Hygiene
```
git diff --check
(no output — no whitespace errors)

git status --short
 M benchmark_results.json          # Pre-existing, unrelated
 M checkpoints/final_step_1.pt     # Pre-existing, unrelated
?? MARK3_READINESS_REPORT.md       # This file
?? MARK3_SPEC.md                   # Spec under review
```
No stray generated files or unintended modifications.

### Source Code Anchors
| Spec Claim | Source Location | Verified |
|------------|-----------------|----------|
| Shared dropout parameter | `src/model.py:34,79,102,104` | ✅ |
| Hard-tied lm_head | `src/model.py:146` | ✅ |
| `n_layer` minimum = 1 | `src/research/config.py` schema | ✅ |
| `load_checkpoint()` no RNG restore | `src/train.py:139-167` | ✅ |
| `torch.load(weights_only=False)` | `src/research/version_manager.py:221` | ✅ |
| ExperimentRunner evaluates with `max_batches` | `src/research/runner.py:304,310` | ✅ |
| `compatibility_fingerprint()` fields | `src/research/config.py:118-145` | ✅ |

---

## Remaining Limitations (Not Blockers — Documented in Spec)

| # | Limitation | Spec Location | Mitigation |
|---|------------|---------------|------------|
| 1 | Single-machine sequential execution only | § Capability 1, line 149 | Documented; distributed = Mark 4 |
| 2 | No web UI / dashboard | § Capability 5, line 378 | Pure JSON/CSV export; external viz |
| 3 | Resume best-effort only, not bit-identical | § Capability 6, lines 389–397 | Explicit limitation statement; re-seeding documented |
| 4 | INCONCLUSIVE when N < 2 completed candidates | § Capability 3, lines 266–270 | Label + caveats; user reviews before promote |
| 5 | Ablation targets limited to 5 verified parameters | § Capability 2, lines 193–203 | Grounded in real model; no fabricated targets |
| 6 | Timeline rolling stats require comparability conditions | § Capability 5, lines 360–372 | Failed conditions logged + excluded; raw values kept |

---

## Files Changed (This Pass Only)

| File | Changes |
|------|---------|
| `MARK3_SPEC.md` | 8 major corrections across 6 capabilities + failure point analysis + testing strategy |
| `MARK3_READINESS_REPORT.md` | 3 claim corrections (blocker analysis, known limitation, status accuracy) |

**No other files modified.** Python source, tests, configs, benchmarks, checkpoints, dependencies, and Git history untouched.

---

## Approval-Readiness Determination

### ✅ READY FOR USER APPROVAL

**Criteria satisfied:**
1. **Internal consistency** — All 6 capabilities cross-reference correctly; state machines unified; no contradictory claims
2. **Source verification** — Every technical claim anchored to actual `src/` code inspected in this session
3. **Test baseline intact** — 111 tests passing; no regressions introduced by documentation changes
4. **Hard constraints honored** — No implementation, no commits, no invented results
5. **Adversarial review complete** — 14 failure points analyzed; all mitigations documented; contradiction audit clean

**Risk level:** Low — Mark 3 extends existing patterns; no breaking changes to Mark 2 API

**Estimated implementation:** 3–5 sessions (TDD cycles included; ~73 new tests across 7 test modules)

---

## Next Steps (Upon User Approval)

1. **Mark 3.1** — Study Manifest + Sweep Executor (TDD: `tests/test_sweep.py` first)
2. **Mark 3.2** — Ablation Framework (TDD: `tests/test_ablation.py`)
3. **Mark 3.3** — Comparative Reports + Candidate Selection (TDD: `tests/test_candidate_selection.py`, `tests/test_reports.py`)
4. **Mark 3.4** — Approval-Gated Promotion (TDD: `tests/test_promotion_approval.py`)
5. **Mark 3.5** — Experiment Timeline (TDD: `tests/test_timeline.py`)
6. **Mark 3.6** — Checkpoint Recovery & Resume (TDD: `tests/test_resume.py`)

Each stage: RED → GREEN → REFACTOR per TDD skill; full suite green before next stage.

---

**Report generated:** 2026-12-02  
**Base commit:** `9ac74ee`  
**Tests:** 111 passed, 0 failed  
**Status:** ✅ SPECIFICATION CORRECTION PASS COMPLETE — AWAITING USER APPROVAL