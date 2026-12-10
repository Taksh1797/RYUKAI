# Mark 5.10 Phase 6 — Targeted Improvement Decision (TDD gate)

**Decision: validation-only milestone. No retrieval-code change.**

## Evidence (from `failures.md`, unmodified `NoteStore.search`)

| metric | value | reading |
|--------|-------|---------|
| Hit@5 (answerable) | 1.0 (97/97) | no answerable query loses its relevant note from top-5 |
| MRR | 0.9742 | only 5 rank-2 near-misses (sibling notes, dense topic clusters) |
| answerable no-result | 0.0 | retrieval never goes silent on an in-corpus question |
| cross-subject top-1 confusion | 0.0 | subject purity holds without any subject-filtering feature |
| unanswerable FP | 0.84 (21/25) | the only degraded metric |

## Why the candidate fixes were rejected

1. **Raise `RETRIEVAL_THRESHOLD` (0.1 → higher) to cut unanswerable FPs.**
   - 16 of the 21 FPs are *missing-source-info*: the corpus simply has no
     matching note. No threshold value turns those into "no result"
     without also starting to reject thin but legitimate real-user
     queries at other corpus sizes — the spec forbids fixing these via
     retrieval, and a TDD regression test for "threshold = X" would
     encode a corpus-size-dependent constant (overfitting the synthetic
     set, explicitly discouraged).
   - 5 of the 21 are vague conversational follow-ups ("Tell me more.",
     "What do you mean?"). Those are router-stage: the router's Unknown
     patterns run *before* notes are consulted. The right test of
     whether the user-facing path answers them with notes is Phase 7,
     not a retrieval change.
   - Raising the threshold would change shipped behavior covered by the
     Mark 5.8 (38 tests) and Mark 5.9 (10 tests + eval dataset)
     suites, which pin the current keyword-overlap semantics. No
     reproducible evidence of a real-user benefit justifies that;
     "negligible metric improvement" threshold per the spec is not met
     for the answerable set (already ~1.0).
2. **Fix the 5 rank-2 near-misses (term weighting / sibling-note
   tie-break).** Would need query expansion or embeddings — both out of
   scope ("no embeddings or vector databases"), and the gain is
   MRR 0.974 → ~1.0 on a synthetic set. Negligible; skipped.
3. **Add a subject-filtering feature.** Explicitly forbidden
   ("do not introduce a subject-filtering feature solely for
   benchmarking").

## What a real improvement would need (recorded, not done)

- Reproducible evidence on a *real* note-store size (not N=74 synthetic)
  that a chosen threshold separates "on-topic" from "off-topic" without
  a failing regression test on the Mark 5.9 eval dataset, then a TDD
  cycle: failing test → smallest threshold change → re-run 5.8/5.9 +
  this eval. Deferred; out of this milestone's scope.

## Artifacts

- No `src/` changes in this milestone (git status: only
  `evaluations/mark5_10_semester6/` untracked).
- Final eval written to `results.json` (same unmodified path as the
  baseline, so final == baseline by construction; `baseline_results.json`
  is not overwritten).
