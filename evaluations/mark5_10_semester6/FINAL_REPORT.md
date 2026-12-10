# Mark 5.10 — Semester VI Real-World Retrieval Validation: Final Report

Scope: validation-only milestone. All numbers below are from executed
artifacts in `evaluations/mark5_10_semester6/` and the repo test suite.
No application code (`src/`) was modified. No commits, pushes or tags
were created.

## 1. Architecture findings (Phase 1 audit → `AUDIT.md`)

- Chat path: validation caps → `Router.route()` (4-stage priority:
  arithmetic regex → 17 unknown patterns → 98-entry Knowledge Base with
  **bidirectional** substring matching → Generation) → on GENERATION only,
  `NoteStore.search()` (TF-IDF-lite: tokenization `re.findall(r'\w+',…)`
  minus ~50 stopwords, `idf=(N/df)**0.5`, threshold 0.1, top-5 stable
  sort, no-threshold substring fallback when all tokens drop).
- Generation stage never runs a model: the answer is the literal
  `"I do not know"`; if notes match, the top note becomes the answer and
  attribution flips to `source="Study Notes"`, `route="study_notes"`.
- `RETRIEVAL_THRESHOLD=0.1` is a near no-op at N=74 (any single
  content-word hit scores ≥ ~1.0); the substring fallback has no
  threshold at all.
- Pre-existing caveat: KB hits answer from Mark 5.5 generic facts
  without consulting notes (AUDIT.md §1 step 9).

## 2. Subject coverage

All 7 required Semester VI subjects, no substitution:
CT601-N Artificial Intelligence (ct601), CE602-N Python Programming
(ce602), CE603-N Cryptography & Network Security (ce603), CT604E-N
Machine Learning (ct604), CT605A-N Soft Computing (ct605a), CT606-N
Project I (ct606), CT607-N Seminar (ct607).

## 3. Dataset size and distribution (`corpus.json`)

- **74 synthetic notes**: ct601 12, ce602 12, ce603 12, ct604 12,
  ct605a 12, ct606 7, ct607 7 (≥8 Project I and ≥8 Seminar queries met
  via 11 queries each; notes minimums per subject per spec).
- **122 queries (q-001…q-122)**: per-subject ct601 22, ce602 20, ce603
  21, ct604 19, ct605a 18, ct606 11, ct607 11.
- 11 query styles: direct 30, answer-absent 20,
  similar-terminology-across-subjects 15, procedure 13, paraphrase 11,
  definition 11, comparison 8, insufficient-context 5, short-keyword 4,
  long-descriptive 3, practical 2.

## 4. Answerable / unanswerable counts

- **97 answerable** (non-empty `relevant`), **25 unanswerable** (empty).
  Five-theory subset: 80 / 20.

## 5. Provenance & limitations

- Corpus is **labeled synthetic** — generated for this milestone to
  mirror the Semester VI curriculum; it is not real student notes and is
  presented as such in every report. No real notes or user data were
  read or modified.
- Metrics are properties of this 74-note corpus; they do not transfer to
  larger or real user note stores (see item 19).

## 6. Exact metric definitions & denominators (from `run_eval.py` / `baseline_report.md`)

- **P@5** `p5_mean`: mean over **all 122** queries of
  |top5 ∩ relevant| / 5 (0.0 for unanswerable).
- **R@5** `r5_mean`: mean over **all 122** of |top5 ∩ relevant| /
  |relevant|, 0 if relevant is empty.
- **Hit@5**: fraction of the **97 answerable** with ≥1 relevant in top5.
- **MRR**: mean over the **97 answerable** of 1/rank(first relevant), 0
  if none.
- **unanswerable-FP**: fraction of the **25 unanswerable** returning
  ≥1 result.
- **answerable-no-result**: fraction of the 97 answerable returning 0.
- **cross-subject confusion**: fraction of answerable-with-≥1-result
  (97) whose top-1 note's subject ≠ query subject.

## 7. Baseline per-subject metrics (Phase 4, `baseline_results.json`)

| subject | queries | P@5 | R@5 | Hit@5 | MRR | unans-FP | no-result | x-subject |
|---|---|---|---|---|---|---|---|---|
| ct601 | 22 | 0.1545 | 0.7727 | 1.0 | 0.9706 | 0.6 | 0.0 | 0.0 |
| ce602 | 20 | 0.1600 | 0.7500 | 1.0 | 1.0000 | 1.0 | 0.0 | 0.0 |
| ce603 | 21 | 0.1619 | 0.7619 | 1.0 | 1.0000 | 0.8 | 0.0 | 0.0 |
| ct604 | 19 | 0.1895 | 0.8421 | 1.0 | 0.9375 | 1.0 | 0.0 | 0.0 |
| ct605a | 18 | 0.1778 | 0.8889 | 1.0 | 0.9688 | 1.0 | 0.0 | 0.0 |
| ct606 | 11 | 0.1636 | 0.8182 | 1.0 | 0.9444 | 0.5 | 0.0 | 0.0 |
| ct607 | 11 | 0.1636 | 0.7273 | 1.0 | 1.0000 | 1.0 | 0.0 | 0.0 |

## 8. Baseline vs final overall (micro) metrics

Micro (all queries pooled, `reports.overall_micro`):
P@5 0.1672 · R@5 0.7951 · Hit@5 1.0 · MRR 0.9742 · unans-FP 0.84 ·
no-result 0.0 · x-subject 0.0.
Five-theory combined (100 queries): P@5 0.168 · R@5 0.8 · Hit@5 1.0 ·
MRR 0.975 · unans-FP 0.85 · x-subject 0.0.

**Final == baseline**: `results.json` is content-identical to
`baseline_results.json` (same sha256 prefix `df7f6e62932d4757`) because
Phase 6 made **no `src/` change** — the spec allows a validation-only
milestone. No candidate was promoted.

## 9. Macro averages (mean of the 7 per-subject rows)

P@5 0.1673 · R@5 0.7944 · Hit@5 1.0 · MRR 0.9745 · unans-FP 0.8429 ·
x-subject 0.0. (Macro vs micro differ only by per-subject weighting.)

## 10. Cross-subject findings (Phase 3, `cross_subject.md`)

- Cross-subject top-1 confusion = **0.0** on every subject row, the
  five-theory row, and overall; `cross_subject_pairs` is empty.
- Weaker guarantee stated explicitly: only top-1 is subject-checked
  (positions 2–5 unchecked); the 21 unanswerable FPs are measured under
  unans-FP, not under the cross-subject metric.
- No subject-filtering feature was added or used.

## 11. Unanswerable false-positive rate

- **0.84 (21/25)** overall; five-theory 0.85. Breakdown: **16
  insufficient-info / out-of-domain** (no corpus note can be right —
  unfixable by retrieval without inventing content) + **5 vague
  conversational follow-ups** (q-034, q-105–q-108 — router-stage
  candidates; Phase 7 shows the 17 Unknown patterns catch none of
  them). Root cause: `RETRIEVAL_THRESHOLD=0.1` near no-op at N=74.
- The 4 that **do** abstain correctly: q-093, q-109, q-110, q-113.

## 12. Failure categories with examples (Phase 5, `failures.md`)

- **Ranking (5 records)**: q-004, q-065, q-082, q-102, q-117 — relevant
  note at rank 2 behind an in-subject sibling (e.g. q-117 backprop
  query: ct604-08 intro-MLP outranks ct604-09 backprop). Never leaves
  top-5; source of the MRR 0.9742 dip.
- **Unanswerable FP (21 records)**: e.g. q-018 "world record in chess"
  → ct601-08; q-033 Rust compile → ce602-09; q-106 "Tell me more." →
  ct601-01.
- **Cross-subject**: 0. **Answerable no-result**: 0.

## 13. Changes made & exact files

- `src/`: **unchanged** (validation-only decision, `improvements.md`).
- New evaluation artifacts (all under `evaluations/mark5_10_semester6/`):
  `AUDIT.md`, `corpus.json`, `run_eval.py`, `baseline_results.json`,
  `baseline_report.md`, `cross_subject.md`, `failures.md`,
  `improvements.md`, `results.json`, `run_router_eval.py`,
  `router_results.json`, `ROUTER.md`.
- New test file: `tests/test_mark5_10_semester6.py` (4 tests).
- One functional edit after Phase 4 baseline: `run_eval.py` corpus-line
  key fix (`results["n_queries"]` instead of `results["queries"]`),
  eval-only, no effect on metrics.

## 14. New test results

`pytest tests/test_mark5_10_semester6.py` → **4 passed in 24.95s**:
no KB/Unknown interception of any of the 122 queries; the 4
out-of-corpus unanswerable queries answer "I do not know"
(source "Unknown", note_id null); attribution honesty
("Study Notes" ⇔ note_id set); handler-path determinism.

## 15. Full-suite result

Fresh run this session: `pytest tests/` → **512 passed, 3 warnings in
136.05s** (exit 0). Includes the 4 new Mark 5.10 router tests plus all
historical suites (5.7.1, 5.8, 5.9, etc.).

## 16. Mark 5.7.1 benchmark

`evaluations/mark5_7_benchmark/run_benchmark.py` re-run this session:
**99/100 (99.0%)** — arithmetic 25/25, supported_knowledge 25/25,
unsupported 20/20, ambiguous 9/10, conversation 10/10,
generation_fallback 10/10. Single failure `ambig_006` ("What is 2 + 2?
Or is it knowledge?"): expected route generation / "I do not know",
actual knowledge / "4" — a **pre-existing** known case (no code changed
this session). clean_output_pct 100, FP rate 1.0%.

## 17. Reproducibility result

Two independent `run_eval.py` runs produced byte-identical
`baseline_results.json` (sha256 prefix `df7f6e62932d4757` both times —
the run_eval search path has no randomness, time or model). The
handler-path tests include an explicit determinism test.

## 18. Router findings (Phase 7, `ROUTER.md` + `router_results.json`)

- Stage distribution over 122 queries: study_notes 118, GENERATION
  (no notes) 4, arithmetic 0, unknown 0, knowledge 0.
- **0 KB intercepts** — AUDIT.md §3's predicted intercepts do not fire on
  this corpus (verified end-to-end, not assumed).
- **0 Unknown-pattern catches**, including the 5 vague follow-ups:
  they reach notes and become FPs — a retrieval property, not a router
  one. No router-priority change made or warranted (constraint honored:
  none without reproducible evidence + regression test; none exists).
- 92/97 answerable queries get the expected note at top-1 through the
  real path; the 5 misses are exactly the Phase-5 rank-2 losses.
- Attribution honest on all 122 rows. HTTP layer not exercised here
  (covered by Mark 5.8's transport tests).

## 19. Remaining limitations

- N=74 synthetic corpus: threshold behavior, IDF costs and FP rates do
  not transfer to real user note stores (spec: do not chase 100% on
  synthetic data; no threshold change made for this reason).
- R@5 0.7951 looks low but is a pure denominator effect (unanswerable
  contribute 0); every answerable query has full top-5 coverage.
- Top-1-only cross-subject check; positions 2–5 unchecked.
- 16 of 21 FPs are missing-info cases that only a real, larger corpus
  (or the router Unknown stage) can resolve; recorded, deferred.
- 5.7.1 `ambig_006` remains a known single failure.

## 20. Git status & unrelated modifications

`git status --short` at end of milestone (after restoring full-suite
side-effect files `benchmark_results.json` and
`checkpoints/final_step_1.pt`):

```
?? evaluations/mark5_10_semester6/
?? tests/test_mark5_10_semester6.py
```

No tracked file modified; no commits, pushes or tags. The pre-existing
dirty files (`benchmark_results.json`, `checkpoints/final_step_1.pt`)
were restored via `git checkout --` and left untouched by this
milestone.
