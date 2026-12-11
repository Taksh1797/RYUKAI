# PHASE 3.6.3 — Controlled Retrieval Scope Experiment (top-level report)

**Scope:** evaluation-only comparison of three retrieval modes on the existing CT601-N evaluation baseline. No production changes, no persistent index/docstore writes, no new OCR or content, no git operations.
**Companion detail:** `evaluations/mark5_15_kb/phase3_6_3/COMPARISON_REPORT.md` (per-category, per-source, per-question, and unanswerable analyses).
**Machine-readable results:** `evaluations/mark5_15_kb/phase3_6_3/EXPERIMENT_RESULTS.json` (judgments, metrics, per-question table, embedded unanswerable rulings).

## Verdict: **PASS**

All three modes ran with identical parameters on the frozen 34-question set; every Phase 4 regression check is green (frozen 3.6.2 artifacts re-hashed OK, 26/26 integration tests passed, read-only index confirmed). The experiment produced its findings as specified: scoped retrieval (B) materially improves in-scope CT601-N retrieval; the provenance-aware global strategy (C) is implementable from existing metadata but metric-inert at W = 0.5; no production change is justified from these results.

## 1. Modes and exact parameters

| | Mode A | Mode B | Mode C |
|---|---|---|---|
| Definition | production `NoteStore.search(query)`, unchanged | same TF-IDF pipeline, candidates restricted to the 1,961 chunks of SRC-CT601-046/047/052/057; IDF recomputed over the scoped universe | production TF-IDF kept visible (`score_a`); final rank key `score_a + 0.5 · max_tf_informative`; boost applied only to the four CT601-N docs, content-scaled (no flat bonus); candidate set = Mode A's |
| Universe | 6,707 entries | 1,961 chunks | 6,707 entries |
| Top-K / threshold / per-doc cap | 5 / 0.1 / 2 | 5 / 0.1 / 2 | 5 / 0.1 / 2 |

- `max_tf_informative` = maximum raw TF among the query's informative terms (query tokens minus the GENERIC stoplist) in the chunk; `prov_adjust = 0.5 · max_tf_informative`, zero for chunks sharing no informative terms, zero for non-CT601-N docs. Rationale: a flat bonus would rank provenance over content; a TF-scaled boost makes the provenance interaction measurable, content-grounded, and monotone in overlap — the mathematically simplest rule that "distinguishes document provenance from subject relevance" without inventing a scope.
- Mode B implements "only change candidate scope": tokenization, chunking, thresholds, and ranking weights are untouched; the IDF base is necessarily recomputed over the scoped candidate set (a consequence of the restricted universe, documented in `run_experiment.py`).

## 2. Headline results (30 answerable + 4 unanswerable; definitions identical to Phase 3.6.2)

| Metric | A | B | C |
|---|---|---|---|
| Slots returned (34 q) | 150 | 108 | 150 |
| Hit@1 / Hit@3 / Hit@5 | 1 / 5 / 7 of 30 | **14 / 23 / 24 of 30** | 1 / 5 / 7 of 30 |
| Precision@5 | 8/133 (0.0602) | **36/98 (0.3673)** | 8/133 (0.0602) |
| Recall@5 | 8/60 (0.1333) | **32/60 (0.5333)** | 8/60 (0.1333) |
| MRR | 0.1094 | **0.6250** | 0.1094 |
| Page attribution | 8/12 | 36/62 | 8/12 |
| Evidence-supported / partial / wrong | 5 / 2 / 23 of 30 | **18 / 6 / 6 of 30** | 5 / 2 / 23 of 30 |
| Unanswerable FP / correct abstention | 3/4 / 1/4 | **0/4 / 4/4** | 3/4 / 1/4 |

- **Mode A** reproduces the frozen Phase 3.6.2 baseline exactly (0 row mismatches; frozen JSON re-hash OK) — the reproducibility gate.
- **Mode C** is metric-identical to Mode A: at W = 0.5 the boost changed top-5 membership on zero questions (one rank swap on q04, both slots wrong). Mode C is *supported* (existing doc metadata, no invented scope) but *ineffective* at this weight; it is not declared unsupported.
- **Mode B caveat (required):** B returned <5 rows on 26 of 30 answerable questions (short lists under the shrunken universe); P@5's 98-slot denominator is shown explicitly, not padded. A scoped search cannot detect relevant material outside its approved source boundary — B's 4/4 correct abstentions are a scope artifact, not a universal global abstention capability. B also hides the corpus's Wumpus/PEAS/agent-type answers (present in personal notes) and can return confident-looking wrong in-scope pages (q16: 046 p5/p7 vs expected p3/11/13).

Full breakdowns — by category, by expected source, all four unanswerables, and per-question mode differences — are in the comparison report §3–§6 and in `EXPERIMENT_RESULTS.json`.

## 3. Comparative questions (answers in full with evidence in comparison report §7)

1. Does scoping materially improve retrieval? **Yes, for in-scope CT601-N questions** (Hit@5 0.2333 → 0.8000; MRR 0.1094 → 0.6250), concentrated in cross_source and algorithm_procedure categories.
2. Does provenance-aware outperform global? **No** — C is metric-identical to A at W = 0.5.
3. Does either reduce irrelevant cross-corpus results? **B, yes** (correct-row share 6% → 37%); C, no.
4. Does scoping create false confidence? **Yes** — out-of-scope blind spots plus in-scope wrong-page confidence (q16, q28, q33).
5. Damage to personal notes / unrelated docs? **B excludes all 4,746 personal-note entries by construction** (answer-unreachable for that class of question); C/A unaffected.
6. Simplest/most maintainable? **B** (candidate filter + IDF re-scoping; no new scoring terms).
7. Production change justified? **No** — B is a conditional, boundary-carrying feature, not a fix; C shows no cheap win; adopting scoping unconditionally would destroy personal-note retrieval. No mode is recommended on Hit@5 alone.

## 4. Reproduction

```
cd D:\Ryukai
python -I evaluations/mark5_15_kb/phase3_6_3/run_experiment.py   # raw retrieval for A/B/C
python -I evaluations/mark5_15_kb/phase3_6_3/judge_modes.py      # judgments + metrics -> EXPERIMENT_RESULTS.json
```

- Exact parameters: Top-K = 5, threshold = 0.1, per-document cap = 2, Mode B scoped universe = 1,961 chunks (046: 255, 047: 13, 052: 59, 057: 1,634), Mode C W = 0.5.
- Deterministic: fixed question set, frozen index (SHA `048baf59…` unchanged, recorded read-only in `RAW_MODE_RESULTS.json`), score-sorted ties broken by chunk id, no sampling/LLM/network.
- Judging was a single evaluator; rulings and justifications are embedded in `EXPERIMENT_RESULTS.json` under `judgment`.

## 5. Phase 4 regression checks (all green)

- Six frozen Phase 3.6.2 artifacts re-hashed vs `_phase0_frozen_artifact_hashes.json`: all OK.
- `git status`: only untracked evaluation directories; no production/docstore/NoteStore/notes/OCR/registry modifications; no commit/push/tag.
- `python -I -m pytest tests/test_mark5_15_integration.py -q`: **26 passed**.
- Same 34-question set, wording, and ground truth across modes (verified from raw JSON); no handwritten-OCR source in any mode's universe.

**Stop after the experiment, as directed — Phase 3.7 not started.**
