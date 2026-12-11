# Phase 3.6.2 — Real-Question Retrieval Validation Report

**Date:** 2026-12-11 · **Mark 5.15 KB** · **Mode:** read-only (no retrieval tuning, no ranking/chunk/OCR/registry changes, no commits)
**Companion artifacts (all in `phase3_6_2/`):** `QUESTION_SET.json` / `.md` (Phase 1), `phase2_retrieval.py` → `PHASE3_6_2_RETRIEVAL_RESULTS.json` (Phase 2 raw), `phase3_4_judgment.py` → `PHASE3_6_2_RESULTS.json` (Phases 3–4), `_phase6_integrity_rerun.json` (Phase 6).

---

## 1. Methodology

- **Question set (Phase 1):** 34 grounded questions — 30 answerable + 4 unanswerable (corpus gaps), 0 unverified. Every answerable ground truth (expected source, expected pages, verbatim evidence excerpt) was independently verified against the integrated docstore page text before retrieval ran. No synthetic ground truth, no fabricated citations.
- **Retrieval (Phase 2):** unchanged production path `src.study_assistant.NoteStore.search(query)` over the full 6,707-entry index (6,638 doc chunks + 69 personal notes; 1,961 of the 6,638 are the four CT601-N sources). Top-K=5, TF-IDF informative-term threshold 0.1, per-document cap 2. Ground truth was **not** passed to the retrieval code. Each question produced up to 5 rows (12 questions returned 2–4 rows under threshold); raw rankings plus mechanical expected-source/page flags recorded; index SHA verified unchanged by the run.
- **Classification + metrics (Phases 3–4):** each row's passage was judged for support **independently** against the question it was asked (snippet, plus stored full note content where the snippet was truncated — e.g. q14 r5 057 p69 Waltz chunk verified via `NoteStore.get()`). **A correct source ID with an irrelevant passage does not count as a successful retrieval.** Judgment is deterministic and re-runnable: `phase3_4_judgment.py` applies the recorded per-row judgments to the untouched raw JSON and regenerates all metrics.

Classes (answerable questions):
- **A** — complete expected-source evidence (all expected pages, single-page question) in top-5.
- **B** — partial evidence: correct expected-source page(s) retrieved but incomplete (multi-page or multi-source questions).
- **C** — no correct evidence in top-5 (irrelevant or off-scope passages only, including relevant passages from *wrong* sources).
- **D** — unanswerable question, no supporting passage surfaced (correct honest abstention available).
- **E** — unanswerable question, but out-of-scope material from other corpus docs surfaced (false positive).

## 2. Results

### 2.1 Class distribution

| Class | Count | Questions |
|---|---|---|
| A | 5 | q01, q04, q05, q11, q14 |
| B | 2 | q25, q34 |
| C | 23 | all remaining answerable |
| D | 1 | q32 |
| E | 3 | q29, q30, q31 |

### 2.2 Retrieval metrics (denominators explicit)

Scored set = 30 answerable; 4 unanswerable tracked separately. P@5 denominator = **133 slots actually returned** (12 questions returned <5 rows under threshold — P@5 over a fixed 150-slot assumption would overstate coverage of the absent slots). Recall denominator = 60 expected (source, page) pairs.

| Metric | Value | Num/Den | Note |
|---|---|---|---|
| Hit@1 | 0.0333 | 1/30 | only q01 (057 p2, verbatim ISBN, sc=163.79) |
| Hit@3 | 0.1667 | 5/30 | |
| Hit@5 | 0.2333 | 7/30 | 7 = questions with ≥1 correct-evidence row (A∪B) |
| P@5 | 0.0602 | 8/133 | correct-evidence rows / slots returned |
| MRR | 0.1094 | raw 3.2833/30 | |
| Recall@5 | 0.1333 | 8/60 | expected pairs retrieved with supporting passage |
| Page attribution | 0.6667 | 8/12 | among rows whose source *is* an expected source: fraction on an expected page |
| Evidence support, any source | 0.30 | 9/30 | a supporting passage exists in top-5 regardless of source (7 + q07r2, q10r4, both other-document) |
| Evidence support, expected source | 0.2333 | 7/30 | |
| Unanswerable FP rate | 0.75 | 3/4 | q29/q30/q31 = E |
| Unanswerable correct-outcome rate | 0.25 | 1/4 | q32 = D |

### 2.3 Source coverage (questions where the source was expected, answerable only)

| Source | Expected in | Relevantly retrieved in | Rate |
|---|---|---|---|
| 057 (Rich & Knight, 123 pp) | 21 | 3 (q01, q11, q14) | 14.3% |
| 046 (KSV 602 exam papers, 13 pp) | 7 | 2 (q05, q25) | 28.6% |
| 047 (mid-sem 2015, 1 p) | 4 | 1 (q05) | 25.0% |
| 052 (CT601-N Apr 2022, 2 pp) | 4 | 1 (q04) | 25.0% |

### 2.4 Category breakdown

| Category | A | B | C | D | E |
|---|---|---|---|---|---|
| direct_factual (5) | 3 | | 2 | | |
| definition_terminology (5) | | | 5 | | |
| conceptual_explanation (5) | 2 | | 3 | | |
| comparison (3) | | 1 | 2 | | |
| cross_source (4) | | | 4 | | |
| algorithm_procedure (4) | | | 4 | | |
| multi_page_evidence (4) | | 1 | 3 | | |
| unanswerable_corpus_gap (4) | | | | 1 | 3 |

### 2.5 Citation / provenance accuracy

- 12 expected-source rows appeared in top-5; **8 on an expected page and all 8 of those were judged to actually support the question** (page-correct ⇒ passage-correct, no fabricated-citation case). The 4 expected-source rows on the *wrong* page (e.g. q14r2 057 p103, q25r2 057 p8, q05r4 046 p1, q09r4 057 p68-area) were all irrelevant.
- No retrieved passage was presented as evidence for content it does not contain. The two "irrelevant own-source" rows are the failure mode to watch: a consumer that trusts the source label alone would over-attribute.

## 3. Failure analysis (5 findings)

**F1 — Systemic ranking: pre-existing topic/unit notes from other corpus documents systematically outrank the 1,961 integrated CT601-N chunks in top-5.**
Evidence: 23 of 30 answerable questions are Class C; only 1 question (q01) has an approved source at rank 1. Expected-vs-actual examples: q07 "local maximum in hill climbing" (expected 057 p54) → ranks 1–2 are other-document notes that literally contain the term "Local Maximum" (ch-9601789d p22/p23); q22/q23 A*/alpha-beta (expected 057 p66/p106-107) → generic other-document search notes. Root-cause hypothesis: pre-existing study notes use the exact query vocabulary (definitions, unit summaries), so they win TF-IDF; the clean-print book chunks are sparse OCR text that only tie at mid-scores, and per-document cap 2 limits how many book chunks can even enter a list. Justified targeted fix (future, not this phase): provenance-aware re-ranking or a scoped in-source retrieval mode. **Not a rewrite; the ranking pipeline is otherwise intact.**

**F2 — Threshold + per-document cap suppresses expected-source evidence that exists.**
Evidence: 12 of 30 answerable questions returned fewer than 5 rows (q03: 2 rows, q22/q24: 3, q02/q07/q10/q12/q13/q16/q18/q21: 4). P@5 therefore has denominator 133, not 150. In q24 the expected 057 p113 is absent entirely while only 3 rows cleared threshold. Root cause: TF-IDF 0.1 threshold + `_cap_documents` drop weak-but-relevant chunks. This is a parameterization issue (threshold/cap/K), out of scope for this read-only phase; flagged for any future tuning decision with before/after numbers.

**F3 — Cross-source questions are uniformly Class C (4/4: q17–q20).**
Expected vs actual: q17 (047 p1 + 057 p49), q18 (047 p1 + 046 p9/13, "Cut/FAIL"), q19 (052 p2 + 046 p4), q20 (046 water-jug) — none of the six expected (source,page) pairs retrieved; q18's top-4 are all other-document Prolog notes about cuts that topically match but are not "our exam papers." Root cause: query phrasing names documents ("our mid-sem paper", "the 2016-2019 exam papers") that carry no TF-IDF terms matching the stored exam-paper text, so off-scope topical notes win. Justified targeted fix: a document-scope qualifier in the query (or a scoped sub-search) for multi-source questions — again a future decision, not proposed here.

**F4 — Unanswerable behavior: 3/4 false positives where out-of-scope material exists.**
q29 (PEAS), q30 (agent types), q31 (Wumpus): pre-existing notes from other corpus docs contain real material on exactly these topics, so they surface and *do* answer the question — but the answer is out of the CT601-N scope, making it a Class E false positive for this corpus (3/4 FP rate). q32 (backpropagation) is genuinely absent corpus-wide (0 of 57 corpus doc files); all surfaced ANN notes were off-topic → Class D, the correct honest-abstention outcome. Interpretation: the retrieval mechanism correctly reflects *evidence availability* — when the corpus has nothing, it doesn't fabricate (q32, and q33's 057 p38 absence); the FP rate measures out-of-scope corpus material, not a defect.

**F5 — OCR header damage on 046 degrades multi-page exam questions (q25, q28).**
q25 "which exam years are covered" (expected 046 p1,4,6,8,12,13) → only p1 surfaced (rank 4, "KSV EXAMINATION APRIL 2019"), giving B instead of A; p12/p13 year headers are partly unreadable in the OCR, so those pages carry weak retrievable signals. q28 (046 p6/9/10/12) → no expected row at all; other-document local-maxima notes filled the list. This is a corpus-quality limitation, not a retrieval defect; re-OCR of 046's damaged pages is a future corpus-maintenance decision (forbidden in this phase).

Taxonomy mapping of all 34: F1-driven C = q06,q07,q08,q09,q10,q12,q13,q15,q16,q21,q26,q27,q33 (13); F2/F1 combined C = q02,q03 (2); F3 = q17,q18,q19,q20 (4); F5 = q25(B), q28(C) (2); clean A = q01,q04,q05,q11,q14 (5); q34(B, 046 multi-page, 2 of 3 pages with verbatim text) (1); D/E = q32/q29,q30,q31 (4).

## 4. Integrity verification (Phase 6)

- Phase 0 baseline (pre-run): `ok: true`, note-store index SHA `048baf59d3307e8e29b5f90d87340a643283c974cc5c72bcc535912639d3099f`; all 4 docstore files well-formed (page counts, populated lists).
- Phase 2 run recorded `index_sha_before == index_sha_after == 048baf59…` (`read_only: true` in the JSON header).
- Phase 6 re-run (`_phase6_integrity_rerun.json`): `ok: true`, `index_sha_matches_baseline: true`, 6,707 entries, 1,961 CT601-N chunks, no duplicate ids, OCR manifest char counts match docstore for all 4 sources.
- `python -I -m pytest tests/test_mark5_15_integration.py -q` → **26 passed** (0.24 s).
- No unexpected mutation occurred. No git commit/push/tag was made. No store data was written by any evaluation step.

## 5. Reproduction

```
python -I evaluations/mark5_15_kb/phase3_6_2/phase0_integrity.py      # baseline + post-check
python -I evaluations/mark5_15_kb/phase3_6_2/phase2_retrieval.py      # raw retrieval (read-only)
python -I evaluations/mark5_15_kb/phase3_6_2/phase3_4_judgment.py     # classification + metrics
python -I -m pytest tests/test_mark5_15_integration.py -q            # integration tests
```

## 6. Limitations

- Single evaluator judgment pass (recorded per-row in `phase3_4_judgment.py`; re-runnable but no inter-annotator agreement).
- 34-question sample; TF-IDF path only (no embedding-based retrieval exists in this system to compare against).
- Unanswerable set deliberately targets topics present in *other* corpus docs (q29–q31) to measure out-of-scope leakage; FP rate is a scope metric, not a general "abstention" rate.
- P@5 denominator is slots actually returned (133); questions with <5 rows are penalized by absence of rows, which is the honest accounting.

## 7. Verdict

**CONDITIONAL.**

The validation itself completed cleanly: reproducible, read-only, integrity-verified, honest metrics. But retrieval quality over the integrated CT601-N corpus is weak — 77% of answerable questions (Class C) returned no correct approved-source evidence, Hit@5 = 23.3%, Recall@5 = 13.3%. The mechanism (threshold, cap, provenance fields, evidence availability) works; the failure is *ranking against the wider pre-existing corpus*, concentrated in F1/F2/F3. Conditional on a future, deliberately-scoped decision (provenance-aware re-ranking, scoped sub-search, or re-OCR of damaged 046 pages) with these numbers as the baseline. No rewrite is proposed, and per phase rules this evaluation stops here.

**Recommended next action (Phase 3.7 decision, not started):** evaluate a provenance/scope-aware retrieval mode against this baseline before any tuning; keep the raw-results JSON as the regression fixture.
