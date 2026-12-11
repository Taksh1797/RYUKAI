# Phase 3.6.3 — Controlled Retrieval Scope Experiment: Comparison Report

**Status:** evaluation-only. No production, docstore, index, notes, OCR, or registry changes. No git operations.
**Baseline:** Phase 3.6.2 frozen artifacts (all six re-hashed OK — see §Regression).
**Judging:** single evaluator (this run); conventions and unanswerable rulings documented in `judge_modes.py` and embedded in `EXPERIMENT_RESULTS.json`. No inter-annotator pass.

## 1. Experiment parameters (identical across modes)

| Parameter | Value |
|---|---|
| Questions | 34 (30 answerable + 4 unanswerable), verbatim Phase 3.6.2 `QUESTION_SET.json` |
| Top-K | 5 |
| TF-IDF threshold | 0.1 (applied to the production `score_a` in all three modes; Mode B recomputes IDF over its scoped universe before thresholding) |
| Per-document chunk cap | 2 |
| Tokenization / chunking / GENERIC-term stoplist | unchanged from production `NoteStore.search` |
| Corpus | index of 6,707 entries (4,746 personal-note + 1,961 CT601-N chunk entries across 4 approved sources) |

- **Mode A** — production `NoteStore.search(query)` unchanged.
- **Mode B** — same TF-IDF pipeline, candidate universe restricted to the 1,961 chunks of SRC-CT601-046/047/052/057; IDF recomputed over that scoped universe. Only the candidate scope changed.
- **Mode C** — provenance-aware global. Production TF-IDF scores kept visible per row (`score_a`); final rank key = `score_a + W · max_tf_informative` with **W = 0.5**, where `max_tf_informative` = maximum raw TF among the query's informative terms in the chunk. The boost is applied **only** to rows whose `doc_id` is one of the four CT601-N docs (document provenance, not subject relevance), and is content-scaled (zero for chunks that share no informative terms), not a flat bonus. Candidate set = Mode A's (threshold on `score_a`), so C cannot surface anything A didn't.

## 2. Per-mode headline metrics

Definitions and denominators are identical to Phase 3.6.2: Hit@k over the 30 answerable questions; Precision@5 over slots actually returned; Recall@5 over the 60 expected (source, page) pairs; page-attribution over returned rows whose source is an expected source; unanswerables tracked separately.

| Metric | Mode A (global) | Mode B (CT601-N scoped) | Mode C (provenance-aware global) |
|---|---|---|---|
| Slots returned (34 questions) | 150 (ans 133 / una 17) | **108** (ans 98 / una 10) | 150 (ans 133 / una 17) |
| Questions returning <5 rows | 2 / 34 | **26 / 30 answerable** | 2 / 34 |
| Hit@1 | 1/30 (0.0333) | **14/30 (0.4667)** | 1/30 (0.0333) |
| Hit@3 | 5/30 (0.1667) | **23/30 (0.7667)** | 5/30 (0.1667) |
| Hit@5 | 7/30 (0.2333) | **24/30 (0.8000)** | 7/30 (0.2333) |
| Precision@5 | 8/133 (0.0602) | **36/98 (0.3673)** | 8/133 (0.0602) |
| Recall@5 | 8/60 (0.1333) | **32/60 (0.5333)** | 8/60 (0.1333) |
| MRR | 0.1094 (raw 3.2833) | **0.6250** (raw 18.75) | 0.1094 |
| Page attribution | 8/12 (0.6667) | 36/62 (0.5806) | 8/12 (0.6667) |
| Evidence-supported (class A) | 5/30 (0.1667) | **18/30 (0.6000)** | 5/30 |
| Partial (class B) | 2/30 (0.0667) | 6/30 (0.2000) | 2/30 |
| Wrong retrieval (class C) | 23/30 (0.7667) | **6/30 (0.2000)** | 23/30 |
| Unanswerable false positive | 3/4 (q29, q30, q31) | **0/4** | 3/4 |
| Correct abstention | 1/4 (q32) | 4/4 | 1/4 |

**Mode A cross-check:** every Mode A number above reproduces the frozen Phase 3.6.2 baseline exactly (0 row mismatches on re-run; frozen JSON re-hash OK). Mode C is **metric-identical to Mode A**: with W = 0.5 the provenance boost changed the row order on exactly one question (q04, rank 4↔5, both slots wrong) and no question's top-5 membership, so all rates are unchanged. 15 of 150 C rows carried a non-zero `prov_adjust`; none large enough to displace an `other_document` note from the top-5.

### 2.1 Mode B denominator caveat (mandatory)

Mode B returned 108 slots vs 150 in A/C because the shrunken scoped universe (1,961 chunks) plus the 0.1 threshold and per-doc cap of 2 produced **short result lists on 26 of 30 answerable questions** (e.g. q02, q07, q15, q21, q24, q33 returned 2–3 rows). Precision@5 for B is therefore computed over 98 actually-returned answerable slots — an explicit denominator, not a hidden one. A scoped search also **cannot detect relevant material outside its approved source boundary**: its perfect abstention on the 4 unanswerables is a scope artifact (out-of-scope material is never a candidate), not a global abstention capability. Mode B numbers must not be read as what the system would do on a corpus containing the right material outside CT601-N.

## 3. By category (30 answerable questions; Hit@5 counts over questions, P@5 over category slots)

| Category | A Hit@5 | B Hit@5 | C Hit@5 | A P@5 | B P@5 | C P@5 |
|---|---|---|---|---|---|---|
| direct_factual (5) | 3 | 4 | 3 | 0.1429 | 0.2500 | 0.1429 |
| definition_terminology (5) | 0 | 4 | 0 | 0.0000 | 0.3846 | 0.0000 |
| conceptual_explanation (5) | 2 | 4 | 2 | 0.0870 | 0.3333 | 0.0870 |
| comparison (3) | 1 | 1 | 1 | 0.1667 | 0.1818 | 0.1667 |
| cross_source (4) | 0 | 4 | 0 | 0.0000 | 0.5882 | 0.0000 |
| algorithm_procedure (4) | 0 | 4 | 0 | 0.0000 | 0.3846 | 0.0000 |
| multi_page_evidence (4) | 1 | 3 | 1 | 0.0500 | 0.4167 | 0.0500 |

Mode B's gains concentrate exactly where the ground truth lives in the four approved sources: every cross_source and algorithm_procedure question is hit under B, and all of those are class C under A/C (personal notes dominated the global top-5).

## 4. By expected source (a question is counted per expected source it involves)

| Source | A Hit@5 / questions | A pairs covered | B Hit@5 / questions | B pairs covered | C = A |
|---|---|---|---|---|---|
| SRC-CT601-046 | 2/7 | 3/29 | 5/7 | 10/29 | 2/7 |
| SRC-CT601-047 | 1/4 | 1/14 | 4/4 | 7/14 | 1/4 |
| SRC-CT601-052 | 1/4 | 1/12 | 4/4 | 7/12 | 1/4 |
| SRC-CT601-057 | 3/21 | 3/36 | 17/21 | 22/36 | 3/21 |

## 5. Unanswerable questions (all 4, all modes)

| Question | A | B | C |
|---|---|---|---|
| q29 PEAS framework | **E** — PEAS material surfaced from personal notes (other_document p1/p6) | **D** — in-scope rows (057 p62/p51) contain no PEAS passage | **E** — same candidate set as A; PEAS material in rows |
| q30 four agent types | **E** — agent-type notes surfaced | **D** — 057 p90/p89, no supporting passage | **E** |
| q31 Wumpus world | **E** — explicit Wumpus explanations in other docs | **D** — rows are bare in-scope exam stems mentioning Wumpus (046 p11/p13) plus unrelated 057 text; no supporting passage. Ruling: D, with note that the stems are in-scope but non-supporting | **E** |
| q32 backpropagation | **D** — ANN notes without backprop passage | **D** — 057 p27/p104, no backprop content | **D** |

## 6. Per-question mode differences (class letters; B/C correct ranks show coverage)

Full machine-readable table: `EXPERIMENT_RESULTS.json → per_question`. Summary of every question where the modes disagree:

| q | A | B | C | Note |
|---|---|---|---|---|
| q02 | C | C | C | p49 missing in all modes (B only 3 rows) |
| q03 | C | A | C | 052 p1 reaches rank 1 under B only |
| q06 | C | A | C | 057 p53 rank 1 under B |
| q08, q09, q10, q12, q13 | C | A | C | 057 pages rank 1–2 under B |
| q15 | C | C | C | 057 p36 absent in all modes |
| q16 | C | C | C | none of 046 p3/11/13 in any mode; B surfaces nearby wrong pages p5/p7 |
| q17 | C | A | C | B returns 047 p1 (r1–2) + 057 p49 (r3) |
| q18 | C | B | C | B covers 1/3 (047 p1 only) |
| q19 | C | A | C | B covers both (052 p2, 046 p4) |
| q20 | C | B | C | B covers 3/8 expected pages |
| q21 | C | A | C | 057 p108 rank 2 under B |
| q22 | C | A | C | 057 p66 rank 4 under B |
| q23, q24 | C | A | C | B covers both pages for q23 |
| q25 | B | B | B | 2/6 pages in A and B; 1/6 in C |
| q26 | C | B | C | B covers 1/4 |
| q27 | C | B | C | B covers 2/4 |
| q28 | C | C | C | 046 expected pages absent everywhere |
| q33 | C | C | C | 057 p38 absent in all modes |
| q04 | A | A | A | C reorders r4↔r5 (both wrong); no metric effect |
| q01, q05, q11, q14, q34 | — | — | — | same class in all modes |

## 7. Answers to the seven comparative questions

1. **Does subject scoping materially improve retrieval?** Yes, on questions whose ground truth lies in the four approved CT601-N sources: Hit@5 0.2333 → 0.8000, P@5 0.0602 → 0.3673, MRR 0.1094 → 0.6250, Recall@5 0.1333 → 0.5333 (§2). The gain comes from removing 4,746 competing personal-note entries from the candidate set, and it is largest for cross_source and algorithm_procedure categories (§3).

2. **Does provenance-aware global retrieval outperform plain global?** No. At W = 0.5, content-scaled, CT601-N-gated, Mode C produced zero metric change vs Mode A — one question's slot order changed (q04, both slots wrong) and all rates are identical (§2). The TF-IDF mass of the larger personal-note corpus overwhelms a 0.5-weighted TF boost, and the per-doc cap of 2 limits how many provenance-boosted rows can reach the top-5. A flat bonus was deliberately not used; a content-scaled boost at this weight is mathematically inert against these corpus proportions. Mode C is *supported* (implementable from existing doc metadata, no invented scope), but *ineffective* in this regime.

3. **Does either reduce irrelevant cross-corpus results?** Mode B, yes: irrelevant (non-expected-source) rows among returned slots drop from 121/133 in A to 32/98 in B (44% → 33% of slots on expected sources; correct-row share 6% → 37%). Mode C, no: candidate set and results are Mode A's. The reduction in B is partly a scope side-effect rather than a precision mechanism (§2.1).

4. **Does subject scoping create false confidence by hiding out-of-scope information?** Yes, and this is the experiment's central warning. B's 0/4 unanswerable false positives (§5) are guaranteed by construction: the scope boundary makes out-of-scope material invisible, so B's "correct abstentions" cannot be distinguished from "the answer exists elsewhere in the corpus but I am not allowed to look." Concretely: q31's Wumpus answer *does* exist in the corpus (q29/q31 rows of Mode A) and B will silently return nothing; q16/q28/q33 show B returning plausible wrong-page rows *inside* the approved sources (046 p5/p7 vs expected p3/11/13), which is a false-confidence failure of the worse kind — confident-looking, wrong evidence. A scoped search must be presented with its boundary, never as universal abstention.

5. **Damage to personal notes and unrelated documents?** Under B, all 4,746 personal-note entries are excluded from the retrieval universe for these queries: any question whose answer lives only in personal notes (the q29/q30/q31 gap material, and any user's own notes) returns nothing. Nothing is damaged or written — the exclusion is in-memory and evaluation-only — but a production scoped mode would make that class of answer unreachable by design. Under C, personal notes remain fully available and dominate the top-5 exactly as in A; C changes nothing for them.

6. **Which mode is simplest and most maintainable?** Mode B, by a wide margin: a candidate-list filter plus IDF re-scoping, no new scoring terms. Mode A is the status quo. Mode C adds a per-row boost computation, a per-row dual-score record (`score_a`, `prov_adjust`), and a provenance gate — measurable complexity for zero metric benefit at W = 0.5, and its value would require sweeping W and re-validating per question, which is retrieval tuning the experiment is not meant to do.

7. **Is a production change justified?** No production change is justified from this experiment. B's numbers are conditional on a source boundary being supplied per query (a product feature, e.g. "course-only" search, not a retrieval fix); adopting scoping unconditionally would destroy personal-note retrieval (Q5) and hide out-of-scope evidence (Q4). C shows that lightweight provenance re-ranking at this weight does not move the production system's results, so there is no cheap win to ship. If a scoped mode is ever built, it must carry the §2.1 boundary caveat and must not be reported as an abstention capability.

## 8. Reproducibility

```
cd D:\Ryukai
python -I evaluations/mark5_15_kb/phase3_6_3/run_experiment.py     # modes A/B/C -> RAW_MODE_RESULTS.json + _review_dump.txt
python -I evaluations/mark5_15_kb/phase3_6_3/judge_modes.py        # judgments + metrics -> EXPERIMENT_RESULTS.json
```

Determinism: fixed question set and frozen NoteStore index (index SHA `048baf59…` before = after; `read_only: True` recorded in the raw JSON); TF-IDF is score-sorted with a deterministic chunk-id tiebreak; no sampling, no network, no LLM calls.

## 9. Regression checks (Phase 4)

- All six frozen Phase 3.6.2 artifacts re-hashed: **OK, unchanged** (`_phase0_frozen_artifact_hashes.json`).
- `git status`: only untracked eval directories (`data/processed/`, `evaluations/mark5_15_kb/`, `knowledge_base/`, `tests/test_mark5_15_integration.py`) — no production, docstore, NoteStore, notes, OCR, or registry modifications; no git commit/push/tag performed.
- `python -I -m pytest tests/test_mark5_15_integration.py -q` → **26 passed**.
- No handwritten-OCR contamination: no OCR was run; Mode B's universe is the four clean printed sources 046/047/052/057 only.
- Same 34-question set in all three modes, identical order and wording (verified from `RAW_MODE_RESULTS.json`).

## 10. Verdict

**PASS** — the experiment executed exactly as specified: three modes, shared parameters, frozen baseline, all integrity checks green. Findings: subject scoping (B) materially improves retrieval on in-scope CT601-N questions at the cost of out-of-scope blind spots; the provenance-aware strategy (C) is implementable but inert at W = 0.5; no production change is justified. This is a scope finding, not a capability claim — see §2.1 and §7.4.
