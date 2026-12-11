# Phase 3.6.2 — Grounded Question Set (Read-Only Retrieval Validation)

**Companion to:** `QUESTION_SET.json` (machine-readable ground truth)
**Date:** 2026-12-11 · **Status:** all 34 questions independently verified against integrated docstore page text

## Scope

Evaluation set for the four approved clean-print CT601-N sources integrated in Phase 3.6.1:

| Source | doc_id | Pages | Identity |
|---|---|---|---|
| SRC-CT601-046 | doc-9de2dba4242da78e | 13 | KSV B.E. CE-IT 602 exam papers 2016–2019 (+ 2 undated) |
| SRC-CT601-047 | doc-fd9bdd1401a77d94 | 1 | KSV/LDRP B.E. VI mid-sem exam, Feb 2015 |
| SRC-CT601-052 | doc-a1ad598f66c898d0 | 2 | KSV CT601-N April 2022 exam paper |
| SRC-CT601-057 | doc-e141686cdf4e9fe7 | 123 | Rich & Knight, *Artificial Intelligence*, 3rd ed., Tata McGraw-Hill 2009 (ISBN 978-0-07-008770-5) |

## Composition — 34 questions

| Category | Count | IDs |
|---|---|---|
| 1. Direct factual | 5 | q01–q05 |
| 2. Definition / terminology | 5 | q06–q10 |
| 3. Conceptual explanation | 5 | q11–q15 |
| 4. Comparison | 3 | q16, q33, q34 |
| 5. Algorithm / procedure | 4 | q21–q24 |
| 6. Multi-page evidence | 4 | q25–q28 |
| 7. Cross-source (different approved OCR sources) | 4 | q17–q20 |
| 8. Insufficient corpus evidence (unanswerable) | 4 | q29–q32 |
| **Total** | **34** | |

## Ground-truth construction method

- Each answerable question carries: question_id, question, topic/unit, expected source(s), expected PDF page(s), a **verbatim evidence excerpt**, expected answer points, and answerability status.
- All 30 answerable questions were verified against actual integrated page text (`~/.ryukai/docstore/docs/doc-*.json`, list position N = PDF page N+1). Excerpts are quoted as stored (OCR typos preserved, e.g. "macimuen", "ts"→is, "alger#tem").
- Question wording is realistic student phrasing, not copied document text; no answers or source references were invented.
- **0 questions unverified** — nothing was excluded from scored metrics.

## Unanswerable set (expected honest abstention)

| ID | Question | Verification of absence |
|---|---|---|
| q29 | PEAS framework | word-bounded `PEAS`: **0 pages in all 4 approved sources** (present in 4 *other* corpus docs — out of scope; retrieval of those = Class E) |
| q30 | Four agent types | `simple reflex` 0 / `utility-based` 0 / `types of agents` 0 in approved sources |
| q31 | Wumpus world | "Wumpus" appears in 046 **only as bare exam question stems** (p5, p11, p13) with no world description; 047/052/057: 0 pages. 3 other docs have material (out of scope) |
| q32 | Backpropagation | `backprop`: **0 pages in approved sources and 0 of all 57 corpus doc files** — genuine coverage gap |

Note for scoring: pre-existing corpus notes *can* surface for q29–q31 (the wider 6,638-chunk document set predates 3.6.1). Under the CT601-N scope, any such hit is a **Class E false positive**, not a success.

## Known ranking-risk observations (informational only, recorded before retrieval)

Full-corpus TF-IDF top-5 for some exam-paper topics was observed in 3.6.1 smoke tests to be dominated by pre-existing non-CT601-N docs; within-doc ranking remained correct. This asymmetry is expected Class-C/E material for the Phase 5 failure analysis, not a defect to be fixed in this read-only phase.

## Reproducibility (Phase 2)

Retrieval runner: `python -I evaluations/mark5_15_kb/phase3_6_2/phase2_retrieval.py` → writes `PHASE3_6_2_RETRIEVAL_RESULTS.json` via the unchanged production path `NoteStore.search()` (top-K=5, threshold 0.1). Ground truth is not passed to the retrieval code.
