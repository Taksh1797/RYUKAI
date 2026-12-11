# Phase 3.6.6 — Implementation Decision

Date: 2026-12-11 · Decision: **IMPLEMENT — T1 + minimal scope-aware routing**

## Trigger

Phase 3.6.5 gate was **GO** (see `../phase3_6_5/PHASE3_6_5_PERSONAL_NOTE_VALIDATION_REPORT.md`):
the evaluation-only hardening (T1 alias expansion) measured 0 new false positives on the
frozen 34-question baseline and fixed QN1/QN4 (P-lane hit@5 5/8 → 7/8, MRR 0.625 → 0.875),
and 3.6.6 is only executed because 3.6.5 passed that gate.

## What was implemented (smallest justified change)

1. **T1 — deterministic query-side alias expansion** (`QUERY_ALIASES` in
   `src/study_assistant.py`, applied inside `NoteStore.search`):
   `javascript→js`, `cross-site scripting→xss`. Two entries, appended to the tokenized
   query list. No fuzzy matching, no new index, no schema, no parallel store.
   Measured in 3.6.5: 0 new P-hits on the frozen 34; no-op on all 34 academic queries.
2. **Lane classification** `_lane_of(row)`: P = row without `doc` object, S = row whose
   `doc.doc_id` is in the frozen 3.6.4 S-lane set (`S_LANE_DOC_IDS`, the 4 verified-clean
   CT601-N docs 046/047/052/057), W = everything else. Pure post-processing on existing
   retrieval rows.
3. **Scope-aware routing** in `_reproduce_chat` (single source of truth shared by the
   `/api/chat` handler and tests):
   - `subject` given → S is the primary evidence lane; P stays a separate visible group;
     W is discovery-only (`w_citations_allowed: false`) and never authoritative; the
     answer comes from S top-1 else P top-1 — no silent broadening.
   - `subject` absent → never assume a subject; the answer comes from P top-1 only;
     S/W rows surface as discovery-only; no matching personal note → clean abstention
     ("I do not know").
4. **Citation discipline**: `groups` carries per-group flags — P `citation_eligible: false`
   (labeled as user notes, surfaced verbatim, never corrected); S `citation_eligible: true`
   (rows carry the real `doc` provenance: doc_id, filename, pages, sha256); W
   `citation_eligible: false, discovery_only: true, w_citations_allowed: false`. Nothing is
   invented: provenance fields are copied from rows that already have a `doc` object.
5. **API surface**: optional `subject` (string or null) on POST `/api/chat`;
   non-string / non-null → 400 `VALIDATION_ERROR`; empty/whitespace → no-subject mode.
   All pre-existing response keys unchanged; `groups` is additive and `None` on
   non-generation routes. Frontend caller (`frontend/src/services/api.ts:76`) is
   non-breaking with no change.

## What was rejected / deferred, with evidence

| Alternative | Evidence against | Disposition |
|---|---|---|
| T2 (query-side stemming) | Not separately measured in 3.6.5; T1 alone already reached 7/8 hit@5 with 0 new FPs. No verified problem it would fix. | Not implemented (YAGNI). |
| T1T2G (alias + stem + pre-cap group-specificity tie-break) | 3.6.5 measured cost: q20 same-family swap (displaces generic `b2140790` "Python" with `e7010fd1` "Python loops" on the same question), QN6 wrong-group side effect, **newFP = 1**. MRR gain 0.875 → 0.9375 not worth the measured false-positive cost under "no fuzzy matching without measuring false positives". | **Deferred to 3.6.7 evidence**: adopt only if 3.6.7-C shows QN5-class wrong-group top-1s recurring. |
| C2 (content-only P search) | 3.6.5 measured MRR 0.375 — a regression. | Rejected. |
| New framework / parallel index / schema migration | Not needed: the lane split is post-processing on rows the existing TF-IDF search already returns; the frozen doc-level set is 4 ids. | Not implemented; constraint satisfied. |

## Guardrails encoded

- **S-lane row-for-row**: fresh S-lane search on the frozen 34 must equal the frozen
  3.6.3 B rows `(note_id, score)` per rank — `run_regression.py` asserts this per qid.
  Holds trivially (T1 is a no-op on the 34); the check proves it, doesn't assume it.
- **P-lane 0 new hits**: T1 vs T0 (aliases blanked) on the frozen 34 — measured, not assumed.
- **Index integrity**: `~/.ryukai/notes/index.json` SHA256 asserted equal to the frozen
  3.6.4 value (`048baf59…f3099f`) before and after the read-only regression run.

## Decision

**Implement T1 + scope-aware routing now; hold T2/T1T2G for 3.6.7 end-to-end evidence.**
No STOP condition was hit (no new framework/parallel index/schema migration was needed).
