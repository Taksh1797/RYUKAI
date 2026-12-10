# Mark 5.11 — CT601-N Artificial Intelligence: Real Document Integration — Final Report

First real academic-document integration for RYUKAI. Built on the Semester VI
Artificial Intelligence syllabus (the only source available). Deterministic,
offline, no OCR, no generative answering, no second retrieval engine.

---

## 1. Architecture findings
- 4-stage router (arithmetic → unknown patterns → 98-entry KB → generation).
  Notes are consulted **only** on GENERATION; a miss is the literal
  "I do not know". The new document path reuses that exact stage: chunks are
  upserted into the existing `NoteStore`, so retrieval is the existing
  TF-IDF-lite path, not a new engine.
- `NoteStore` search rows carry an optional `doc` provenance block
  (doc_id / subject_code / filename / page_start / page_end / section /
  sha256). `_cap_documents` limits top-K to ≤2 chunks per document so one
  doc cannot dominate.
- Chat provenance is produced by `_reproduce_chat(router, note_store,
  question)`, the single source of truth shared by the HTTP handler and the
  tests. It adds two new response keys — `doc` and `excerpt` — and leaves
  every existing key unchanged.

## 2. Available source documents
- Exactly **one** real source: the CT601-N syllabus
  (`data/import/CT601-N/CT601-N Artificial Intelligence.pdf`, 4 pages,
  152,125 bytes). **No lecture notes are available** — lecture-note coverage
  remains untested and is reported as such. No fake lecture documents were
  generated.

## 3. Document provenance
- SHA-256 `34db5d1f2eaf04ad3f8ef83ca0216e4df4b43a9ae42a79078298ef192e010aa0`
- doc_id `doc-34db5d1f2eaf04ad` (content-derived, stable)
- Origin: official LD-RP-CE syllabus PDF, Semester VI, 4 credits, 150 marks.

## 4. PDF extraction approach & dependencies
- Single new dependency: **pypdf 7.3.0** (installed; not tracked — the repo
  has no requirements.txt/pyproject). No OCR; the syllabus has a real text
  layer and all 4 pages extract cleanly. No custom PDF parser, no network.

## 5. Documents & pages processed
- 1 document, 4 pages. Page map: p1 = unit outline + hours + learning
  objectives; p2 = detailed syllabus with lecture hours & weightage; p3 =
  pedagogy + learning outcomes + e-resources + reference books; p4 = the 12
  Prolog/search lab experiments.

## 6. Extraction failures & limitations
- No extraction failures on the syllabus (4/4 pages extract). Limitations:
  some p3 reference-book bullet glyphs extract garbled (source-side encoding);
  "Weight age" is line-broken in the source. No encrypted/malformed input was
  encountered in this milestone (the error path exists and is tested, but no
  real doc triggered it here).

## 7. Indexed chunk count
- **22 chunks** from the 4-page syllabus (verified: two independent
  ingestion runs produce an identical chunk-set hash `e3d1432337e579fc…`).

## 8. Chunking strategy
- Per page (1-indexed), skip empty pages; split paragraph → sentence packing
  → hard cut at `CHUNK_MAX_CHARS = 5000`. Every chunk preserves subject_code,
  subject_name, source_filename, doc_id, sha256, page_start/page_end,
  section, chunk_id, and text.

## 9. Ingestion / dedup behavior
- Allowlisted import dir only; extension whitelist (`.pdf`), 10 MB cap,
  SHA-256 fingerprint, dedup by content hash in `manifest.json` (kept outside
  `docs/` so a failed extraction writes nothing retrievable). Idempotent:
  re-import of unchanged content reports `duplicate` and writes nothing new.
  A missing/empty import dir now returns a clean `{"files": []}` (fixed this
  milestone — previously raised `FileNotFoundError`).

## 10. Retrieval integration changes
- Chunks upserted via `NoteStore.upsert_note` (deterministic id,
  idempotent, index backfill). No change to router priority or the KB.
  `_cap_documents` bounds per-document top-K. Handler now returns
  provenance (`doc`, `excerpt`) alongside all pre-existing keys.

## 11. Evaluation dataset & query count
- 22 queries, manually grounded on the 4 extracted pages, no filename/chunk
  leakage in query text. **15 answerable** (q01–q15) across definitions,
  concept explanations, algorithm steps, algorithm comparisons, short
  technical, NL paraphrases, long descriptive, and similar terminology;
  **7 unanswerable** (u01–u07).

## 12. Retrieval metrics
| metric | value |
|---|---|
| P@5 | 0.7333 |
| R@5 | 0.252 |
| Hit@5 | 1.0 |
| MRR | 0.9667 |
| answerable no-result rate | 0.0 |
| unanswerable FP rate | 0.7143 |
| source attribution correctness | 1.0 |

Extraction quality is kept separate (not scored). R@5 is low because the
relevant universe counts every expected-page chunk; the 0.7143 unanswerable
FP rate is the existing TF-IDF-lite threshold-0.1 behavior (Mark 5.10 was
0.84 — not regressed, comparable). FP queries: u02, u03, u04, u06, u07.

## 13. Source attribution correctness
- 1.0 — every returned top-5 hit carried a consistent `doc` block
  (doc_id present, 1 ≤ page_start ≤ page_end, non-empty filename).

## 14. Security / reliability tests
- `tests/test_mark5_11_security.py` (4 tests, all green): subdirectories are
  never followed; traversal / Unicode / long / similarly-named filenames stay
  data (no filesystem writes outside the store, no raw filenames in keys);
  empty & missing import dirs return cleanly; restart persistence +
  user-note preservation across re-ingestion. Plus the Phase 2 ingest suite
  (oversized, duplicate, encrypted, malformed, path-traversal invariants).

## 15. Full suite results
- **532 passed** (3 warnings, 2:26). Mark 5.11 tests: 16 green
  (ingest 7, chunks 6, retrieval 3, security 4 → plus the is_dir guard).
  Mark 5.8 + 5.9 study regression: 48/48. No exact-equality break from the
  new `doc`/`excerpt` keys.

## 16. Existing benchmark result
- Mark 5.7.1 router benchmark: **99/100** — the single failure is the
  pre-existing `ambig_006` ("What is 2 + 2? Or is it knowledge?"),
  unchanged from Mark 5.10.
- Mark 5.10 Semester VI eval re-ran unchanged: P@5 0.1672 / R@5 0.7951 /
  Hit@5 1.0 / MRR 0.9742 / unans-FP 0.84.

## 17. Exact files modified / created
- Modified: `src/study_assistant.py`, `web/app.js`, `web/style.css`,
  `src/document_ingest.py` (missing-dir guard).
- Created: `src/chunking.py`, `src/document_ingest.py` (Phase 2),
  `tests/test_mark5_11_{ingest,chunks,retrieval,security}.py`,
  `evaluations/mark5_11_ct601/{AUDIT,EVAL_SET.json,run_eval.py,
  eval_results.json,FINAL_REPORT.md}`, `data/import/CT601-N/*.pdf`.

## 18. Remaining limitations
- **Single source** (syllabus only) — lecture-note coverage untested and
  unverified. Retrieval is TF-IDF-lite: recall on unanswerable queries is
  weak by design (threshold ~no-op); a semantic/reranker pass would raise
  R@5 and cut the FP rate but is out of scope (no generative answering).
- UI provenance block is machine-verified only via `node --check` + end-to-end
  API; no automated browser render test exists in this repo.

## 19. Git status (final, unrelated artifacts preserved, nothing committed)
```
 M src/study_assistant.py
 M web/app.js
 M web/style.css
?? data/import/
?? evaluations/mark5_10_semester6/
?? evaluations/mark5_11_ct601/
?? src/chunking.py
?? src/document_ingest.py
?? tests/test_mark5_10_semester6.py
?? tests/test_mark5_11_chunks.py
?? tests/test_mark5_11_ingest.py
?? tests/test_mark5_11_retrieval.py
?? tests/test_mark5_11_security.py
```
`checkpoints/final_step_1.pt` and `benchmark_results.json` were restored by
`git checkout --` after the full-suite side effects. No commit, push, or tag.
