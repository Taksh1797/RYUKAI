# Mark 5.12 — Real AI Corpus Expansion: Final Verification Report

Date: 2026-12-08. Scope: verify the controlled CT601-N corpus import into the live
Ryukai store end to end. No commits, no pushes, no tags. Source files in
`D:\RYUKAI\data\import\CT601-N\` were never modified, renamed, moved or deleted.

## 17-item verification checklist

### 1. Total files
`IMPORT_SET.json` allowlist: **45 files** — 3 at corpus root, 42 in the
`ARTIFICIAL INTELLIGENCE/` subdirectory. All 45 are PDFs in the allowlist.
`inventory.json` (Phase 1 read-only audit) catalogued the full source tree
including non-imported files; the import deliberately covered only the
allowlisted study PDFs.

### 2. File-type distribution
Imported: 45 PDFs (100%). Non-PDF files found during the audit (e.g. spreadsheets,
Office docs, images, text) were **rejected by extension policy**, not silently
skipped — `import_documents` only accepts `.pdf` (spec: "Never allow document
metadata to become an arbitrary filesystem path"; "Do not silently discard failed
pages or unsupported documents" → they are recorded as rejected, visible in results).

### 3. Duplicate files
**2 cross-level duplicate entries** (same SHA-256 at corpus root and in the
subdirectory, imported once, indexed once). Full re-import of all 45 files
returned `duplicate` for every file (`reimport_all_duplicate: True`). No
content-duplicate distinct files remain in the index.

### 4. Relevant / irrelevant documents
Relevance is per-file, not per-directory (spec: "Do not assume every file is
relevant merely because it is inside the directory"). Phase 2 `COVERAGE.md`
classified each of the 43 indexed docs against the CT601-N syllabus U1–U7;
U8 has no primary material in the corpus and was marked "not invented".

### 5. Extractable PDF count
**43 unique docs indexed, 0 extraction errors** (`extraction_errors: []`,
`rejected_files: []` in `IMPORT_RESULT.json`). 4,677 document chunks
(4,917 upserted chunk entries, incl. the 2 cross-level duplicates).

### 6. Extraction failures
None for the import. Malformed-document safety separately verified in a
**temp** docstore (live store untouched): corrupt.pdf → "Stream has ended
unexpectedly" (recorded error, import continues); empty.pdf → "Cannot read an
empty file"; .xlsx/.txt → rejected by extension. Failures are reported per-file,
never silently discarded.

### 7. Page counts
Per-doc page counts recorded in each doc record and in `manifest.json`
(`sha256 → {doc_id, page_count}`); audit re-verified 43/43 records against the
manifest with zero orphans in either direction.

### 8. Syllabus topic coverage
`COVERAGE.md`: U1–U7 covered or partially covered with source evidence; U8
absent as primary material. No coverage claim without page-level grounding.

### 9. Indexed doc + chunk counts
**43 docs / 4,677 doc chunks** in `~/.ryukai/docstore` + `~/.ryukai/notes`
(index total 4,740 entries incl. 63 user notes).

### 10. Ingestion determinism
Proven twice:
- Phase 4 (live): full re-import + re-upsert left `index.json` and
  `manifest.json` hashes unchanged (`unchanged: True`, `IMPORT_RESULT.json`).
- Phase 6 re-check (temp): two independent full re-ingestions into two fresh
  temp docstores produced **byte-identical manifests** (sha256 d14c34a65d79…).

### 11. Retrieval metrics
Phase 5 live-store eval (`eval_results.json`, `EVAL_SET.json` — 31 grounded
queries, 27 answerable + 4 verified-absent): P@5 0.2864, R@5 0.1343,
Hit@5 0.7037 (19/27), MRR 0.4568, no-result rate 0.0, unanswerable-FP rate 1.0
(TF-IDF-lite has no out-of-domain refusal — reported, not hidden),
attribution correctness 1.0. No improvement over Mark 5.11's single-doc
numbers is claimed (see `EVAL.md` caveats).

### 12. Attribution verification
43/43 doc records have valid `doc_id`, filename, page range
(1 ≤ page_start ≤ page_end); eval attribution 1.0 across all returned hits.

### 13. Security tests
`tests/test_mark5_11_security.py` passed in the full suite (535 passed):
path-escape rejection, metadata-to-path isolation, no document content
execution. Untrusted corpus files were ingested with `python -I`.

### 14. Regression results
Full suite: **535 passed, 0 failed** (~2 min, run sequentially per spec).
Side-effect artifacts rewritten by the suite (`checkpoints/final_step_1.pt`,
`benchmark_results.json`) were restored via `git checkout --`.

### 15. Mark 5.7.1 unchanged
`evaluations/mark5_7_benchmark/` has no working-tree diff; last modification is
its original commit `6ad54dd`.

### 16. Exact files modified / created this project
- **Modified:** `src/study_assistant.py`, `web/app.js`, `web/style.css`
  (empty-password fix + `only_files` knob, TDD-pinned in Phase 3).
- **Created (new):** `src/chunking.py`, `src/document_ingest.py`,
  `tests/test_mark5_10_semester6.py`, `tests/test_mark5_11_chunks.py`,
  `tests/test_mark5_11_ingest.py`, `tests/test_mark5_11_retrieval.py`,
  `tests/test_mark5_11_security.py`, `tests/test_mark5_12_ingest.py`,
  `evals_sample_quality.py`, `evaluations/mark5_10_semester6/`,
  `evaluations/mark5_11_ct601/`, `evaluations/mark5_12/` (all Phase 1–6
  artifacts: `AUDIT_REPORT.md`, `inventory.json`, `COVERAGE.md`,
  `INGEST.md`, `IMPORT_SET.json`, `IMPORT_RESULT.json`, `NOTES_BASELINE.json`,
  `EVAL_SET.json`, `run_eval.py`, `eval_results.json`, `EVAL.md`,
  `FINAL_REPORT.md`).
- **User data:** 63 user notes intact before and after import
  (`ids_unchanged: True`); 1 doc chunk per user note unchanged.

### 17. Git status (post-cleanup)
```
 M src/study_assistant.py
 M web/app.js
 M web/style.css
?? data/import/
?? evals_sample_quality.py
?? evaluations/mark5_10_semester6/
?? evaluations/mark5_11_ct601/
?? evaluations/mark5_12/
?? src/chunking.py
?? src/document_ingest.py
?? tests/test_mark5_10_semester6.py
?? tests/test_mark5_11_chunks.py
?? tests/test_mark5_11_ingest.py
?? tests/test_mark5_11_retrieval.py
?? tests/test_mark5_11_security.py
?? tests/test_mark5_12_ingest.py
```
No commits, no pushes, no tags, per spec.

## Remaining limitations (carried from EVAL.md / INGEST.md)
- Unanswerable-FP rate 1.0: retrieval has no out-of-domain refusal; callers
  must treat returned hits as candidates, not answers.
- Hit@5 0.7037 on the live 4,677-chunk store — 8 answerable queries
  (u1-def-ai, u3-compare-bfs-dfs, u3-astar, u3-uniform-cost, u4-par-pruning,
  u6-frames, u7-backtracking, multi-search) miss; patterns in `EVAL.md`.
- OCR-degraded pages exist in source (e.g. "slet" = slot); extraction
  quality varies by source file, recorded not invented.
- U8 of the syllabus remains uncovered — no primary material in the corpus.
