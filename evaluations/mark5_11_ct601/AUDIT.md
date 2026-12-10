# Mark 5.11 Phase 1 — Audit: Architecture, Source Documents, Extraction Approach

Scope: CT601-N Artificial Intelligence (Semester VI, 4 credits, 150 marks).
All findings below are from direct inspection of this repo and the single
available source document. Nothing here is assumed.

## 1. Architecture findings

- Chat path: `StudyAssistantHandler._handle_chat`
  (`src/study_assistant.py:398-420`) — router 4-stage
  (arithmetic → 17 unknown patterns → 98-entry KB → generation), notes
  consulted only on GENERATION; response is exactly
  `{route, answer, source, note_id}` — **no document provenance fields**.
- `NoteStore` (lines 64-222): notes are `<id>.json` files + `index.json`
  in a notes dir; `create()` mints `uuid4` + wall-clock (non-deterministic,
  `source="user"`); limits: title ≤100, content ≤5000, ≤10 tags of ≤30.
- `search()` returns ONLY fixed fields
  `{id,title,content,tags,created,score,matched_terms}` (line 210-218) —
  provenance stored in a note is not visible to search results or the
  handler response without a small passthrough.
- Retrieval: TF-IDF-lite, `idf=(N/df)**0.5`, `RETRIEVAL_THRESHOLD=0.1`
  (near no-op), `RETRIEVAL_TOP_K=5`, no-threshold substring fallback.
- `web/` is vanilla JS (`index.html` + `app.js`) over `/api/chat` and
  `/api/notes*`; `addMessage(role, content, source, noteId)` renders a
  source badge — Phase 6's source-reference UI slots in here.
- No OCR pipeline, no document pipeline exists today.

## 2. Available source documents

Inspected `data/import/` (the allowlisted import dir):

- **Exactly one file**: `data/import/CT601-N/CT601-N Artificial Intelligence.pdf`
  (152,125 bytes, 4 pages) — the official LDRP/KSV B.E. (CE/IT) 2019-20
  syllabus for CT601-N: 8 units with lecture-hours/weightage, pedagogy,
  NPTEL course 106106126, 6 reference books, 12 experiments.
- No lecture notes, no other files. **Per spec: the syllabus is used as
  the initial source, and lecture-note coverage remains untested.**
  No fake lecture documents were generated.
- Content quality notes (honest extraction findings): page 3 bullet
  lists render as garbled box characters (`—`-style glyphs become
  boxes) and "Weightage" appears as a line-broken "Weight age" artifact.
  These are extraction-quality limits, recorded separately from
  retrieval quality.

## 3. Document provenance

- User-staged at `data/import/CT601-N/` (untracked dir; git status shows
  `?? data/import/`).
- SHA-256: `34db5d1f2eaf04ad3f8ef83ca0216e4df4b43a9ae42a79078298ef192e010aa0`
  (verified by re-hash this session).
- Origin matches the spec's official syllabus URL subject (CT601-N, Sem VI,
  4 credits, 150 marks); the actual document, not a URL listing, was
  inspected.

## 4. PDF extraction approach & dependency trade-off

- **pypdf 7.3.0** is the single new dependency. Verified installed
  (pure Python, ~436 KB, installed in site-packages; NOT tracked in git —
  this repo has no requirements.txt/pyproject.toml).
- Text extraction WITHOUT OCR, per page, page numbers preserved.
  All 4 pages of the syllabus extract cleanly — the PDF has a real text
  layer, so OCR was **not** needed and was **not** introduced.
- Encrypted/malformed PDFs → caught and reported, never treated as valid
  empty content.
- **Trade-off documented (spec explicitly requires this)**: README line 34
  claims "No cloud, no external APIs, no new dependencies" (a Mark 5.8
  claim). The Mark 5.11 spec overrides that for a PDF parser and forbids a
  custom parser and OCR. pypdf is the minimal such parser: pure Python,
  no transitive deps, offline, no network at runtime. The dependency is
  recorded here and in `FINAL_REPORT.md`; a requirements file was NOT
  created (out of scope, minimal change).

## 5. Note/retrieval schema implications (design inputs for Phases 2-4)

- `NoteStore.create()` is non-deterministic (uuid4 + wall-clock), so
  idempotent re-ingestion with stable doc/chunk IDs requires a small
  deterministic upsert path on NoteStore (a new method; `create()` for
  user notes stays untouched).
- Imported doc chunks must be distinguishable from manual notes →
  `source` field value differs ("document" vs "user"), plus a `doc`
  provenance block on the note.
- Search top-K dedupe (prevent duplicate chunks from dominating) →
  per-document cap in `_search_tfidf` when a note carries a `doc_id`.
- Handler/UI provenance → one `doc` passthrough field added to search
  results and the chat response; `web/app.js` renders it. No new
  retrieval engine; same TF-IDF-lite path.

## 6. What was NOT checked / limitations

- Only one PDF exists; no lecture-note documents — retrieval quality on
  real notes remains unvalidated this milestone.
- Garbled bullets on syllabus page 3 lower chunk quality for those lines;
  recorded, not fixed (fixing would mean an OCR/image pipeline — out of
  scope without explicit approval).
