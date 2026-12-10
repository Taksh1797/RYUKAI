# Mark 5.12 — Phase 3/4: Ingestion Quality & Controlled Corpus Import

Basis: `inventory.json` (105 files, 60 PDFs), `COVERAGE.md` (syllabus mapping),
the pre-index quality sample, and the live Phase-4 run (`IMPORT_RESULT.json`).

## Production changes (the only `src/` changes in Mark 5.12)

1. **`src/document_ingest.py::_extract_pages`** — an empty *user* password is a
   PDF export setting, not protection: `if reader.is_encrypted and
   reader.decrypt(b"") <= 0: raise`. Genuinely password-protected files still
   error. Unlocks `AI_darshan.pdf` (117 pp, 221k chars, 0 empty pages).
2. **`import_documents(..., only_files=None)`** — controlled selection: when a
   set of filenames is given, unlisted files are neither read nor reported.
   Exclusion by policy, not by luck.

Both pinned TDD-first in `tests/test_mark5_12_ingest.py`
(`test_empty_user_password_pdf_is_ingested`,
`test_password_protected_pdf_still_fails`, `test_only_files_limits_the_call`).
Full Mark 5.11 ingest/chunk/security suites still pass (20 passed).

## Nested directories without touching the engine

`import_documents` is security-pinned to top-level files only
(`test_subdirectories_never_followed` asserts subdirectories are never
followed). So the driver makes **two calls sharing one docstore**
(corpus root + `ARTIFICIAL INTELLIGENCE/`); the shared `manifest.json`
dedups across calls. No recursion added, no second retrieval engine.

## Pre-index quality sample (before the full import)

Real pipeline (`import_documents` → `chunk_document`) on 7 representative
files spanning both levels, incl. the two special cases:

| file | status | pages | chunks | notes |
|---|---|---|---|---|
| CT601-N Artificial Intelligence.pdf | ok | 4 | 22 | syllabus |
| chapter-1-what-is-ai.pdf | ok | 17 | 16 | 1 blank page skipped by construction |
| Unit 3.pdf | ok | 39 | 196 | densest unit notes |
| LPNchapter5.pdf | ok | 57 | 111 | pypdf xref repaired ("Ignoring wrong pointing object") — extraction succeeds |
| min ma, alpha beta.pdf | ok | 6 | 7 | 2 empty pages, none silently dropped |
| All.pdf (cap raised to 11 MB) | ok | 112 | 111 | 18 blank pages skipped |
| AI_darshan.pdf (empty-password fix) | ok | 117 | 528 | largest doc |

Re-import of every sample file returned `duplicate`. Every chunk carries the
full provenance block (chunk_id, doc_id, sha256, page, section). Section
detection fires rarely (`CHAPTER – 1` uses an en-dash; the regex misses it) —
an accepted limit on an *optional* field, no data loss.

Conclusion: the current NoteStore pipeline handles this corpus (4,677 doc
chunks + 63 user notes; ~1.5 s/search measured on the temp store; one-time
import ~19 s). No engine change needed.

## Excluded files (recorded, not silent; no OCR anywhere)

**14 scanned / no-text PDFs** (0–11 extractable chars → indexing would add
empty chunks; OCR is out of scope per spec):
- 5× `PROF. Deepali Jain` unit PDFs (U1 13 MB, U2/U3 20/75 MB, U5 62 MB)
- `AI_UNIT 4 Adversarial search…` (30 MB, 11 chars), `AI_Unit 7 Introduction
  to Prolog…` (75 MB, 11 chars)
- `artificial-intelligence-by-rich-and-knight.pdf` (13 MB, 0 chars) — the
  syllabus reference *book*, scanned
- `AI ch 5 doc.pdf` / `chap 6.pdf` (byte-identical pair, 0 chars),
  `AI.5to8.pdf`, `AI_Final.pdf`, `AI_Mid.pdf` (1 pg, 0 chars),
  `CH(8)(AI)(20BECE30135).pdf`, `CT601N Aprill 2022 exam paper.pdf`
  (exam paper, scanned)

**Policy exclusions of text-bearing PDFs:**
- `CE602 - Artificial Intelligence.pdf` — different subject code (COVERAGE
  §excluded). The only text PDF dropped on subject grounds.

**45 non-PDF files** (`.ppt/.pptx/.doc/.docx/.html/.ipynb/.zip/.exe/
JPEG/~$ lock files`) — unsupported by design; the `.exe` is never executed.

## Phase 4 execution (live store)

Driver: `import_corpus.py` (reads `IMPORT_SET.json`, 45 filenames:
3 top-level + 42 in `ARTIFICIAL INTELLIGENCE/`; sub-dir call runs with the
raised 11 MB cap so `All.pdf` qualifies; `only_files` keeps everything else
out by policy).

Result (`IMPORT_RESULT.json`):
- **43 unique docs indexed, 4,677 chunks upserted** (4,917 chunk entries;
  2 cross-level byte-identical pairs deduped to the first import:
  `Artificial Intelligence Notes.pdf`, `CT601-N Artificial Intelligence.pdf`)
- 2,227 pages of content, 69.8 MB imported (incl. the dup pair's second copy)
- call breakdown: corpus root 3 ok; `ARTIFICIAL INTELLIGENCE/` 40 ok +
  2 duplicate; **0 errors, 0 rejected**
- user notes: **63 → 63, IDs unchanged** (`NOTES_BASELINE.json`)
- determinism: re-import of all 45 files → every entry `duplicate`,
  `changed=False`; index.json + manifest.json hashes identical after a full
  re-upsert pass
- live retrieval spot check: `minimax algorithm alpha beta pruning` → top
  hit `min ma, alpha beta.pdf` p4, all 5 hits with valid doc blocks; user
  note "Future" still retrievable

Admission decisions (recorded per spec): the two VSSUT lecture dumps
(`lecture1423725949`, `lecture1428643004`) stay **in, labelled reference** —
same subject, different course code, never claimed to cover a CT601-N unit.
`AI project.pdf` admitted, labelled project (tic-tac-toe code, U4-adjacent).
