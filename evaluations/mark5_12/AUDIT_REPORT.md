# Mark 5.12 Phase 1 — CT601-N Corpus Audit Report

Source: `data/import/CT601-N/` — audited **read-only**. No file was modified,
renamed, moved, or deleted. The one `.exe` in the corpus (`swipl-w32-723.exe`)
was hashed but **never executed**. No OCR was used.

Machine-readable inventory: `inventory.json` (per-file rel_path, size,
SHA-256, type, PDF page count, extraction stats). Raw table: `AUDIT.md`.

## 1. File listing and type distribution

**105 files, 442 MB total** (422 MB measured by `du`), 2 levels deep:
6 files at top level, 99 files in `ARTIFICIAL INTELLIGENCE/`.

| Type | Count | Notes |
|---|---:|---|
| pdf | 60 | only type on the ingest allowlist |
| ppt | 19 | not supported by pipeline |
| docx | 8 | not supported |
| pptx | 7 | not supported |
| doc | 5 | not supported (legacy binary) |
| image (jpg) | 2 | WhatsApp screenshots, scanned — no OCR |
| html | 1 | `simple-prolog-examples.html` |
| notebook | 1 | `TIC TAC TOE.ipynb` |
| archive | 1 | `drive-download-…001.zip` — contains 4 `.ppsx` slide files (AI_PMP Units 1/2/4/7 practicals). Unsupported; not extracted further. |
| executable | 1 | `swipl-w32-723.exe` (SwiProlog 7.2.3 Windows installer). **Excluded from all phases; never executed.** |

Office lock temp files `~$34-state-space.ppt` and `~$chapter2.ppt`
(165 bytes each, identical hash) are flagged `office-lock-file` and rejected.

## 2. Duplicates (identical SHA-256)

5 duplicate groups:

1. `CT601-N Artificial Intelligence.pdf` (syllabus) — top level **and** subdirectory.
2. `Artificial Intelligence Notes.pdf` (218 pp) — top level **and** subdirectory.
3. `901470_Chap1.ppt` — top level **and** subdirectory.
4. `AI ch 5 doc.pdf` **is byte-identical to** `chap 6.pdf` (different names, same bytes, 7 scanned pages).
5. The two `~$` lock files are identical to each other.

The ingest pipeline dedups by content hash, so groups 1–2 cause no duplicate
chunks; group 4 must be deduped explicitly in the import list.

## 3. PDF extraction status (60 PDFs, 2824 pages total)

- **All 60 open in pypdf 7.3.0. 0 extraction errors.**
- **15 PDFs are image-based / scanned** (<100 extractable chars over the whole
  file). Notably: `AI_UNIT 4 Adversarial search…pdf`, `AI_Unit 7
  Introduction to Prolog .pdf` (76 MB), all 5 `PROF. Deepali Jain` unit
  PDFs, `artificial-intelligence-by-rich-and-knight.pdf` (123-pp book),
  `AI_Final.pdf`, `AI_MID papers-2018.pdf`, `CT601N Aprill 2022 exam
  paper.pdf`, `CH(8)(AI)(20BECE30135).pdf`, `AI ch 5 doc.pdf`/`chap 6.pdf`,
  `AI.5to8.pdf`, `AI_Mid.pdf`. Per spec: **no OCR**, so these contribute no
  text. They are *excluded from ingestion with a recorded reason*, not silently
  dropped.
- **1 structural oddity:** `AI_darshan.pdf` (117 pp, 221 k chars) is
  `is_encrypted=True` (owner-password class) but pypdf still extracts all its
  text. The current `document_ingest._extract_pages` rejects any
  `is_encrypted` PDF, so this file fails as "PDF is encrypted" even though it
  is readable with an empty user password. Phase 3 test covers this.
- **15 PDFs have malformed xref/offset tables** that pypdf repairs while
  logging ("Ignoring wrong pointing object…"): all 12 `LPNchapter*.pdf`,
  `heuristicsearchtechniques-…pdf`, and `AI_darshan.pdf`. They extract fully;
  the pipeline treats them as normal files (no silent discard — verified in
  Phase 3/4).
- **8 PDFs exceed the default 10 MB cap** (`DEFAULT_MAX_FILE_SIZE`): sizes 10–77 MB.
  The pipeline already accepts a `max_file_size` parameter, so the import
  caller passes a higher cap; no code change needed.

## 4. Relevance classification (CT601-N, 8 units + lab)

Relevant CT601-N study material (PDF only, what the pipeline can use):
syllabus; unit notes U1–U7 (`chapter-1-what-is-ai.pdf`, `Unit 2/3/4.pdf`,
`AI CH 5.pdf`, `Prof. Deepali Jain UNIT-6`, `heuristicsearchtechniques`,
`min ma, alpha beta.pdf`, `AI_Extra Remaining Topics .pdf`, `All.pdf`,
`intelligent agent.pdf`, `AI_darshan.pdf` (if Phase 3 fix lands),
`LPNchapter1–12.pdf` = *Learn Prolog Now* (U7 Prolog), `intro-prol.pdf`,
`prolongtutorial`, `VISUAL PROLOG_BeginnersGuide.pdf` (275 pp, 651 k chars),
`swi.pdf` (SwiProlog manual); U8 `chapter8.pdf`; U6 `Ontology and RDF.pdf`;
question bank `AI(FAM)_Mid_Sem_Question_Bank.pdf`; lab material
`164_ai.docx.pdf`, `pdf-110415085910-phpapp02.pdf` (Visual Prolog lab);
big lecture-note dumps `lecture1423725949.pdf` (159 pp),
`lecture1428643004.pdf` (213 pp).

Unrelated / other-course, kept **out**:
- `CE602 - Artificial Intelligence.pdf` — syllabus for a *different subject
  code* (CE602/IT602), 3 pages.
- `artificial-intelligence-by-rich-and-knight.pdf` — the *reference book*
  from the syllabus bibliography (Rich & Knight), scanned → no text anyway.
- `swipl-w32-723.exe`, the `.zip`, both JPEGs, `~$` lock files,
  `final submission assignment.docx` (unrelated coursework docx — docx not
  supported regardless).

Unidentifiable by name only (first-page probe did not match a syllabus topic
uniquely): `01bkb03p.ppt` (ppt, unsupported), `pdf-110415085910-…pdf`
(identified as Visual Prolog lab material by first-page text),
`lecture1423725949/8643004.pdf` (identified as generic AI lecture notes for
BCS-404, VSSUT — same subject, different course; admitted as reference
material with that label).

## 5. Ingestability summary (exact)

- 60 PDFs total: **45 text-bearing** (≥100 extractable chars), **15 scanned**
  (<100 chars, contribute no text).
- 1 encrypted (`AI_darshan.pdf`, readable with empty user password).
- 8 files exceed the default 10 MB cap; **only `All.pdf` (10.1 MB, 112 pp,
  149 k chars) among them is text-bearing** — the other 7 are scanned
  (0–11 chars), so a raised cap adds nothing for them.
- **Eligible at the default cap** (text-bearing, not encrypted, ≤10 MB):
  **43 files, 2220 pages** (this is before Phase 4's relevance filtering).
- Eligible with the two Phase-3/4 accommodations: `All.pdf` (raised cap) →
  44, and `AI_darshan.pdf` (empty-password fix) → **45**.
- Phase 4 then excludes other-subject/reference items (CE602 syllabus; the two
  BCS-404 VSSUT lecture dumps; the Rich & Knight book) → final import set is
  listed in COVERAGE.md §import-set.
