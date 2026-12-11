# Phase 3.5.4 Classification Correction Report

**Source**: RYUKAI Mark 5.15 — OCR Corpus Classification Correction  
**Date**: 2026-12-10  
**Author**: Claude Code (auto-generated)

## 1. Directive

Correct document classifications for the 12 image-based CT601-N Phase 3 sources
based on Phase 3.5.3 visual QA results. See Phase 3.5.3 batch report for the
visual evidence.

## 2. Scope of Changes

Only the following 12 source records were modified. No other records were touched.

### Clean Printed — OCR Approved (4 sources, 139 pages)

| Source ID | Filename (from registry) | Page Count | OCR suitability |
|-----------|-------------------------|------------|-----------------|
| SRC-CT601-046 | AI_Final.pdf | 13 | approved |
| SRC-CT601-047 | AI_Mid.pdf | 1 | approved |
| SRC-CT601-052 | CT601N Aprill 2022 exam paper.pdf | 2 | approved |
| SRC-CT601-057 | artificial-intelligence-by-rich-and-knight.pdf | 123 | approved |

All four were confirmed as clean printed text in Phase 3.5.3 rendering
(mean_conf 90.3 group average). Low-character pages (057 pp1/10/74) are
chapter dividers, not OCR misses.

### Handwritten Lecture Slides — OCR Rejected (4 sources, 94 pages)

| Source ID | Filename (from registry) | Page Count | OCR suitability |
|-----------|-------------------------|------------|-----------------|
| SRC-CT601-045 | AI.5to8.pdf | 10 | rejected |
| SRC-CT601-048 | AI_UNIT 4 Adversarial search and Game playing .pdf | 21 | rejected |
| SRC-CT601-049 | AI_Unit 7 Introduction to Prolog .pdf | 53 | rejected |
| SRC-CT601-051 | CH(8)(AI)(20BECE30135).pdf | 10 | rejected |

Visual QA in Phase 3.5.3 confirmed these are handwritten slides with poor
OCR output: group mean_conf ~48.9, median 199 chars/page. Artifacts in
`data/processed/ocr/_batch353/<source>/` are flagged unsuitable for ingestion
via `UNSUITABLE_FOR_INGESTION.txt`.

### Handwritten Notes — OCR Rejected (4 sources, 125 pages)

| Source ID | Filename (from registry) | Page Count | OCR suitability |
|-----------|-------------------------|------------|-----------------|
| SRC-CT601-053 | PROF. Deepali Jain [AI] Unit 5 Knowledge and Reasoning.pdf | 12 | rejected |
| SRC-CT601-054 | PROF.Deepali Jain  [AI] (UNIT-1).pdf | 12 | rejected |
| SRC-CT601-055 | PROF.Deepali Jain [AI] (UNIT - 2).pdf | 12 | rejected |
| SRC-CT601-056 | PROF.Deepali Jain [AI] (UNIT - 3).pdf | 13 | rejected |

All handwritten-slides and handwritten-notes groups were previously
mislabelled as "printed" in the source inventory. The correction reclassifies
them accurately.

## 3. Registry Schema Changes

The canonical registry `source_inventory.json` previously had no
`document_type` or `ocr_suitability` fields. These two fields are now
recorded for the 12 affected records only:

- `document_type`: one of `printed`, `handwritten_slides`, `handwritten_notes`
- `ocr_suitability`: `approved` (clean printed, OCR verified usable) or
  `rejected` (handwriting, local engines failed evaluation)

Per directive: "Record OCR suitability separately from document type."

Non-affected records (46 sources) retain their original schema with zero
field mutations.

### Schema addendum

> The source registry previously lacked a `document_type` / `ocr_suitability`
> classification. These two fields are now recorded for the 12 Phase 3.5.4
> correction targets. No other records were modified, and no arbitrary or
> speculative fields were added. The `notes` field received an additive
> provenance tag for each affected record.

## 4. Integrity Verification

All checks passed — 58 records, 58 unique source IDs, zero protected-field
mutations (source_id, doc_id, filename, sha256, page_count, subject_code,
subject_name, extraction_status, extraction_quality_tier, verification_status,
avg_chars_per_page). Only `notes` was additively tagged on the 12 affected
records; all other records retain byte-identical content. No out-of-scope
changes were introduced.

## 5. Failed OCR Artifact Marking

Four rejected-slide source artifact directories now contain a marker file
confirming they are unsuitable for ingestion:

| Source | Marker Path |
|--------|-------------|
| SRC-CT601-045 | `data/processed/ocr/_batch353/SRC-CT601-045/UNSUITABLE_FOR_INGESTION.txt` |
| SRC-CT601-048 | `data/processed/ocr/_batch353/SRC-CT601-048/UNSUITABLE_FOR_INGESTION.txt` |
| SRC-CT601-049 | `data/processed/ocr/_batch353/SRC-CT601-049/UNSUITABLE_FOR_INGESTION.txt` |
| SRC-CT601-051 | `data/processed/ocr/_batch353/SRC-CT601-051/UNSUITABLE_FOR_INGESTION.txt` |

The original PDFs are untouched. The `.txt` OCR output files are preserved
but explicitly flagged via the marker; they must not be ingested into
docstore or any index.

## 6. Page Count Totals

| Category | Sources | Pages |
|----------|---------|-------|
| Clean printed (approved) | 4 | 139 |
| Handwritten slides (rejected) | 4 | 94 |
| Handwritten notes (rejected) | 4 | 125 |
| **Total affected** | **12** | **358** |

## 7. Out-of-Scope Sources (Unchanged)

| Source ID | Pages | Notes |
|-----------|-------|-------|
| SRC-CT601-044 | 7 | Pilot source, out of scope |
| SRC-CT601-050 | 3 | Text-based CE602, not image-based |

These two sources were excluded from all 12-record corrections.

## 8. Files Modified / Created

- `evaluations/mark5_15_kb/source_inventory.json` — 12 affected records
  updated with `document_type`, `ocr_suitability`, and `notes` provenance tag
- `evaluations/mark5_15_kb/source_inventory.phase3_5_3.bak.json` — pre-edit
  backup (preserved, unchanged)
- `evaluations/mark5_15_kb/phase3_5_4_correct.py` — correction script with
  fixed integrity check (protects fields; asserts notes append only)
- `evaluations/mark5_15_kb/PHASE3_5_4_CLASSIFICATION_CORRECTION_REPORT.md` —
  this report

### Unsuitable ingestion markers (4 files)

- `data/processed/ocr/_batch353/SRC-CT601-045/UNSUITABLE_FOR_INGESTION.txt`
- `data/processed/ocr/_batch353/SRC-CT601-048/UNSUITABLE_FOR_INGESTION.txt`
- `data/processed/ocr/_batch353/SRC-CT601-049/UNSUITABLE_FOR_INGESTION.txt`
- `data/processed/ocr/_batch353/SRC-CT601-051/UNSUITABLE_FOR_INGESTION.txt`

## 9. Standing Constraints Observed

- No OCR re-run
- No ingestion into docstore or indexes
- No modification of retrieval, frontend, or model-training code
- No original PDF modifications
- No deletion of failed OCR artifacts (markers added alongside)
- No syllabus coverage modifications
- No fabricated knowledge entries
- No commit, push, or tag
