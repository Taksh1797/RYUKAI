# Phase 3.6.0 — Clean-Print Integration Preflight Report

**Batch:** `phase3_6_0_integration_preflight`
**Date (UTC):** 2026-12-10
**Mode:** READ-ONLY analysis. No mutations, no OCR re-run, no commits.
**Scope:** Integration readiness of the 4 approved printed sources (139 pages) from Phase 3.5.4 into the RYUKAI retrieval docstore.

---

## Executive Summary

All 4 approved printed sources are **cleared for integration**. Every source passed SHA-256 integrity verification, and every source's OCR output is complete, non-empty, and clean-print quality.

The single decisive finding: **the existing docstore records for all 4 sources contain 0 characters of extractable text** — they are image-only PDFs that yielded nothing under pypdf extraction. The 411,198 characters of new OCR text represent **100% of the retrievable content** for these sources. Integration is not a quality upgrade; it is the only path to making these documents retrievable at all.

**Integration strategy: SUPPLEMENT (in place).** Populate the existing 4 docstore records' empty page strings with the OCR text, preserving `doc_id`, `sha256`, and all provenance. No new doc records, no source replacement, no re-ingestion of the PDFs.

---

## Phase A — Existing Architecture Inspection

### Docstore schema
- Location: `~/.ryukai/docstore/`
  - `manifest.json` — keyed by full SHA-256 → `{doc_id, page_count}` (57 entries observed)
  - `docs/doc-*.json` — one record per document
- Record keys: `doc_id, subject_code, subject_name, filename, sha256, page_count, pages`
- **`pages` is a `list[str]`** — one string per page, in page order. (Confirmed: `page[0] type: str`.)
- The 4 approved sources already have records, discovered by SHA-256 key:

| Source | Doc ID | Pages | Page strings populated |
|--------|--------|-------|------------------------|
| SRC-CT601-046 | `doc-9de2dba4242da78e` | 13 | 0 / 13 (all `""`) |
| SRC-CT601-047 | `doc-fd9bdd1401a77d94` | 1 | 0 / 1 |
| SRC-CT601-052 | `doc-a1ad598f66c898d0` | 2 | 0 / 2 |
| SRC-CT601-057 | `doc-e141686cdf4e9fe7` | 123 | 0 / 123 |

### Ingestion pipeline (`src/document_ingest.py`)
- Ingests digital PDFs via **pypdf** (no OCR). Fingerprints by SHA-256; idempotent — re-ingesting a known hash is a no-op.
- **Implication:** re-running the ingestor on these 4 PDFs will *not* populate text — pypdf already returned empty and will again. The OCR path is separate and required.

### Chunking (`src/chunking.py`)
- `chunk_document(record)` iterates `record["pages"]`, skips empty/whitespace pages, and emits one chunk per ≤5000-char piece with stable IDs (`ch-{doc_id[4:]}-p{NN}-{seq}`) and full provenance (`subject_code, subject_name, source_filename, doc_id, sha256, page_start, page_end, section, text`).
- **Implication:** chunking consumes the same `pages: list[str]`. Today it emits **zero chunks** for these 4 docs (all pages empty). Populating the page strings is sufficient to make them retrievable — no chunker change needed.

### Provenance handling
- Full provenance travels on every chunk (doc_id + sha256 + filename + subject + page range). Stable, content-derived chunk IDs make re-chunking deterministic and idempotent.

### Duplicate detection
- SHA-256 manifest keying. All 4 sources are already manifest entries → any re-ingestion is correctly rejected as duplicate. **A text-population write must bypass the ingestor's dedup** (write to the doc record, not re-ingest).

### OCR artifacts
- `data/processed/ocr/_batch353/<source_id>/pNNN.txt` — one UTF-8 text file per page, plus per-page `.png` renders. 4 dirs marked `UNSUITABLE_FOR_INGESTION.txt` (the 3.5.4 handwritten-slide reclassifications) are correctly excluded from this scope.

### KB folder structure
- `knowledge_base/universities/ksv/sem6/CT601-N/A_syllabus/` — 7 syllabus markdown files.
- `CT601-U1.md` already **cites SRC-CT601-057** as a HIGH-quality source supporting "AI problems", "AI technique", and "Applications of AI" (3 topic mappings). No other approved source is cited in the KB. Existing citations reference the source by `source_id` and remain valid after integration.

---

## Phase B — Approved Artifact Verification

### Integrity
All 4 PDFs re-hashed from `data/import/CT601-N/...` and matched their registered SHA-256:

| Source | Filename | SHA-256 verified |
|--------|----------|------------------|
| SRC-CT601-046 | AI_Final.pdf | ✅ MATCH |
| SRC-CT601-047 | AI_Mid.pdf | ✅ MATCH |
| SRC-CT601-052 | CT601N Aprill 2022 exam paper.pdf | ✅ MATCH |
| SRC-CT601-057 | artificial-intelligence-by-rich-and-knight.pdf | ✅ MATCH |

### OCR completeness vs. page count

| Source | Registered pages | OCR pages on disk | Empty (=0 chars) | Total chars | Mean chars/page |
|--------|------------------|-------------------|------------------|-------------|-----------------|
| SRC-CT601-046 | 13 | 13 | 0 | 18,649 | 1,434 |
| SRC-CT601-047 | 1 | 1 | 0 | 1,553 | 1,553 |
| SRC-CT601-052 | 2 | 2 | 0 | 2,775 | 1,387 |
| SRC-CT601-057 | 123 | 123 | 0 | 388,221 | 3,156 |
| **TOTAL** | **139** | **139** | **0** | **411,198** | **2,958** |

OCR page counts match registered page counts exactly for all 4 sources. No missing pages.

### OCR quality (from `phase3_5_3_batch_manifest.json`)

| Source | Mean confidence | Low-conf pages (<70) |
|--------|-----------------|----------------------|
| SRC-CT601-046 | 89.9 | 0 |
| SRC-CT601-047 | 94.2 | 0 |
| SRC-CT601-052 | 91.0 | 0 |
| SRC-CT601-057 | 90.3 | 1 |
| **Weighted mean** | **≈90.3** | **1** |

### Page-type analysis (title / divider / short pages)
Only 3 of 139 pages are non-standard, all on SRC-CT601-057, all benign:
- **p10** — `PART I / PROBLEMS AND SEARCH` — chapter divider (27 chars, conf 95.3). Legitimate.
- **p74** — `PART II / KNOWLEDGE REPRESENTATION` — chapter divider (33 chars, conf 93.8). Legitimate.
- **p11** — publisher copyright page, 104 chars at conf 40.5 (the only low-conf page). Noise characters (`*`, `"`, page furniture); harmless, no content value lost.

No genuine title pages or blank pages were suppressed. No content-bearing page is missing.

### Encoding issues
All OCR `.txt` files are UTF-8. Sampled text across all 4 sources reads as clean printed English. Minor OCR typos present as expected at ~90% CER-quality (e.g. `Thind`→`Third`, `Fxerrizes`→`Exercises`, `lt`→`1.1` on the 057 contents page) — these are inherent to Tesseract at this confidence and do not block retrieval. No encoding corruption, no mojibake, no control-character dumps.

---

## Phase C — Integration Conflict Analysis

### Existing docstore presence
All 4 sources are **already present** as docstore records (via original pypdf ingestion), keyed by the same SHA-256. There is no "new document" to add — there are 4 existing records with empty text to populate.

### Content usability
- **Current state:** 0 of 139 pages retrievable. These documents contribute nothing to study retrieval today.
- **Post-integration:** 139 pages / ~411K chars retrievable. Verified the docstore `pages: list[str]` shape is exactly what `chunk_document` consumes, so populating the strings makes the content flow through the existing chunker without code changes.

### Replace / supplement / separate — decision: **SUPPLEMENT (in place)**
- **Replace** is wrong: the source documents and their `doc_id`/`sha256` provenance are unchanged; only the extraction method improves. Replacing would orphan existing citations.
- **Separate** is wrong: it would create duplicate documents for the same SHA-256 and split retrieval relevance across two records.
- **Supplement (in place)** is correct: write OCR text into the existing records' empty page strings, preserving `doc_id`, `sha256`, `subject_*`, and `filename`. This is the minimal-change path and is idempotent-friendly.

### Deduplication impact
Because the manifest dedups on SHA-256, the population write **must not** go through `document_ingest` (it would be rejected as a duplicate and would also re-run pypdf, yielding empty again). The write targets the doc record directly. No dedup conflict arises because doc_ids and hashes are unchanged.

### Citation survival
- Existing KB citation to **SRC-CT601-057** (`CT601-U1.md`, 3 topic mappings) references the `source_id`, which is unchanged. **All existing citations survive integration.**
- No KB file cites 046/047/052 yet; integration will make them citable for the first time (046/047/052 are exam papers → strong coverage for exam-prep topics).

### Rollback
Low risk and fully reversible:
- OCR text is a pure addition to currently-empty fields. Rollback = restore the page strings to `""` (or restore the 4 doc JSON files from a pre-write backup).
- The OCR artifacts on disk are untouched by integration and remain the durable source of truth.
- Recommendation: back up the 4 doc JSON files before the write, and record a `text_source: "phase3_5_3_printed_ocr"` marker in each record's notes for provenance.

### Risks / caveats
1. **No schema change exists for `document_type`/`ocr_suitability` at the docstore layer** — those two fields live only in `source_inventory.json`. If retrieval must distinguish OCR-populated records, that distinction is currently only in the registry, not the docstore. Flagged, not blocking (the task did not require a schema change).
2. **OCR typos at ~90% confidence** will enter the retrieval index as-is. Acceptable for study retrieval; no cleanup pass is authorized in this phase.
3. **The chunker skips empty pages silently** (by design). After population this is moot, but it means the current zero-chunk state is invisible rather than erroring — worth knowing for verification.

---

## Phase D — Preflight Verdict

| Check | Result |
|-------|--------|
| All 4 sources verified (ID, SHA-256, OCR completeness, page count) | ✅ PASS |
| Encoding / page-type issues assessed | ✅ PASS (3 benign short/divider pages, 1 harmless noise page) |
| Integration conflicts assessed (docstore, usability, strategy, dedup, citations, rollback) | ✅ PASS |
| All issues resolved or explicitly deferred | ✅ PASS |

### **VERDICT: CLEARED FOR INTEGRATION** — Supplement (in place), all 4 sources, 139 pages.

**Recommended integration sequence (for the next, mutation-authorized phase):**
1. Back up the 4 doc JSON files.
2. For each source, load its OCR `.txt` pages in page order into the record's `pages` list (replacing `""`), preserving all other fields.
3. Annotate each record with the OCR provenance marker.
4. Re-run `chunk_document` for the 4 records and verify chunk counts > 0 (expected: on the order of 139+ chunks, given ~2,958 mean chars/page vs. the 5,000-char cap).
5. Verify SHA-256 keys and manifest are unchanged; verify the SRC-CT601-057 citation still resolves.

---

## Boundaries Compliance

- ✅ No file under `knowledge_base/` modified.
- ✅ No source_inventory record changed.
- ✅ No OCR re-run (analyzed existing `_batch353` artifacts only).
- ✅ No docstore file modified (read-only throughout).
- ✅ No commits.
- ✅ This report is the only file created.

---

*Phase 3.6.0 integration preflight complete. The 4 approved printed sources are ready for OCR-text population into their existing docstore records.*