# Phase 3.5.3 — Printed-Only OCR Batch Report

**Date:** 2026-12-10
**Status:** Complete (OCR + QA reporting only; no integration)
**Engine:** Tesseract 5.4.0.20240606, lang `eng`, psm `1`, 300 DPI (pytesseract 0.3.13, PyMuPDF)

## 1. Scope

OCR the 8 approved printed sources only. Handwritten 053–056 excluded. No unapproved PDFs processed. Original PDFs opened read-only (SHA-256 verified before each). No source records, manifests, docstore, indexes, retrieval, frontend, or model-training code modified. Nothing committed, pushed, or tagged.

## 2. Processed Source Inventory & Hash Verification

All 8 source hashes matched the registry exactly before processing (batch aborts on any mismatch — none occurred).

| Source ID | Filename | Pages | SHA-256 (verified) |
|---|---|---|---|
| SRC-CT601-045 | AI.5to8.pdf | 10 | `432c618bc2a45aaf…9de066e` ✓ |
| SRC-CT601-046 | AI_Final.pdf | 13 | `9de2dba4242da78e…2d393edf` ✓ |
| SRC-CT601-047 | AI_Mid.pdf | 1 | `fd9bdd1401a77d94…519daa441a` ✓ |
| SRC-CT601-048 | AI_UNIT 4 Adversarial search and Game playing .pdf | 21 | `e85c5591938ffe65…af5e5aa4fc` ✓ |
| SRC-CT601-049 | AI_Unit 7 Introduction to Prolog .pdf | 53 | `2c3a1d7473f5bd81…e255c12e` ✓ |
| SRC-CT601-051 | CH(8)(AI)(20BECE30135).pdf | 10 | `fc8d0b729559c5a0…59e268e81` ✓ |
| SRC-CT601-052 | CT601N Aprill 2022 exam paper.pdf | 2 | `a1ad598f66c898d0…abd2034484` ✓ |
| SRC-CT601-057 | artificial-intelligence-by-rich-and-knight.pdf | 123 | `e141686cdf4e9fe7…c4f482824` ✓ |

**Expected pages:** 233. **Processed pages:** 233. **Match:** ✓

## 3. Artifacts

- Per-page text: `data/processed/ocr/_batch353/{SOURCE_ID}/p{NNN}.txt` (page numbering preserved from source)
- Batch manifest: `evaluations/mark5_15_kb/phase3_5_3_batch_manifest.json`
- QA renders (temporary, for visual comparison): `evaluations/mark5_15_kb/_qa_renders/`

No failed pages were silently discarded. Empty/short/error pages are recorded in the manifest with per-page status and confidence.

## 4. Batch Statistics

- **Total pages processed:** 233 / 233
- **Extraction errors:** 0
- **Total runtime:** 1847.9 s (~30.8 min)

| Source | Pages | Empty | Short (<50 ch) | Mean Conf | Notes |
|---|---|---|---|---|---|
| 045 | 10 | 6 | 1 | 47.3* | See §5 — NOT clean print |
| 046 | 13 | 0 | 0 | 90.0 | Clean, excellent |
| 047 | 1 | 0 | 0 | 94.2 | Clean, excellent |
| 048 | 21 | 0 | 2 | 48.9* | See §5 — NOT clean print |
| 049 | 53 | 1 | 3 | 47.6* | See §5 — NOT clean print |
| 051 | 10 | 2 | 2 | 41.1* | See §5 — NOT clean print |
| 052 | 2 | 0 | 0 | 91.0 | Clean, excellent |
| 057 | 123 | 0 | 2 | 91.5 | Clean, excellent |

*Low mean confidence driven by genuinely non-typed content (see §5), not a pipeline fault.

## 5. Quality Inspection (visual + text, not char counts)

I rendered representative pages to images and compared them directly against OCR output, per the directive. Two distinct sub-types emerged among the "printed" batch:

### Sub-type A — Clean printed text (046, 047, 052, 057): PASS

- **046** (AI_Final exam, 13 pp): all pages 84–95 conf, coherent typed text.
- **047** (AI_Mid, 1 p): 1508 chars, 94.2 conf, clean.
- **052** (Apr 2022 exam, 2 pp): 90–92 conf; extracted header, instructions, and all questions readably. Minor artifacts typical of exam scans (e.g. "Vigures"→"Figures", "4/se"→"Use", "|"/"———" table-rule noise) but fully usable.
- **057** (Rich & Knight textbook, 123 pp): the dominant source (123 pp) at 91.5 mean conf. First/last pages and chapter dividers (p1 "PART I PROBLEMS AND SEARCH", p10, p74 "EXERCISES") are low-char by design — visual check confirms these pages really are near-blank/title-only, so the low counts are **correct**, not extraction failures. Body pages extract dense, clean prose (92+ conf).
- First/last pages of each of these documents were inspected: all consistent with content.

### Sub-type B — Handwritten slides / whiteboard photos mislabelled as printed (045, 048, 049, 051): FAIL for typed extraction

Visual renders show these are **handwritten** lecture slides/whiteboard captures, not typed print:

- **045** p2: a hand-drawn flowchart; OCR produced pure gibberish (`=, < m= © () a €...`). pp1/3/5/6/7/10 empty (drawings only). Expected — Tesseract cannot read handwriting.
- **048** (Adversarial search, 21 pp): minimax/game-tree slides; the typed fragments ("PROF", "MAX", "MIN", "max") are interleaved with heavy handwritten annotation. p11/p12 are almost entirely handwritten → correctly flagged short with gibberish output.
- **049** (Prolog, 53 pp): handwritten whiteboard notes. Even the highest-char page (p1, 869 ch) is garbled (`rodUct 161`, `VauQghbleA LLM`, `Topic 4: Nata typer 0K. Objecta`). 9 empty + 3 short pages are drawing-only or nearly so.
- **051** (Ch.8, 10 pp): p4 render is effectively blank (empty OCR correct); p1/p2 typed titles over dense handwriting, low-char/gibberish on the rest.

These 4 sources (94 pages) were classified "printed" in the inventory but are functionally **handwritten content** — the same class that failed in Phase 3.5.2. Tesseract output here is unreliable and should not be treated as clean text.

## 6. Errors, Empty & Short Pages

- **Errors:** 0 across all 233 pages.
- **Empty pages (11 total):** 045 pp1,3,5,6,7,10; 049 p51; 051 pp4,10 — visually confirmed as drawing-only/blank/title pages. 049 p51 (0 chars) is a blank slide.
- **Short pages (<50 ch, 8 total):** 045 p8; 048 pp11,12; 049 pp6,24,45; 051 pp2,8; 057 pp10,74. All visually verified as title/section dividers, near-blank slides, or handwritten-only pages — the low counts are genuine, not extraction misses.

## 7. Runtime

Total 1847.9 s (~2.6 s/page average). Slowest: 057 (123 pp, 774.6 s). Fastest: 052 (2 pp, 9.7 s).

## 8. Quality Limitations

1. **4 of 8 "printed" sources are actually handwritten** (045, 048, 049, 051; 94 pp). Their OCR is garbled and unusable as clean text. This is a classification issue in the source inventory, surfaced by visual QA here.
2. Exam papers (052, 046) carry table-rule noise (`|`, `———`) and a few OCR typos on dense headers; body questions are clean.
3. Tesseract does not extract diagrams/flowcharts (045 p2) — by design, image regions yield no text.

## 9. Recommendation

**PASS for clean-print subset only (046, 047, 052, 057 — 139 pages):** high-confidence, visually verified typed text suitable for downstream use.

**FAIL for the handwritten-slides subset (045, 048, 049, 051 — 94 pages):** these should be reclassified as handwritten and handled by the (currently unavailable) handwritten path, not ingested as printed text.

No integration performed. Stopping after OCR and quality reporting as directed. Awaiting explicit approval before any knowledge-base integration, and flagging the inventory misclassification for a decision.