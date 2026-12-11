# Phase 3.5 — OCR Pilot Report (SRC-CT601-044)

**Scope:** Controlled single-document OCR pilot only. No other PDFs processed, no index rebuilt, no retrieval/frontend changes, nothing committed.

---

## 1. Source identification

| Field | Value |
|---|---|
| Source ID | `SRC-CT601-044` |
| File | `data/import/CT601-N/ARTIFICIAL INTELLIGENCE/AI ch 5 doc.pdf` |
| SHA-256 | `e870b846106f3c64534a5136e894f5c13e450f9e6f2e181d2dfaa626660e1083` |
| Pages | 7 |
| Original file | Unmodified (opened read-only via PyMuPDF) |

SHA-256 was verified to match the value recorded in `source_inventory.json`.

## 2. OCR configuration

| Setting | Value |
|---|---|
| Engine | Tesseract 5.4.0 (via pytesseract 0.3.13) |
| Language | `eng` |
| Page segmentation | `--psm 1` (auto with OSD) |
| Render DPI | 300 (zoom 4.167×) |
| Renderer | PyMuPDF (fitz) 2.2 |
| Run time | 38.26 s total (5.10–6.44 s per page) |
| Script | `evaluations/mark5_15_kb/phase3_5_pilot.py` |
| Output | `data/processed/ocr/SRC-CT601-044/` (page PNGs, per-page `.txt`, `ocr_output.json`, `provenance.json`) |

## 3. Per-page results

| Page | Chars | Words | Avg conf | Time (s) | Quality tier | Visual note |
|---|---|---|---|---|---|---|
| 1 | 706 | 155 | 37.8 | 5.98 | OK | Handwritten lecture notes; legible to a human |
| 2 | 1168 | 247 | 40.2 | 6.44 | HIGH (char count) / LOW (accuracy) | Handwritten, dense |
| 3 | 556 | 134 | 44.4 | 5.10 | OK | Movie-ontology diagram/table |
| 4 | 480 | 98 | 42.6 | 5.57 | OK | Ontologies/OWL/RDF notes |
| 5 | 1011 | 237 | 41.2 | 6.17 | HIGH (char count) / LOW (accuracy) | Cognitive/semantic-web notes |
| 6 | 713 | 164 | 36.2 | 5.10 | OK | RDF/OWL examples, `grandson`/`father` |
| 7 | 9 | 3 | 56.7 | 3.87 | **FAILED** | Source page is essentially blank; only "y 0 ber" captured |

**Char-count tiers** (per plan): HIGH > 800, OK 300–800, LOW < 300, FAILED = 0. Page 7 is a functional failure. Pages 2 and 5 clear 800 chars but the text is heavily garbled, so char count overstates their real quality.

## 4. Representative extraction examples

Compared against the original 300 DPI renderings, which I inspected visually.

**Page 1** — original is a legible handwritten page titled "Knowledge Engineering / Ontology," reading roughly: *"Knowledge Engineering is the process of acquiring knowledge from human experts and representing it in a machine-understandable form. Ontology is a branch of philosophy dealing with types of entities."* OCR produced:

```
1. Knowledge Engineering
Rnovy ledy, eny:nech ny -> a precess ob tchiny knwlnlge fomn human
experts and repressnting it in such a way that a computer system con
understand ond use it to pertorm lasks.
Ontology
Ontology is a branchof phlosoply dealing with types of entity.
```

Recognizable, but many words are corrupted ("process"→"precess", "acquiring"→"tchiny", "philosophy"→"phlosoply"). A retrieval system indexing "acquiring knowledge" would not match this page.

**Page 6** — original shows RDF/OWL relationship examples with "grandson" and "father". OCR produced:

```
RDF (Peso Oeseur odio fenanenvork)
OWL (web ontolo 1 beck ok a
- grandso of
- falterof
```

"grandson of" → "grandso of", "father of" → "falterof". The RDF and OWL acronyms survive, which gives usable topic tags, but the relationship vocabulary is unreliable.

**Page 7** — the source page is nearly blank; OCR returned only `y 0 ber`. This is expected (nothing to extract), not a tooling error.

## 5. Known limitations

1. **Source is handwritten.** Tesseract's `eng` model is trained on printed text; on handwriting its accuracy drops dramatically (avg confidence ~40% vs. 80–95% typical for clean print).
2. **Sentence-level accuracy is poor.** Topic keywords (Ontology, OWL, RDF, Semantic Web, Knowledge Engineering) are partly recoverable, but full sentences are garbled and unreliable.
3. **Layout is lost.** Reading order is fragmented, especially on pages with diagrams/tables (pages 3 and 6).
4. **Confidence under-detects some failures.** Page 7 reports 56.7% confidence on 3 words — high per-word confidence on a page that yields nothing useful. Confidence alone can't gate quality here.
5. **`--psm 1` may be suboptimal** for handwritten blocks; other PSM modes or a handwriting-capable engine were not tested (out of pilot scope).

## 6. Recommendation

**FAIL for automated knowledge-base ingestion.**

The OCR output from this pilot is not accurate enough to feed RYUKAI's retrieval pipeline. Confidence (~40%) and visual inspection agree that sentence-level text is too garbled to index reliably, and one page yielded nothing.

**What this pilot does show:**
- The end-to-end pipeline (render → OCR → save artifacts → provenance) works correctly and reproducibly on a single document.
- Topic-level signals are partially recoverable, enough for coarse classification/routing in principle.
- The 14-PDF / 313-page batch is estimated at roughly 35 minutes of OCR at this per-page rate — the bottleneck is accuracy, not throughput.

**Before any batch run, the engine problem must be solved.** Options (not tested here): a handwriting-capable OCR engine, cloud OCR, or manual transcription for high-value notes. Running the batch with the current `eng` configuration would produce large volumes of unusable text.

## 7. What was tested vs. unverified

**Tested:** SRC-CT601-044 only — SHA verified, 7/7 pages rendered at 300 DPI, OCR'd with `eng --psm 1`, artifacts and provenance written, output compared visually against original renderings.

**Not tested / unverified:** all other source PDFs; alternative PSM modes or OCR engines; the full 14-PDF batch; integration of OCR text into the docstore or retrieval pipeline; effect on benchmark accuracy. No index, retrieval logic, frontend, or existing source data was modified. No git commit, push, or tag was made.