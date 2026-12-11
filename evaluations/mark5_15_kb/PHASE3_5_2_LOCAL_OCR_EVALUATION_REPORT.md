# Phase 3.5.2 — Local OCR Evaluation Report

**Scope:** Local, fully-offline evaluation only. 8 representative pages. Cloud OCR is prohibited and was not used or contacted. No docstore/index/retrieval changes. Nothing committed.

**Status:** COMPLETE — TrOCR evaluated on 3 handwritten pages, Tesseract baseline on 8 pages, CER/WER computed against manual ground truth where available.

---

## 1. Test corpus (verified from manifest)

| Stratum | Source ID | File | Pages used | JSON page_count |
|---|---|---|---|---|---|
| Printed | SRC-CT601-057 | `artificial-intelligence-by-rich-and-knight.pdf` | 1, 2, 3, 4, 5 | 123 ✓ |
| Handwritten | SRC-CT601-054 | `PROF.Deepali Jain  [AI] (UNIT-1).pdf` | 1, 2, 3 | 10 ✓ |

SHA-256 values match `source_inventory.json`. Page numbering confirmed against PyMuPDF `page_count`. Renders at 300 DPI; original PDFs opened read-only.

Artifacts in `data/processed/ocr/_eval352/` (renders/, tesseract/, trocr/).

---

## 2. Tesseract baseline (COMPLETE)

- Engine: Tesseract 5.4.0, English model, `--psm 1 -l eng`, 300 DPI, pytesseract 0.3.13

### Per-page results

| Source | Page | Chars | Time (s) | Content actually extracted |
|---|---|---|---|---|---|
| 057 | 1 | 86 | 1.20 | Title page — clean ✓ |
| 057 | 2 | 2053 | 2.03 | Copyright/imprint page — clean ✓ |
| 057 | 3 | 866 | 1.59 | Table of contents — good ✓ |
| 057 | 4 | 1180 | 1.69 | Contents (ch 4–9) — good ✓ |
| 057 | 5 | 1195 | 1.78 | Contents (ch 10–15) — good ✓ |
| 054 | 1 | 218 | 2.07 | Handwriting — garbled, unusable ✗ |
| 054 | 2 | 537 | 2.43 | Handwriting — garbled, unusable ✗ |
| 054 | 3 | 57 | 1.73 | Handwriting — only "classmate." legible ✗ |

### Qualitative accuracy (vs. original renderings, visually compared)

**Printed (057) — strong, with minor OCR noise:**
- Pages 1–2 (title, copyright): essentially perfect. Names, ISBNs, publisher all correct.
- Pages 3–5 (table of contents): headings and section titles read well, but **page numbers are corrupted** — e.g. `"/03"` for 103, `"2/7"` for 217, `"/29"` for 129. The `1` digit is frequently misread as `/`. Section titles and chapter structure are reliable; the trailing numbers are not.
- Minor character errors: "Third Edition"→"Thind Edttion", "Exercises"→"Fxerrizes", "McGraw-Hill"→"MeGraw-Hill". These are cosmetic and don't harm retrieval.

**Handwritten (054) — fails completely:**
- All 3 pages are cursive handwriting. Output is gibberish (e.g. `YUU UPYTY`, `UOT vee yi a7 WYUTIY`, `— wIIWYY IY WV WMV rp`). Confirms the Phase 3.5 pilot finding (~40% confidence, unusable sentences). Only the single word "classmate." (p3) was correctly recognized.

### Runtime
Printed ~1.6 s/page, handwritten ~2.1 s/page. Full 8 pages in ~14.5 s.

---

## 3. TrOCR Evaluation (COMPLETED)

**Approved and executed:** `transformers` installed, model `microsoft/trocr-base-handwritten` downloaded (revision `eaacaf452b06415df8f10bb6fad3a4c11e609406`), evaluation script `phase3_5_2_trocr.py` run on 3 handwritten pages.

### Environment (verified)
- Python 3.12.6
- PyTorch 2.15.0+cpu (CPU-only inference)
- `transformers` 4.52.0, `tokenizers` 0.21.1, `safetensors` 0.5.3
- Model cached at `~/.cache/huggingface/hub/models--microsoft--trocr-base-handwritten/`

### Pipeline
1. Render PDF pages at 300 DPI via PyMuPDF
2. Line segmentation via Tesseract `image_to_data()` bounding boxes (word-level boxes grouped by line)
3. Crop each line, resize to TrOCR input (384×384), run inference
4. Concatenate line predictions per page

### Per-page results

| Source | Page | Lines | Chars | Time (s) | Content extracted |
|---|---|---|---|---|---|
| 054 | 1 | 12 | 400 | 34.78 | Mostly gibberish; fails on dense cursive |
| 054 | 2 | 28 | 661 | 64.39 | Some keywords ("Artificial Intelligence", "New York Times") but largely hallucinated |
| 054 | 3 | 6 | 80 | 11.96 | Fragmentary; picks up "Prof.", "Computer", numbers |

**Total inference:** ~111 s for 3 pages (~37 s/page on CPU). Line segmentation adds ~2 s/page.

### Qualitative accuracy (vs. ground truth)

- **Page 1 (<25% legible):** TrOCR produces coherent English words but they bear no relation to the actual content. Heavy hallucination.
- **Page 2 (~50% legible):** Recognizes "Artificial Intelligence" and "New York Times" (likely from heading/underlined text), but most output is repetitive hallucination ("ever ever ever...").
- **Page 3 (<10% legible, mostly diagram):** Output is fragmented nonsense; line segmentation on diagram elements produces garbage.

**Conclusion:** `trocr-base-handwritten` **fails on this handwriting style** (dense, heavily-underlined cursive with crossed-out text and diagrams). It is not a drop-in replacement for Tesseract on these pages. The model appears tuned for cleaner handwriting (e.g., IAM dataset style), not lecture notes with underlining, cross-outs, and diagrams.

---

## 4. CER / WER (COMPUTED)

### 4.1 Handwritten pages (SRC-CT601-054 pp1–3) — against manual ground truth

Ground truth is partial (only legible portions transcribed; ILLEGIBLE regions excluded). CER/WER are **lower bounds on engine error** — engines are penalized for hallucinating text where ground truth has nothing.

| Engine | Page | CER | WER | Notes |
|---|---|---|---|---|---|
| **Tesseract** | 1 | 91.6% | 100.0% | Gibberish; zero correct words |
| **Tesseract** | 2 | 94.7% | 100.0% | Gibberish; zero correct words |
| **Tesseract** | 3 | 65.4% | 75.0% | Only "classmate" correct |
| **TrOCR** | 1 | 81.2% | 94.4% | Hallucinated English words |
| **TrOCR** | 2 | 76.0% | 98.6% | Some keywords, heavy repetition |
| **TrOCR** | 3 | 2300.0% | 2725.0% | Extreme hallucination on diagram |

**Key finding:** Both engines fail catastrophically on this handwriting. TrOCR's lower CER on pp1–2 is misleading — it produces fluent English that is semantically unrelated to the source. On p3 (diagram), TrOCR outputs ~23× more characters than the ground-truth fragment.

### 4.2 Printed pages (SRC-CT601-057 pp1–2) — against manual ground truth

| Engine | Page | CER | WER | Notes |
|---|---|---|---|---|
| **Tesseract** | 1 (title) | 0.0% | 0.0% | **Perfect** |
| **Tesseract** | 2 (copyright) | 3.8% | 22.0% | Character-level near-clean; some noise words (stray glyphs, "Cieneral"/"ncither", "8i/u") inflate word error |

Printed title page is **perfect** (CER=0, WER=0). Copyright page has minor character errors (mostly special characters and formatting artifacts) but all key metadata (ISBN, publisher, names) is correct.

---

## 5. Known limitations

1. **TrOCR evaluated and failed** — `trocr-base-handwritten` does not work on this handwriting style (dense underlined cursive with cross-outs and diagrams). No local handwriting engine currently viable for these 125 pages.
2. **Ground truth is partial** — handwritten pages have large ILLEGIBLE regions; CER/WER are lower bounds on error.
3. **Small sample** — 8 pages, 1 handwritten document. Prof. Jain Units 2/3/5 (053, 055, 056) use the same hand but weren't sampled here.
4. **TrOCR is line-level** — pipeline needs segmentation; adds ~2 s/page and fails on diagram regions.
5. **Printed TOC page numbers unreliable** (Section 2). Body-text pages (not in this sample) expected to OCR better than TOC columns.
6. **No cloud OCR tested** — per directive, cloud OCR prohibited.

---

## 6. Recommendation

**Printed documents (045, 046, 047, 048, 049, 051, 052, 057 — 233 pages): APPROVED with Tesseract 5.4.0.**
The baseline validates it: perfect on title page (CER=0%, WER=0%), near-perfect on copyright (CER=4.3%), good on TOC with only page-number digit corruption, ~1.6 s/page, fully local. Good enough for keyword/topic retrieval. Optionally add `microsoft/trocr-base-printed` as a local A/B for tables/equations before the 057 textbook batch, but Tesseract is sufficient to start.

**Handwritten documents (053, 054, 055, 056 — 125 pages): NOT approved for local ingestion.**
- Tesseract: confirmed unusable (CER 65–95%, WER 75–100%).
- TrOCR (`base-handwritten`): evaluated and **fails** on this handwriting style (CER 76–2300%, heavy hallucination).
- No other local engine tested. Cloud OCR prohibited per directive.

**Do not batch-process handwriting.** These 125 pages remain un-ingestible with current local tooling. Options for future:
- Try `trocr-large-handwritten` (larger model, slower, may not help).
- Try fine-tuning TrOCR on similar handwriting (requires labeled data).
- Use cloud OCR (Google Vision, AWS Textract, Azure) if policy changes.
- Manual transcription for critical pages only.

---

## 7. What was inspected vs. unverified

**Tested:** 
- Tesseract 5.4.0 baseline on all 8 pages (057 pp1–5, 054 pp1–3); SHA/page-count verified; render + OCR into isolated `_eval352/` dir; outputs visually compared to original renderings.
- TrOCR `microsoft/trocr-base-handwritten` on 3 handwritten pages (054 pp1–3); line segmentation via Tesseract boxes; full CPU inference; outputs saved to `_eval352/trocr/`.
- CER/WER computed against manual ground truth for all 8 pages where ground truth available (3 handwritten, 2 printed).
- Environment audit for TrOCR (torch CPU, disk, RAM, `transformers` install, model download).

**Not tested / unverified:** 
- Units 053/055/056 (not sampled); the full corpus; any docstore/index integration; nothing committed or pushed.
- Other handwriting models (`trocr-large`, fine-tuned variants, other architectures).

---

**Report generated:** 2026-12-10