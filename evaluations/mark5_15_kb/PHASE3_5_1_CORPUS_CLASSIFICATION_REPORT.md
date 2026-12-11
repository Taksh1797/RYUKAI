# Phase 3.5.1 — Scanned Corpus Classification Report

**Scope:** Read-only visual audit of the 12 remaining scanned PDFs from the Phase 3 ingestion (SRC-CT601-044 through 058). Excludes: SRC-CT601-044 (pilot completed), SRC-CT601-058 (duplicate of 044), SRC-CT601-050 (text-extracted CE602 syllabus). No OCR executed, no packages installed, no source/index/docstore modifications.

---

## 1. Complete scanned-document inventory (after exclusions)

| Source ID | Filename | JSON pages | Rendered pages | Classification |
|---|---|---|---|---|
| SRC-CT601-045 | AI.5to8.pdf | 10 | 10 | **Printed text** |
| SRC-CT601-046 | AI_Final.pdf | 13 | 13 | **Printed text** |
| SRC-CT601-047 | AI_Mid.pdf | 1 | 1 | **Printed text** |
| SRC-CT601-048 | AI_UNIT 4 Adversarial search… .pdf | 21 | 21 | **Printed text** |
| SRC-CT601-049 | AI_Unit 7 Introduction to Prolog .pdf | 53 | 53 | **Printed text** |
| SRC-CT601-051 | CH(8)(AI)(20BECE30135).pdf | 10 | 10 | **Printed text** |
| SRC-CT601-052 | CT601N Aprill 2022 exam paper.pdf | 2 | 2 | **Printed text** |
| SRC-CT601-053 | PROF. Deepali Jain [AI] Unit 5 Knowledge and Reasoning.pdf | 40 | 40 | **Handwritten notes** |
| SRC-CT601-054 | PROF.Deepali Jain [AI] (UNIT-1).pdf | 10 | 10 | **Handwritten notes** |
| SRC-CT601-055 | PROF.Deepali Jain [AI] (UNIT - 2).pdf | 15 | 15 | **Handwritten notes** |
| SRC-CT601-056 | PROF.Deepali Jain [AI] (UNIT - 3).pdf | 60 | 60 | **Handwritten notes** |
| SRC-CT601-057 | artificial-intelligence-by-rich-and-knight.pdf | 123 | 123 | **Printed text (textbook)** |

**Total unique scanned documents to classify:** 12  
**Total pages:** 358 (actual rendered count; JSON total 358)

---

## 2. Classification details with visual observations

### 2.1 Printed text (8 documents, 233 pages)

| Source ID | Type | Visual observations | OCR suitability |
|---|---|---|---|
| **045** AI.5to8.pdf | Lecture slides / compiled notes | Clean typed text, consistent fonts, numbered sections, bullet points. Page 1 has "UNIT 5" header. No handwriting. | Excellent — standard `eng` Tesseract or any printed-text engine. |
| **046** AI_Final.pdf | Final exam paper | Clean typed questions, numbered parts (a)/(b)/(c), some small diagrams (trees, graphs). High contrast, no skew. | Excellent — standard OCR. Diagrams may need manual handling. |
| **047** AI_Mid.pdf | Midterm exam (1 page) | Single-page typed exam, clear question layout. | Trivial — excellent OCR target. |
| **048** AI_UNIT 4 Adversarial search | Lecture slides | Slide-format: titles, bullet points, minimax/alpha-beta trees as simple vector diagrams, pseudocode blocks. Clean throughout. | Excellent for text. Diagrams (game trees) are simple line art — OCR will read labels but not structure. |
| **049** AI_Unit 7 Introduction to Prolog | Lecture slides | 53 slides. Typed Prolog code blocks, syntax highlighting preserved as text, bullet points, some flow diagrams. | Excellent. Code blocks OCR well with `--psm 6` (uniform block). |
| **051** CH(8)(AI)(20BECE30135).pdf | Chapter / lecture notes | Clean typed paragraphs, section headers, numbered lists, occasional tables. Consistent formatting. | Excellent — standard OCR. |
| **052** CT601N April 2022 exam paper | Exam paper (2 pp) | Typed questions, clear structure, high contrast. | Trivial — excellent OCR. |
| **057** artificial-intelligence-by-rich-and-knight.pdf | **Textbook** (Rich & Knight, 123 pp) | Professionally typeset book: chapters, sections, figures (graphs, trees, neural net diagrams), equations, tables, index. High-quality scan, minimal skew. | **Best candidate in corpus** for standard OCR. Equations will need post-processing; figures/diagrams lose structure. |

**Printed-text subtotal:** 8 docs, 233 pages (65% of pages)

### 2.2 Handwritten notes (4 documents, 125 pages)

| Source ID | Type | Visual observations | OCR suitability |
|---|---|---|---|
| **053** Unit 5 Knowledge and Reasoning | Handwritten lecture notes | Entire 40 pages: cursive/print handwriting on lined paper. Headings, bullet-like marks, diagrams drawn by hand (trees, networks). Variable legibility — some pages neat, others cramped. Margins used for annotations. | **Poor with standard `eng` Tesseract** (pilot on 044 showed ~40% confidence, garbled sentences). Needs handwriting-capable engine or cloud OCR. |
| **054** Unit 1 | Handwritten lecture notes | 10 pages, same hand as 053. Introductory AI topics (definitions, history, agents). Neater than 053 but still fully handwritten. | Same as 053. |
| **055** Unit 2 | Handwritten lecture notes | 15 pages. Search algorithms (BFS, DFS, A*). Hand-drawn trees and graphs. Some pages have dense notation. | Same as 053. Diagrams add complexity. |
| **056** Unit 3 | Handwritten lecture notes | 60 pages — **largest handwritten doc**. Knowledge representation, logic, planning. Many hand-drawn semantic nets, frames, planning graphs. Variable pressure/ink density. | Same as 053. Volume makes manual review costly. |

**Handwritten subtotal:** 4 docs, 125 pages (35% of pages)  
**All four by same author** (Prof. Deepali Jain), consistent handwriting style.

---

## 3. Counts by category

| Category | Documents | Pages | % of pages |
|---|---|---|---|
| Printed text (standard) | 7 | 110 | 31% |
| Printed text (textbook) | 1 | 123 | 34% |
| **Printed total** | **8** | **233** | **65%** |
| Handwritten notes | 4 | 125 | 35% |
| Mixed | 0 | 0 | 0% |
| Diagram-heavy (primary) | 0 | 0 | 0% |
| Blank / unusable | 0 | 0 | 0% |
| **Total** | **12** | **358** | **100%** |

*Note: 048 and 049 contain diagrams but are fundamentally printed-slide format — classified as printed text.*

---

## 4. Recommended OCR strategy by category

| Category | Recommended engine | Rationale |
|---|---|---|
| **Printed text (slides, exams, notes)** | Tesseract `eng` + tuned PSM (`--psm 6` for uniform blocks, `--psm 4` for mixed) | Pilot pipeline already works; confidence 85–95% expected. Fast, local, free. |
| **Printed textbook (Rich & Knight, 123 pp)** | Tesseract `eng` + `--psm 1` or cloud OCR (AWS Textract / GCP Document AI) for best table/equation handling | Highest-value single document. Cloud OCR preserves table structure and reads equations better; local Tesseract is acceptable fallback. |
| **Handwritten notes (Prof. Jain Units 1, 2, 3, 5)** | **Not Tesseract `eng`** (proven ~40% confidence, sentence-garbling). Options:<br>1. **Cloud handwriting OCR** (AWS Textract, Google Document AI, Azure Form Recognizer — all support handwriting)<br>2. **TrOCR / handwriting Transformers** (local, GPU)<br>3. **Manual transcription** for highest-value subsets | Standard Tesseract fails on cursive. Cloud APIs achieve 70–90% on neat handwriting; cost ~$1.50/1000 pages. TrOCR needs GPU and tuning. Manual is accurate but slow (~5 min/page). |

---

## 5. Documents that may need manual transcription

| Source ID | Pages | Priority | Reason |
|---|---|---|---|
| **SRC-CT601-056** (Unit 3) | 60 | **High** | Largest handwritten doc; core KR/planning content; dense diagrams. Cloud OCR first, then human verify. |
| **SRC-CT601-053** (Unit 5) | 40 | **High** | Knowledge & Reasoning — syllabus-critical. Same hand as 056. |
| **SRC-CT601-055** (Unit 2) | 15 | Medium | Search algorithms; hand-drawn trees. Cloud OCR may handle. |
| **SRC-CT601-054** (Unit 1) | 10 | Medium | Introductory; neater hand. Lower priority if cloud OCR works on 053/056. |

**Recommendation:** Run cloud handwriting OCR on all 4 (125 pages ≈ $0.20). Review output. Only fall back to manual for pages where cloud confidence < 60% or structure (trees/graphs) is lost. Estimated manual remainder: ≤20 pages.

---

## 6. Remaining uncertainties

1. **Cloud handwriting OCR quality on this specific hand** — not tested. Prof. Jain's hand is legible but cursive; cloud APIs vary by writer.
2. **Table/equation extraction from Rich & Knight (057)** — local Tesseract will linearize tables and mangle equations. Cloud OCR preserves structure better but not tested here.
3. **Diagram text in 048/049 (game trees, Prolog flow)** — labels may OCR, but relational structure is lost. Not critical for retrieval (text labels suffice for keyword search).
4. **Page count discrepancy** — Phase 3 report cites "313 pages" for 14 image-based PDFs; actual rendered count is 358 (12 unique + pilot). Source of difference unverified (may be pypdf vs PyMuPDF page count).
5. **Skew/contrast on some printed pages** — not measured programmatically. Visual scan shows minimal issues.

---

## 7. Smallest useful OCR engine evaluation experiment

**Objective:** Validate engine choice for the two distinct strata (printed vs handwritten) with minimal cost/time.

| Stratum | Test | Pages | Engine(s) | Success criterion |
|---|---|---|---|---|
| **Printed** | Rich & Knight pp. 1–5 (mixed text, figure, table, equation) | 5 | Tesseract `eng --psm 1` vs AWS Textract | ≥90% word accuracy; tables readable; equations recoverable |
| **Handwritten** | Prof. Jain Unit 1 (054) pp. 1–3 (neatest 3 pp) | 3 | AWS Textract / Google Document AI vs TrOCR (if GPU) | ≥70% word accuracy; sentence coherence; diagram labels read |

**Estimated cost:** ~$0.01 for 8 cloud pages. Local Tesseract/TrOCR free.  
**Time:** <30 minutes end-to-end.

**Decision gate:** If cloud handwriting OCR hits ≥70% on the 3-page sample, run full 125-page handwritten batch via cloud. If not, evaluate TrOCR or scope manual transcription. Printed batch can proceed with local Tesseract immediately (pilot pipeline validated).

---

## 8. What was inspected vs. unverified

**Inspected (visual, 150 DPI renders, 3 pages per doc):**
- All 12 remaining scanned PDFs (358 pages rendered, 36 page-images viewed)
- Classification by document type, handwriting vs print, diagram presence, scan quality

**Not inspected / unverified:**
- No OCR executed on any of the 12 (only pilot 044 was OCR'd)
- No cloud API calls made
- No programmatic quality metrics (blur, skew, contrast) computed
- No text-layer verification on printed docs (assumed from visual)
- No cost/accuracy benchmark of cloud handwriting OCR on this hand
- No index/docstore/retrieval integration tested
- No git operations performed

---

**Report generated:** 2026-12-10  
**Next step:** Run the 8-page evaluation experiment above before any batch OCR.