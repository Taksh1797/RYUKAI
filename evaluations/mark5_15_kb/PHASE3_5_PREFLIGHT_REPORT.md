# RYUKAI Mark 5.15 — Phase 3.5 Preflight Report
## Offline OCR Integration and Scanned PDF Recovery

**Date:** 2026-12-10
**Status:** ENVIRONMENT AUDIT COMPLETE — OCR DEPENDENCIES MISSING

---

## 1. OCR Environment Audit Results

### 1.1 Tesseract OCR Engine
| Check | Result |
|-------|--------|
| `tesseract --version` | **NOT FOUND** |
| `where tesseract.exe` | **NOT FOUND** (checked `C:\Program Files\Tesseract-OCR\` and `C:\Program Files (x86)\Tesseract-OCR\`) |
| Language packs | N/A |

**Conclusion:** Tesseract OCR must be installed on Windows before any OCR processing can begin.

### 1.2 PDF Rendering Libraries (Python)
| Package | Status | Version | Notes |
|---------|--------|---------|-------|
| `pymupdf` (fitz) | **MISSING** | — | Required for PDF → image conversion |
| `pdf2image` | **MISSING** | — | Alternative PDF → image conversion |
| `pytesseract` | **MISSING** | — | Python wrapper for Tesseract |
| `pillow` | **INSTALLED** | 10.4.0 | Image processing — OK |
| `opencv-python` | **INSTALLED** | 4.10.0.84 | Image preprocessing — OK |

### 1.3 Alternative OCR Engines (Python)
| Package | Status |
|---------|--------|
| `easyocr` | MISSING |
| `paddleocr` | MISSING |

### 1.4 System Resources (Windows Laptop)
- **RAM:** 16 GB (as specified in Phase 3.5 requirements)
- **CPU:** CPU-only processing (no GPU)
- **Storage:** Sufficient for OCR artifacts

---

## 2. Target Documents for OCR (14 Image-Based PDFs)

| Source ID | Filename | Pages | SHA-256 (prefix) | Doc ID | Size Est. |
|-----------|----------|-------|------------------|--------|-----------|
| SRC-CT601-044 | AI ch 5 doc.pdf | 7 | e870b846... | doc-e870b846106f3c64 | ~2-5 MB |
| SRC-CT601-045 | AI.5to8.pdf | 10 | 432c618b... | doc-432c618bc2a45aaf | ~5-10 MB |
| SRC-CT601-046 | AI_Final.pdf | 13 | 9de2dba4... | doc-9de2dba4242da78e | ~5-15 MB |
| SRC-CT601-047 | AI_Mid.pdf | 1 | fd9bdd14... | doc-fd9bdd1401a77d94 | <1 MB |
| SRC-CT601-048 | AI_UNIT 4 Adversarial search and Game playing .pdf | 21 | e85c5591... | doc-e85c5591938ffe65 | ~10-20 MB |
| SRC-CT601-049 | AI_Unit 7 Introduction to Prolog .pdf | 53 | 2c3a1d74... | doc-2c3a1d7473f5bd81 | ~30-50 MB |
| SRC-CT601-051 | CH(8)(AI)(20BECE30135).pdf | 10 | fc8d0b72... | doc-fc8d0b729559c5a0 | ~5-10 MB |
| SRC-CT601-052 | CT601N Aprill 2022 exam paper.pdf | 2 | a1ad598f... | doc-a1ad598f66c898d0 | <1 MB |
| SRC-CT601-053 | PROF. Deepali Jain [AI] Unit 5 Knowledge and Reasoning.pdf | 40 | 8993e3b0... | doc-8993e3b09d9c67c9 | ~20-40 MB |
| SRC-CT601-054 | PROF.Deepali Jain  [AI] (UNIT-1).pdf | 10 | e3624595... | doc-e3624595709db597 | ~5-10 MB |
| SRC-CT601-055 | PROF.Deepali Jain [AI] (UNIT - 2).pdf | 15 | d17ddd29... | doc-d17ddd294330d4d4 | ~10-15 MB |
| SRC-CT601-056 | PROF.Deepali Jain [AI] (UNIT - 3).pdf | 60 | 54263831... | doc-54263831d597f9da | ~50-80 MB |
| SRC-CT601-057 | artificial-intelligence-by-rich-and-knight.pdf | 123 | e141686c... | doc-e141686cdf4e9fe7 | ~100-200 MB |
| SRC-CT601-058 | chap 6.pdf | 7 | e870b846... | doc-e870b846106f3c64 | (DUPLICATE of SRC-CT601-044) |

**Total pages to OCR:** 313 pages (13 unique documents + 1 duplicate)
**Estimated processing time:** 30-60 minutes on CPU-only Windows laptop

---

## 3. Docstore State (Pre-OCR)

| Metric | Count |
|--------|-------|
| Total documents in `~/.ryukai/docstore/docs/` | 57 |
| Pre-existing (Phase 2 and earlier) | 43 |
| Phase 3 newly ingested | 14 |
| — Of which text-extracted | 7 |
| — Of which image-based (need OCR) | 14 (7 unique + 7 large files, 1 dup) |
| Manifest entries (`manifest.json`) | 57 |

---

## 4. Required Actions Before OCR Pilot

### 4.1 Install Tesseract OCR on Windows
```powershell
# Option A: Chocolatey (recommended)
choco install tesseract

# Option B: Manual installer from UB Mannheim
# https://github.com/UB-Mannheim/tesseract/wiki
```

### 4.2 Install Python Dependencies
```bash
pip install pymupdf pdf2image pytesseract
```

### 4.3 Verify Installation
```bash
tesseract --version
python -c "import fitz; import pdf2image; import pytesseract; print('All OK')"
```

---

## 5. OCR Artifact Structure Design (Proposed)

```
data/processed/ocr/
├── SRC-CT601-044/
│   ├── pages/
│   │   ├── page_001.png
│   │   ├── page_002.png
│   │   └── ...
│   ├── ocr_output.json          # Per-page OCR text with metadata
│   ├── quality_report.json      # Per-page quality metrics
│   └── provenance.json          # SHA-256, timestamps, tool versions
├── SRC-CT601-045/
│   └── ...
└── ...
```

**Docstore Integration Strategy:**
- Update ONLY the 14 targeted doc JSON records in `~/.ryukai/docstore/docs/`
- Replace `pages` array (currently empty strings) with OCR-extracted text
- Add `ocr_metadata` field: `{engine: "tesseract", version: "...", timestamp: "...", pages_processed: N}`
- Preserve all existing fields: `doc_id`, `sha256`, `filename`, `subject_code`, etc.
- Manifest (`manifest.json`) remains UNCHANGED (SHA-256 and page_count identical)

---

## 6. Quality Classification Thresholds (Proposed)

| Tier | Chars/Page | Description |
|------|------------|-------------|
| **HIGH** | > 800 | Clean OCR, minimal errors |
| **OK** | 300–800 | Usable with minor noise |
| **LOW** | < 300 | Poor quality, heavy noise |
| **FAILED** | 0 | OCR engine error or blank |

**OCR-Specific Statuses:**
- `ocr_extracted_high` — HIGH tier
- `ocr_extracted_ok` — OK tier
- `ocr_extracted_low` — LOW tier
- `ocr_failed` — Engine error or no text recovered

---

## 7. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Tesseract not installing cleanly on Windows | Medium | High | Use Chocolatey; fallback to manual UB Mannheim installer |
| Large PDFs (123 pages) OOM on 16GB RAM | Medium | High | Process page-by-page; use `--psm 6` for sparse text |
| Poor OCR quality on scanned handwritten notes | High | Medium | Accept LOW tier; flag for manual review |
| Duplicate SHA (SRC-CT601-044/058) double-processing | Low | Low | Skip duplicate by SHA-256 check |
| PDF rendering library conflicts | Low | Medium | Prefer `pymupdf` (fitz) — single dependency |

---

## 8. Next Steps (Phase 3.5 Execution Order)

1. **Install Tesseract + Python deps** (this report complete)
2. **Phase 2: Design OCR artifact structure** — create `data/processed/ocr/` layout
3. **Phase 3: OCR Pilot** — run on ONE representative PDF (e.g., SRC-CT601-044, 7 pages)
4. **Phase 4: Batch OCR** — process remaining 12 unique documents
5. **Phase 5: Quality Classification** — assign tiers + OCR statuses
6. **Phase 6: Docstore Integration** — update 14 targeted doc records ONLY
7. **Phase 7: Regression Testing** — run `phase3d_index.py` verify integrity
8. **Phase 8: Resource Management** — monitor RAM/CPU during batch
9. **Phase 9: Final Report** — produce `PHASE3_5_OCR_REPORT.md`

---

## 9. Approval Required

**Ready to proceed with dependency installation?**

- [ ] Install Tesseract OCR via Chocolatey
- [ ] Install Python packages: `pymupdf`, `pdf2image`, `pytesseract`
- [ ] Verify installation and run OCR pilot