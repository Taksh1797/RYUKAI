"""Mark 5.15 Phase 3.5 — OCR Pilot for SRC-CT601-044 only.

Renders each PDF page to PNG (PyMuPDF), runs Tesseract (eng) per page,
saves per-page text + confidence to a standalone artifact dir. Originals
are never modified; docstore and manifest are untouched.
"""
import json
import time
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

SRC_ID = "SRC-CT601-044"
PDF_PATH = Path("data/import/CT601-N/ARTIFICIAL INTELLIGENCE/AI ch 5 doc.pdf")
SHA256 = "e870b846106f3c64534a5136e894f5c13e450f9e6f2e181d2dfaa626660e1083"
OUT_DIR = Path("data/processed/ocr") / SRC_ID
PAGES_DIR = OUT_DIR / "pages"
DPI = 300
TESS_CONFIG = "--psm 1 -l eng"  # psm 1 = auto page segmentation with OSD
ZOOM = DPI / 72.0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PAGES_DIR.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(PDF_PATH)
    page_count = doc.page_count
    print(f"[{SRC_ID}] page_count={page_count} dpi={DPI}")

    provenance = {
        "source_id": SRC_ID,
        "pdf_path": str(PDF_PATH),
        "sha256": SHA256,
        "page_count": page_count,
        "engine": "tesseract",
        "engine_version": pytesseract.get_tesseract_version().__str__(),
        "language": "eng",
        "psm": 1,
        "dpi": DPI,
        "zoom": ZOOM,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pages": [],
    }

    total_start = time.perf_counter()
    for i in range(page_count):
        page_no = i + 1
        t0 = time.perf_counter()

        # Render page to PNG
        page = doc.load_page(i)
        mat = pymupdf.Matrix(ZOOM, ZOOM)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        png_path = PAGES_DIR / f"page_{page_no:03d}.png"
        pix.save(str(png_path))

        # Run OCR with confidence data
        tsv = pytesseract.image_to_data(Image.open(png_path), config=TESS_CONFIG)
        text = pytesseract.image_to_string(Image.open(png_path), config=TESS_CONFIG)

        # Compute confidence from TSV
        confs = []
        for line in tsv.splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) >= 11 and parts[10].strip() and parts[10] != "-1":
                try:
                    confs.append(float(parts[10]))
                except ValueError:
                    pass
        avg_conf = sum(confs) / len(confs) if confs else 0.0

        elapsed = time.perf_counter() - t0
        char_count = len(text)
        non_ws = sum(1 for c in text if not c.isspace())
        page_record = {
            "page_no": page_no,
            "char_count": char_count,
            "non_ws_count": non_ws,
            "word_count": len(text.split()),
            "avg_conf": round(avg_conf, 2),
            "word_count_conf": len(confs),
            "ocr_seconds": round(elapsed, 3),
            "png_path": str(png_path.relative_to(OUT_DIR)),
        }
        provenance["pages"].append(page_record)
        print(f"  page {page_no}: chars={char_count} words={len(text.split())} "
              f"conf={avg_conf:.1f} time={elapsed:.2f}s")

        # Save per-page OCR text
        (OUT_DIR / f"page_{page_no:03d}.txt").write_text(text, encoding="utf-8")

    total_elapsed = time.perf_counter() - total_start
    provenance["total_seconds"] = round(total_elapsed, 3)
    provenance["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    provenance["ocr_output_json"] = "ocr_output.json"

    # Save full OCR text as JSON with per-page array
    pages_text = []
    for i in range(page_count):
        pno = i + 1
        pages_text.append({
            "page_no": pno,
            "text": (OUT_DIR / f"page_{pno:03d}.txt").read_text(encoding="utf-8"),
        })
    (OUT_DIR / "ocr_output.json").write_text(
        json.dumps({"source_id": SRC_ID, "sha256": SHA256, "pages": pages_text},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    (OUT_DIR / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{SRC_ID}] total={total_elapsed:.2f}s artifacts={OUT_DIR}")


if __name__ == "__main__":
    main()