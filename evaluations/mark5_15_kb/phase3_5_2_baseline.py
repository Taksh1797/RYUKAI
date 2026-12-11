"""Phase 3.5.2 — Render 8 test pages and run Tesseract baseline.
Read-only w.r.t. sources. Output to isolated experiment dir.
"""
import fitz  # PyMuPDF
from pathlib import Path
import pytesseract
from PIL import Image
import time, json, sys

SRC = Path("data/import/CT601-N/ARTIFICIAL INTELLIGENCE")
OUT = Path("data/processed/ocr/_eval352")
(OUT / "renders").mkdir(parents=True, exist_ok=True)
(OUT / "tesseract").mkdir(parents=True, exist_ok=True)

# (doc_key, source_id, filename, [page_numbers_1based])
TESTS = [
    ("printed", "SRC-CT601-057", "artificial-intelligence-by-rich-and-knight.pdf", [1, 2, 3, 4, 5]),
    ("handwritten", "SRC-CT601-054", "PROF.Deepali Jain  [AI] (UNIT-1).pdf", [1, 2, 3]),
]

ZOOM = 300 / 72.0
TESS_CONFIG = "--psm 1 -l eng"


def main():
    results = []
    for doc_key, sid, fname, pages in TESTS:
        path = SRC / fname
        if not path.exists():
            print(f"MISSING {sid} {fname}")
            continue
        doc = fitz.open(path)
        print(f"{sid} {fname[:45]} total_pages={doc.page_count}")
        for p in pages:  # 1-based
            pg = doc[p - 1]
            pix = pg.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM))
            png = OUT / "renders" / f"{sid}_p{p:03d}.png"
            pix.save(png)
            # Tesseract baseline
            t0 = time.time()
            img = Image.open(png)
            text = pytesseract.image_to_string(img, config=TESS_CONFIG)
            dt = time.time() - t0
            txtfile = OUT / "tesseract" / f"{sid}_p{p:03d}.txt"
            txtfile.write_text(text, encoding="utf-8")
            nchar = len(text.strip())
            results.append({
                "doc_key": doc_key, "source_id": sid, "page": p,
                "png": str(png), "engine": "tesseract", "version": "5.4.0",
                "config": TESS_CONFIG, "render_dpi": 300,
                "chars": nchar, "seconds": round(dt, 2),
            })
            print(f"  p{p}: chars={nchar} time={dt:.2f}s")
        doc.close()

    (OUT / "tesseract_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nTesseract baseline done: {len(results)} pages")


if __name__ == "__main__":
    main()