"""Render representative pages from each remaining scanned PDF for visual classification.
Read-only w.r.t. sources: opens PDFs read-only, writes PNGs to a scratch dir.
"""
import fitz  # PyMuPDF
from pathlib import Path

SRC = Path("data/import/CT601-N/ARTIFICIAL INTELLIGENCE")
OUT = Path("data/processed/ocr/_classify_renders")
OUT.mkdir(parents=True, exist_ok=True)

# source_id -> (filename, page_count)
DOCS = {
    "SRC-CT601-045": ("AI.5to8.pdf", 10),
    "SRC-CT601-046": ("AI_Final.pdf", 13),
    "SRC-CT601-047": ("AI_Mid.pdf", 1),
    "SRC-CT601-048": ("AI_UNIT 4 Adversarial search and Game playing .pdf", 21),
    "SRC-CT601-049": ("AI_Unit 7 Introduction to Prolog .pdf", 53),
    "SRC-CT601-051": ("CH(8)(AI)(20BECE30135).pdf", 10),
    "SRC-CT601-052": ("CT601N Aprill 2022 exam paper.pdf", 2),
    "SRC-CT601-053": ("PROF. Deepali Jain [AI] Unit 5 Knowledge and Reasoning.pdf", 40),
    "SRC-CT601-054": ("PROF.Deepali Jain  [AI] (UNIT-1).pdf", 10),
    "SRC-CT601-055": ("PROF.Deepali Jain [AI] (UNIT - 2).pdf", 15),
    "SRC-CT601-056": ("PROF.Deepali Jain [AI] (UNIT - 3).pdf", 60),
    "SRC-CT601-057": ("artificial-intelligence-by-rich-and-knight.pdf", 123),
}

ZOOM = 150 / 72.0  # 150 DPI is plenty for visual classification


def pick_pages(n):
    """Choose up to 3 representative pages: first, middle, late."""
    if n == 1:
        return [0]
    if n <= 3:
        return list(range(n))
    return [0, n // 2, n - 1]


def main():
    for sid, (fname, n) in DOCS.items():
        path = SRC / fname
        if not path.exists():
            print(f"MISSING {sid} {fname}")
            continue
        doc = fitz.open(path)
        actual = doc.page_count
        pages = pick_pages(actual)
        made = []
        for p in pages:
            pg = doc[p]
            pix = pg.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM))
            outp = OUT / f"{sid}_p{p+1:03d}.png"
            pix.save(outp)
            made.append(f"p{p+1}")
        print(f"{sid} {fname[:40]:40s} pages={actual} rendered=[{','.join(made)}]")
        doc.close()


if __name__ == "__main__":
    main()