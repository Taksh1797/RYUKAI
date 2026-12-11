"""Phase 3.5.2 Phase C — Run TrOCR base handwritten on 3 approved pages.
TrOCR is line-level; segment lines via Tesseract word boxes, crop, recognize.
Read-only w.r.t. sources. Output to isolated experiment dir.
"""
import fitz
from pathlib import Path
import pytesseract
from PIL import Image
import time, json

import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

SRC = Path("data/import/CT601-N/ARTIFICIAL INTELLIGENCE")
OUT = Path("data/processed/ocr/_eval352")
(OUT / "trocr").mkdir(parents=True, exist_ok=True)
RENDER = OUT / "renders"

PAGES = [("SRC-CT601-054", "PROF.Deepali Jain  [AI] (UNIT-1).pdf", [1, 2, 3])]

ZOOM = 300 / 72.0
MODEL = "microsoft/trocr-base-handwritten"


def segment_lines(img):
    """Use Tesseract word boxes to group words into lines, return cropped line images (top->bottom)."""
    data = pytesseract.image_to_data(img, config="--psm 1")
    lines = {}
    for row in data.splitlines()[1:]:
        parts = row.split("\t")
        if len(parts) < 12 or not parts[11].strip():
            continue
        key = (parts[2], parts[3], parts[4])  # block, par, line
        l, t, w, h = map(int, parts[6:10])
        lines.setdefault(key, []).append((l, t, w, h))
    boxes = []
    for key, words in lines.items():
        l = min(w_[0] for w_ in words)
        t = min(w_[1] for w_ in words)
        r = max(w_[0] + w_[2] for w_ in words)
        b = max(w_[1] + w_[3] for w_ in words)
        boxes.append((l, t, r, b))
    boxes.sort(key=lambda b: b[1])
    return boxes


def main():
    proc = TrOCRProcessor.from_pretrained(MODEL)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL)
    model.eval()
    rev = getattr(model.config, "_commit_hash", "unknown")
    print(f"model={MODEL} revision={rev}")

    results = []
    for sid, fname, pages in PAGES:
        doc = fitz.open(SRC / fname)
        for p in pages:
            png = RENDER / f"{sid}_p{p:03d}.png"
            img = Image.open(png).convert("RGB")
            t0 = time.time()
            boxes = segment_lines(img)
            line_texts = []
            for (l, t, r, b) in boxes:
                pad = 6
                crop = img.crop((max(0, l - pad), max(0, t - pad), r + pad, b + pad))
                pv = proc(images=crop, return_tensors="pt").pixel_values
                with torch.no_grad():
                    ids = model.generate(pv, max_new_tokens=64)
                line_texts.append(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
            dt = time.time() - t0
            text = "\n".join(line_texts)
            (OUT / "trocr" / f"{sid}_p{p:03d}.txt").write_text(text, encoding="utf-8")
            results.append({"source_id": sid, "page": p, "engine": "trocr-base-handwritten",
                            "revision": rev, "config": f"{MODEL}, line-seg via tesseract boxes, 300dpi",
                            "lines": len(line_texts), "chars": len(text.strip()), "seconds": round(dt, 2)})
            print(f"{sid} p{p}: lines={len(line_texts)} chars={len(text.strip())} time={dt:.2f}s")
        doc.close()

    (OUT / "trocr_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("TrOCR eval done")


if __name__ == "__main__":
    main()