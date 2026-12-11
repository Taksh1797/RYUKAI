#!/usr/bin/env python
# Phase 3.5.3 — Printed-Only OCR Batch
# Processes 8 approved printed sources with Tesseract 5.4.0.
# Reads original PDFs read-only; writes OCR text to an isolated artifact dir.

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import fitz  # PyMuPDF
import pytesseract
from pytesseract import Output

# --- Configuration ---
INVENTORY = "evaluations/mark5_15_kb/source_inventory.json"
PDF_ROOT = "data/import/CT601-N/ARTIFICIAL INTELLIGENCE"
ART_DIR = "data/processed/ocr/_batch353"
MANIFEST_OUT = "evaluations/mark5_15_kb/phase3_5_3_batch_manifest.json"

APPROVED = [
    "SRC-CT601-045", "SRC-CT601-046", "SRC-CT601-047", "SRC-CT601-048",
    "SRC-CT601-049", "SRC-CT601-051", "SRC-CT601-052", "SRC-CT601-057",
]
TESSERACT_VERSION = pytesseract.get_tesseract_version()
LANG = "eng"
DPI = 300
PSM = 1  # same tested config as phase 3.5.2 baseline
SHORT_PAGE_THRESHOLD = 50  # chars below this = suspiciously short, flagged

# --- Helpers ---


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ocr_page_with_confidence(image):
    """Run Tesseract page OCR, return (text, mean_confidence or None)."""
    data = pytesseract.image_to_data(
        image, lang=LANG, config=f"--psm {PSM}", output_type=Output.DICT
    )
    text = pytesseract.image_to_string(image, lang=LANG, config=f"--psm {PSM}")
    confs = [c for c in data["conf"] if c is not None and int(c) >= 0]
    mean_conf = sum(confs) / len(confs) if confs else None
    return text, mean_conf


def main():
    print(f"Phase 3.5.3 printed OCR batch — started {utc_now_iso()}")
    print(f"Tesseract {TESSERACT_VERSION}, lang={LANG}, psm={PSM}, dpi={DPI}\n")

    # Load inventory and index by source_id
    with open(INVENTORY, "r", encoding="utf-8") as f:
        inv = {s["source_id"]: s for s in json.load(f)}

    os.makedirs(ART_DIR, exist_ok=True)

    manifest = {
        "batch": "phase3_5_3_printed_ocr",
        "started_utc": utc_now_iso(),
        "engine": f"Tesseract {TESSERACT_VERSION}",
        "config": {"lang": LANG, "psm": PSM, "dpi": DPI},
        "short_page_threshold": SHORT_PAGE_THRESHOLD,
        "documents": [],
    }

    grand_pages = 0
    grand_errors = 0
    t0 = time.time()

    for sid in APPROVED:
        s = inv.get(sid)
        if s is None:
            print(f"STOP: {sid} not in inventory.")
            sys.exit(1)
        if s["page_count"] != s["page_count"]:  # sanity
            sys.exit(1)

        pdf_path = os.path.join(PDF_ROOT, s["filename"])
        if not os.path.exists(pdf_path):
            print(f"STOP: {sid} PDF not found: {pdf_path}")
            sys.exit(1)

        # Verify hash against registry before processing
        actual_sha = sha256_file(pdf_path)
        hash_ok = actual_sha == s["sha256"]
        print(f"[{sid}] {s['filename']}")
        print(f"    sha256 verified: {hash_ok}")
        if not hash_ok:
            print(f"    STOP: hash mismatch. registry={s['sha256']} actual={actual_sha}")
            sys.exit(1)

        # Open read-only
        doc = fitz.open(pdf_path)
        if doc.page_count != s["page_count"]:
            print(
                f"    STOP: page_count mismatch. registry={s['page_count']} "
                f"actual={doc.page_count}"
            )
            sys.exit(1)

        out_dir = os.path.join(ART_DIR, sid)
        os.makedirs(out_dir, exist_ok=True)

        doc_entry = {
            "source_id": sid,
            "filename": s["filename"],
            "sha256": actual_sha,
            "page_count": doc.page_count,
            "pages": [],
            "errors": [],
            "short_pages": [],
            "empty_pages": [],
            "doc_time_s": 0.0,
        }

        t_doc = time.time()
        for pno in range(doc.page_count):
            page = doc[pno]
            try:
                pix = page.get_pixmap(dpi=DPI)
                image = pix_to_pil(pix)
                text, mean_conf = ocr_page_with_confidence(image)
                text = text.strip()
                nchars = len(text)

                page_entry = {
                    "page": pno + 1,  # preserve 1-based original numbering
                    "chars": nchars,
                    "mean_conf": round(mean_conf, 2) if mean_conf is not None else None,
                    "status": "ok",
                }

                # Flag suspicious pages (do not discard)
                if nchars == 0:
                    page_entry["status"] = "empty"
                    doc_entry["empty_pages"].append(pno + 1)
                elif nchars < SHORT_PAGE_THRESHOLD:
                    page_entry["status"] = "short"
                    doc_entry["short_pages"].append(pno + 1)

                # Save per-page text
                txt_path = os.path.join(out_dir, f"p{pno + 1:03d}.txt")
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(text)

                doc_entry["pages"].append(page_entry)
                grand_pages += 1
            except Exception as e:
                err = f"{sid} page {pno + 1}: {type(e).__name__}: {e}"
                doc_entry["errors"].append(err)
                doc_entry["pages"].append(
                    {"page": pno + 1, "status": "error", "error": err}
                )
                grand_errors += 1
                print(f"    ERROR page {pno + 1}: {e}")

        doc_entry["doc_time_s"] = round(time.time() - t_doc, 2)
        doc.close()
        manifest["documents"].append(doc_entry)

        n_ok = sum(1 for p in doc_entry["pages"] if p.get("status") == "ok")
        n_short = len(doc_entry["short_pages"])
        n_empty = len(doc_entry["empty_pages"])
        n_err = len(doc_entry["errors"])
        print(
            f"    processed {doc_entry['page_count']} pages, "
            f"ok={n_ok} short={n_short} "
            f"empty={n_empty} err={n_err} "
            f"in {doc_entry['doc_time_s']}s"
        )

    manifest["total_pages_processed"] = grand_pages
    manifest["total_errors"] = grand_errors
    manifest["total_runtime_s"] = round(time.time() - t0, 2)
    manifest["completed_utc"] = utc_now_iso()

    with open(MANIFEST_OUT, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDONE. {grand_pages} pages, {grand_errors} errors, "
          f"{manifest['total_runtime_s']}s")
    print(f"Manifest: {MANIFEST_OUT}")
    print(f"Artifacts: {ART_DIR}/")


def pix_to_pil(pix):
    from PIL import Image
    import io
    return Image.open(io.BytesIO(pix.tobytes("png")))


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
