"""Phase 3.5.4: correct document_type / ocr_suitability for the 12 image-based CT601-N sources.

Adds two fields only to the 12 affected records; preserves all other fields and
all 58 records. Backs up the registry first. Writes a validation summary.
"""
import json, shutil
from pathlib import Path

REG = Path("source_inventory.json")

# Corrected classification from Phase 3.5.3 visual QA + Phase 3.5.2 handwritten eval.
CLEAN_PRINT = {"SRC-CT601-046", "SRC-CT601-047", "SRC-CT601-052", "SRC-CT601-057"}
HANDWRITTEN_SLIDES = {"SRC-CT601-045", "SRC-CT601-048", "SRC-CT601-049", "SRC-CT601-051"}
HANDWRITTEN_NOTES = {"SRC-CT601-053", "SRC-CT601-054", "SRC-CT601-055", "SRC-CT601-056"}
AFFECTED = CLEAN_PRINT | HANDWRITTEN_SLIDES | HANDWRITTEN_NOTES

# OCR suitability is recorded separately from document type.
# "approved" = clean printed text, OCR verified usable (Phase 3.5.2/3.5.3).
# "rejected" = handwriting, both local engines failed evaluation.
OCR = {sid: ("approved" if sid in CLEAN_PRINT else "rejected")
       for sid in AFFECTED}
DOCTYPE = ({sid: "printed" for sid in CLEAN_PRINT}
           | {sid: "handwritten_slides" for sid in HANDWRITTEN_SLIDES}
           | {sid: "handwritten_notes" for sid in HANDWRITTEN_NOTES})


def main():
    records = json.loads(REG.read_text(encoding="utf-8"))
    before = {r["source_id"]: dict(r) for r in records}

    changed = []
    for r in records:
        sid = r["source_id"]
        if sid not in AFFECTED:
            continue
        # Preserve every existing field; only add the two new ones.
        r["document_type"] = DOCTYPE[sid]
        r["ocr_suitability"] = OCR[sid]
        # Append correction provenance to notes without discarding existing text.
        tag = "Phase 3.5.4: reclassified printed->handwritten_slides (visual QA 3.5.3); OCR rejected" \
            if sid in HANDWRITTEN_SLIDES else \
            "Phase 3.5.4: reclassified printed->handwritten_notes (handwriting, 3.5.2); OCR rejected" \
            if sid in HANDWRITTEN_NOTES else \
            "Phase 3.5.4: confirmed printed, OCR approved (3.5.3 visual QA)"
        base = r.get("notes", "").strip()
        r["notes"] = (base + " | " + tag) if base else tag
        changed.append(sid)

    # Integrity checks before writing.
    if len(records) != 58:
        raise SystemExit(f"FATAL: record count changed {len(records)} != 58")
    ids = [r["source_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise SystemExit("FATAL: duplicate source_id")
    # Protected fields must never change. `notes` gets additive provenance
    # (directive-required), so it is asserted separately below.
    PROTECTED = ("source_id", "doc_id", "filename", "sha256", "page_count",
                 "subject_code", "subject_name", "extraction_status",
                 "extraction_quality_tier", "verification_status",
                 "avg_chars_per_page")
    for r in records:
        sid = r["source_id"]
        b = before[sid]
        for k in PROTECTED:
            if k in b and r[k] != b[k]:
                raise SystemExit(f"FATAL: {sid} protected field {k} mutated")
        # notes may only gain the provenance suffix; it must still contain the
        # original text, and non-affected records must be byte-identical.
        if sid in AFFECTED:
            if not r["notes"].startswith(b["notes"]):
                raise SystemExit(f"FATAL: {sid} notes replaced rather than appended")
        elif r["notes"] != b["notes"]:
            raise SystemExit(f"FATAL: {sid} notes changed (out of scope)")
        if sid not in AFFECTED:
            if set(r) != set(b):
                raise SystemExit(f"FATAL: out-of-scope {sid} field set changed")

    shutil.copy2(REG, REG.with_suffix(".bak.json"))
    REG.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def pcount(s):
        return sum(r["page_count"] for r in records if r["source_id"] in s)
    print(f"changed {len(changed)} records: {sorted(changed)}")
    print(f"clean_print      : {len(CLEAN_PRINT)} sources, {pcount(CLEAN_PRINT)} pages")
    print(f"handwritten_slides: {len(HANDWRITTEN_SLIDES)} sources, {pcount(HANDWRITTEN_SLIDES)} pages")
    print(f"handwritten_notes : {len(HANDWRITTEN_NOTES)} sources, {pcount(HANDWRITTEN_NOTES)} pages")
    print("total pages (affected):", pcount(AFFECTED))


if __name__ == "__main__":
    main()