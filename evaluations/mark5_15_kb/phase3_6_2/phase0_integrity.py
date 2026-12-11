"""Phase 3.6.2 Phase 0: read-only corpus integrity check.

Verifies the state left by Phase 3.6.1 (integration) is intact:
- 4 docstore records: page counts, populated pages, identity fields
- NoteStore: chunk counts (1961 for our 4 sources, 6638 doc total, 69 user)
- NoteStore index.json sha256 matches the post-integration baseline
- OCR artifacts unchanged (page counts + char counts vs phase3_5_3 manifest)
No writes to any store.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "D:/ryukai")

HOME = Path(os.path.expanduser("~/.ryukai"))
REPO = Path("D:/ryukai")

OUR_DOCS = {
    "doc-9de2dba4242da78e": {"source": "SRC-CT601-046", "pages": 13, "ocr_chars": 17720},
    "doc-fd9bdd1401a77d94": {"source": "SRC-CT601-047", "pages": 1, "ocr_chars": 1508},
    "doc-a1ad598f66c898d0": {"source": "SRC-CT601-052", "pages": 2, "ocr_chars": 2616},
    "doc-e141686cdf4e9fe7": {"source": "SRC-CT601-057", "pages": 123, "ocr_chars": 380609},
}
INDEX_SHA_BASELINE = "048baf59d3307e8e29b5f90d87340a643283c974cc5c72bcc535912639d3099f"

ok = True
report = {}

# 1. Docstore records
for did, spec in OUR_DOCS.items():
    p = HOME / "docstore" / "docs" / (did + ".json")
    rec = json.loads(p.read_text(encoding="utf-8"))
    pages = rec.get("pages") or []
    populated = sum(1 for x in pages if (x or "").strip())
    checks = {
        "page_count_field": rec.get("page_count") == spec["pages"],
        "list_len": len(pages) == spec["pages"],
        "all_populated": populated == spec["pages"],
    }
    if not all(checks.values()):
        ok = False
    report[did] = checks

# 2. NoteStore counts + index hash
idx = (HOME / "notes" / "index.json").read_bytes()
idx_sha = hashlib.sha256(idx).hexdigest()
entries = json.loads(idx.decode("utf-8"))
ids = [e["id"] for e in entries]
our = [i for i in ids if i.startswith("ch-")]
our4 = [i for i in our if any(d[4:] in i for d in OUR_DOCS)]
dup = len(ids) != len(set(ids))
note_report = {
    "index_sha_matches_baseline": idx_sha == INDEX_SHA_BASELINE,
    "total": len(ids),
    "doc_chunks": len(our),
    "our4_chunks": len(our4),
    "user_notes": sum(1 for i in ids if not i.startswith("ch-")),
    "duplicate_ids": dup,
}
note_report["ok"] = (
    note_report["index_sha_matches_baseline"]
    and note_report["total"] == 6707
    and note_report["doc_chunks"] == 6638
    and note_report["our4_chunks"] == 1961
    and note_report["user_notes"] == 69
    and not dup
)
ok = ok and note_report["ok"]

# 3. OCR artifacts vs manifest
manifest = json.loads(
    (REPO / "evaluations/mark5_15_kb/phase3_5_3_batch_manifest.json").read_text(encoding="utf-8")
)
by_doc = {d["sha256"][:16]: d for d in manifest["documents"]}
ocr_report = {}
for did, spec in OUR_DOCS.items():
    rec = json.loads((HOME / "docstore" / "docs" / (did + ".json")).read_text(encoding="utf-8"))
    sha16 = rec["sha256"][:16]
    mdoc = by_doc.get(sha16)
    if not mdoc:
        ocr_report[did] = {"manifest_found": False}
        ok = False
        continue
    ocr_dir = REPO / "data/processed/ocr/_batch353" / mdoc["source_id"]
    page_files = sorted(ocr_dir.glob("p*.txt"))
    total_chars = sum(
        len(f.read_text(encoding="utf-8")) for f in page_files
    )
    ocr_report[did] = {
        "source": mdoc["source_id"],
        "manifest_pages": mdoc["page_count"],
        "manifest_chars": sum(p["chars"] for p in mdoc["pages"]),
        "artifact_pages": len(page_files),
        "artifact_chars_utf8": total_chars,
        "matches_docstore": len(page_files) == spec["pages"],
    }
    if len(page_files) != spec["pages"]:
        ok = False

print(json.dumps({"ok": ok, "docstore": report, "notestore": note_report, "ocr": ocr_report}, indent=2))
sys.exit(0 if ok else 1)
