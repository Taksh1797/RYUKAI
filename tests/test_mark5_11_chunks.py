"""Mark 5.11 Phase 3 — chunking & note-store integration (TDD red-first).

Contract:
  - chunk_document() splits a doc record at page boundaries, then at
    blank-line/heading boundaries when a page exceeds the chunk cap
  - every chunk carries full provenance (subject, filename, doc_id,
    sha256, page range, section, chunk_id, text)
  - chunk IDs are stable across runs
  - NoteStore.upsert_note() writes deterministic-id notes (import path),
    distinct from user notes (source "document" vs "user")
  - search() results pass the doc provenance block through, and no more
    than 2 chunks of one document may occupy top-K
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunking import chunk_document  # noqa: E402
from src.document_ingest import import_documents, sha256_file  # noqa: E402
from src.study_assistant import NoteStore  # noqa: E402

IMP = "CT601-N"
SYLLABUS = ROOT / "data" / "import" / IMP / "CT601-N Artificial Intelligence.pdf"


def _record(tmp_path):
    imp = tmp_path / "imp"
    imp.mkdir()
    (imp / "sy.pdf").write_bytes(SYLLABUS.read_bytes())
    store = tmp_path / "store"
    r = import_documents(imp, store, subject_code=IMP,
                         subject_name="Artificial Intelligence")
    import json
    rec = json.loads((store / "docs" / f"{r['files'][0]['doc_id']}.json")
                    .read_text(encoding="utf-8"))
    return rec, store


def test_chunks_carry_full_provenance(tmp_path):
    rec, _ = _record(tmp_path)
    chunks = chunk_document(rec)
    assert chunks
    for c in chunks:
        for key in ("subject_code", "subject_name", "source_filename",
                    "doc_id", "sha256", "page_start", "page_end",
                    "section", "chunk_id", "text"):
            assert key in c, key
        assert c["subject_code"] == IMP
        assert c["sha256"] == sha256_file(SYLLABUS)
        assert c["doc_id"] == rec["doc_id"]
        assert 1 <= c["page_start"] <= c["page_end"] <= rec["page_count"]
        assert len(c["text"].strip()) > 0
        assert len(c["text"]) <= 5000


def test_chunk_ids_stable_across_runs(tmp_path):
    rec, _ = _record(tmp_path)
    ids1 = [c["chunk_id"] for c in chunk_document(rec)]
    ids2 = [c["chunk_id"] for c in chunk_document(rec)]
    assert ids1 == ids2
    assert len(set(ids1)) == len(ids1)


def test_chunks_cover_all_pages(tmp_path):
    rec, _ = _record(tmp_path)
    chunks = chunk_document(rec)
    pages = set()
    for c in chunks:
        pages.update(range(c["page_start"], c["page_end"] + 1))
    assert pages == set(range(1, rec["page_count"] + 1))


def test_long_page_splits_preserving_structure(tmp_path):
    # page 1: one very long single paragraph -> must hard-split into >1 chunk
    # page 2: three distinct paragraphs -> split at paragraph boundaries
    rec = {
        "doc_id": "doc-x", "subject_code": "T", "subject_name": "T",
        "filename": "t.pdf", "sha256": "f" * 64, "page_count": 2,
        "pages": [
            ("P1 " + "word " * 3000).strip(),
            "UNIT 2\n" + "\n\n".join(
                ("para%d " % i + "line " * 600).strip() for i in range(1, 4)),
        ],
    }
    chunks = chunk_document(rec)
    assert all(len(c["text"]) <= 5000 for c in chunks)
    p1 = [c for c in chunks if c["page_start"] == 1]
    assert len(p1) > 1, "monster paragraph must be split"
    p2 = [c for c in chunks if c["page_start"] == 2]
    assert len(p2) == 3, "three paragraphs -> three chunks (no hard-cut)"
    assert all(c["section"] == "UNIT 2" for c in p2)
    # page-2 chunks keep their paragraph text intact (first word preserved)
    assert p2[0]["text"].startswith("UNIT 2 para1")
    assert p2[1]["text"].startswith("para2")
    assert p2[2]["text"].startswith("para3")


def test_upsert_note_is_deterministic_and_distinct(tmp_path):
    rec, _ = _record(tmp_path)
    store = NoteStore(tmp_path / "notes")
    chunks = chunk_document(rec)
    c0 = chunks[0]
    note = {
        "id": c0["chunk_id"],
        "title": f"[{rec['subject_code']}] {c0['section'] or c0['source_filename']} p{c0['page_start']}",
        "content": c0["text"],
        "tags": [rec["subject_code"]],
        "source": "document",
        "doc": {
            "doc_id": c0["doc_id"], "filename": c0["source_filename"],
            "subject_code": c0["subject_code"],
            "page_start": c0["page_start"], "page_end": c0["page_end"],
            "section": c0["section"], "sha256": c0["sha256"],
        },
    }
    n1 = store.upsert_note(note)
    n2 = store.upsert_note(note)  # idempotent re-ingestion
    assert n1["id"] == n2["id"] == c0["chunk_id"]
    assert len(store.list()) == 1
    assert store.get(c0["chunk_id"])["source"] == "document"


def test_search_passes_doc_block_and_caps_per_doc(tmp_path):
    rec, _ = _record(tmp_path)
    store = NoteStore(tmp_path / "notes")
    for c in chunk_document(rec):
        store.upsert_note({
            "id": c["chunk_id"],
            "title": f"[{c['subject_code']}] {c['section'] or c['source_filename']} p{c['page_start']}",
            "content": c["text"],
            "tags": [c["subject_code"]],
            "source": "document",
            "doc": {"doc_id": c["doc_id"], "filename": c["source_filename"],
                    "subject_code": c["subject_code"],
                    "page_start": c["page_start"], "page_end": c["page_end"],
                    "section": c["section"], "sha256": c["sha256"]},
        })
    res = store.search("artificial intelligence syllabus")
    assert res
    assert all("doc" in r for r in res)
    from collections import Counter
    counts = Counter(r["doc"]["doc_id"] for r in res if r.get("doc"))
    assert max(counts.values()) <= 2, counts
