"""Mark 5.11 Phase 7 — security & reliability around the import pipeline.

Invariants:
  - import dir is allowlisted: subdirectories are never followed
  - filenames with traversal/Unicode/long/similar characters stay data,
    never become filesystem writes outside the store
  - document content is never executed (JSON + pdf parsing only)
  - store persists across a NoteStore restart; user notes coexist with
    ingested chunks and are never overwritten by re-ingestion
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunking import chunk_document  # noqa: E402
from src.document_ingest import import_documents  # noqa: E402
from src.study_assistant import NoteStore  # noqa: E402

SYLLABUS = ROOT / "data" / "import" / "CT601-N" / "CT601-N Artificial Intelligence.pdf"


def _import(imp, store, **kw):
    return import_documents(imp, store, subject_code="CT601-N",
                            subject_name="Artificial Intelligence", **kw)


def test_subdirectories_never_followed(tmp_path):
    imp = tmp_path / "imp"
    (imp / "sub").mkdir(parents=True)
    (imp / "sub" / "inner.pdf").write_bytes(SYLLABUS.read_bytes())
    r = _import(imp, tmp_path / "store")
    assert r["files"] == [], "files in subdirs must not be imported"


def test_traversal_unicode_long_and_similar_filenames(tmp_path):
    imp = tmp_path / "imp"
    imp.mkdir()
    names = [
        "..\\..\\escape.pdf",                    # windows-style traversal
        "a" * 200 + ".pdf",                       # long name
        "CT601-N Artificial Intelligence (1).pdf",  # similar name, duplicate content
        "CT601-N Artificial Intelligence.pdf",     # the real one
        "ünïcodé- syllabus.pdf",                  # unicode name
    ]
    data = SYLLABUS.read_bytes()
    for n in names:
        try:
            (imp / n).write_bytes(data)
        except OSError:
            continue  # name may be illegal on this OS; skip it
    store = tmp_path / "store"
    r = _import(imp, store)
    written = [p for p in store.rglob("*") if p.is_file()]
    for p in written:
        assert p.resolve().is_relative_to(store.resolve())
    # every ok/duplicate entry has a content-derived doc id, no raw filenames in keys
    for e in r["files"]:
        if e["status"] in ("ok", "duplicate"):
            assert e["doc_id"].startswith("doc-")
            assert (store / "docs" / f"{e['doc_id']}.json").exists()


def test_empty_and_missing_import_dir(tmp_path):
    r = _import(tmp_path / "nope", tmp_path / "s1")
    assert r["files"] == []
    empty = tmp_path / "empty"; empty.mkdir()
    r = _import(empty, tmp_path / "s2")
    assert r["files"] == []


def test_reingestion_persists_across_restart_and_keeps_user_notes(tmp_path):
    imp = tmp_path / "imp"
    imp.mkdir()
    (imp / "sy.pdf").write_bytes(SYLLABUS.read_bytes())
    store_dir = tmp_path / "store"
    r = _import(imp, store_dir)
    rec = json.loads((store_dir / "docs" / f"{r['files'][0]['doc_id']}.json")
                    .read_text(encoding="utf-8"))
    chunk_ids = [c["chunk_id"] for c in chunk_document(rec)]

    notes_dir = tmp_path / "notes"
    store = NoteStore(notes_dir)
    user = store.create("My own note", "user content about logic", ["mine"])
    for c in chunk_document(rec):
        store.upsert_note({
            "id": c["chunk_id"],
            "title": f"[CT601-N] p{c['page_start']}",
            "content": c["text"], "tags": ["CT601-N"], "source": "document",
            "doc": c,
        })

    # Simulate restart: brand-new NoteStore over the same dir.
    store2 = NoteStore(notes_dir)
    all_ids = [n["id"] for n in store2.list()]
    assert user["id"] in all_ids
    assert set(chunk_ids) <= set(all_ids)
    # user note content untouched
    assert store2.get(user["id"])["content"] == "user content about logic"

    # Re-ingest: duplicates reported, nothing re-written, user note still intact
    r2 = _import(imp, store_dir)
    assert all(e["status"] == "duplicate" for e in r2["files"])
    store3 = NoteStore(notes_dir)
    assert store3.get(user["id"])["content"] == "user content about logic"
    assert len([n for n in store3.list() if n["id"] in chunk_ids]) == len(chunk_ids)
