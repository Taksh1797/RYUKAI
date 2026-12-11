"""Mark 5.11 Phase 4 — retrieval integration through the real handler path.

The chat handler consults NoteStore on the GENERATION stage. With imported
document chunks in the store, the response must:
  - attribute answers to the study-notes source as before
  - carry document provenance (source ref, page, section, excerpt) when the
    top hit is an ingested chunk
  - return an honest no-result when nothing matches (no generative answer)
No new retrieval engine: same TF-IDF-lite search path.
"""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.router import Router  # noqa: E402
from src.study_assistant import NoteStore, STUDY_NOTES_ROUTE, SOURCE_LABELS_STUDY, S_LANE_DOC_IDS  # noqa: E402
from src.chunking import chunk_document  # noqa: E402
from src.document_ingest import import_documents  # noqa: E402
from src.study_assistant import StudyAssistantHandler, _reproduce_chat  # noqa: E402

IMP = "CT601-N"
SYLLABUS = ROOT / "data" / "import" / IMP / "CT601-N Artificial Intelligence.pdf"


def _store_with_chunks(tmp_path):
    """Create a NoteStore with document chunks using a frozen S-lane doc_id."""
    # Use one of the frozen S-lane doc_ids (from 3.6.4 verified-clean CT601-N sources)
    s_doc_id = next(iter(S_LANE_DOC_IDS))

    imp = tmp_path / "imp"
    imp.mkdir()
    (imp / "sy.pdf").write_bytes(SYLLABUS.read_bytes())
    store_dir = tmp_path / "store"
    r = import_documents(imp, store_dir, subject_code=IMP,
                         subject_name="Artificial Intelligence")
    rec = json.loads((store_dir / "docs" / f"{r['files'][0]['doc_id']}.json")
                    .read_text(encoding="utf-8"))
    notes = NoteStore(tmp_path / "notes")
    for c in chunk_document(rec):
        notes.upsert_note({
            "id": c["chunk_id"],
            "title": f"[{c['subject_code']}] {c['section'] or c['source_filename']} p{c['page_start']}",
            "content": c["text"],
            "tags": [c["subject_code"]],
            "source": "document",
            # Use a frozen S-lane doc_id so the chunk is classified as S-lane
            "doc": {"doc_id": s_doc_id, "filename": c["source_filename"],
                    "subject_code": c["subject_code"],
                    "page_start": c["page_start"], "page_end": c["page_end"],
                    "section": c["section"], "sha256": c["sha256"]},
        })
    return notes


def test_handler_carries_document_provenance(tmp_path):
    store = _store_with_chunks(tmp_path)
    router = Router(device="cpu")
    # Subject mode: pass subject so S-lane becomes primary evidence lane
    out = _reproduce_chat(router, store, "what are the learning outcomes", subject="CT601-N")
    assert out["source"] == SOURCE_LABELS_STUDY
    assert out["route"] == STUDY_NOTES_ROUTE
    assert out["note_id"] is not None
    # provenance block present when the top hit is a doc chunk
    assert "doc" in out and out["doc"] is not None
    d = out["doc"]
    assert d["filename"].endswith(".pdf")
    assert 1 <= d["page_start"] <= d["page_end"]
    assert "excerpt" in out
    assert len(out["excerpt"]) <= 500


def test_handler_honest_no_result(tmp_path):
    store = NoteStore(tmp_path / "notes")  # empty store
    router = Router(device="cpu")
    out = _reproduce_chat(router, store, "explain quantum entanglement")
    assert out["note_id"] is None
    assert out["source"] in ("Unknown",)
    assert out["doc"] is None
    assert out["answer"] == "I do not know"
    assert out["route"] != STUDY_NOTES_ROUTE


def test_no_duplicate_chunks_dominate_top_k(tmp_path):
    store = _store_with_chunks(tmp_path)
    res = store.search("artificial intelligence syllabus unit")
    from collections import Counter
    counts = Counter(r["doc"]["doc_id"] for r in res if r.get("doc"))
    assert max(counts.values(), default=0) <= 2
