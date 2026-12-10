"""Mark 5.11 Phase 2 — deterministic document ingestion (TDD red-first).

Pins the ingestion contract before any implementation:
  - allowlisted import dir: only files inside it are read
  - extension + size validation with honest rejection reasons
  - SHA-256 fingerprints and stable doc IDs (content-derived)
  - idempotent re-ingestion (duplicate detection by content hash)
  - malformed / empty / encrypted PDFs are reported as errors,
    never treated as valid empty documents
  - document metadata never becomes a filesystem path outside the store
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.document_ingest import import_documents, sha256_file  # noqa: E402

IMP = "CT601-N"
SYLLABUS = ROOT / "data" / "import" / IMP / "CT601-N Artificial Intelligence.pdf"


def _run(tmp_path, files):
    imp = tmp_path / "imp"
    imp.mkdir()
    store = tmp_path / "store"
    for name, data in files.items():
        (imp / name).write_bytes(data)
    return import_documents(imp, store, subject_code=IMP,
                           subject_name="Artificial Intelligence"), store


def test_syllabus_ingests_stably_and_idempotently(tmp_path):
    r, store = _run(tmp_path, {"CT601-N Artificial Intelligence.pdf": SYLLABUS.read_bytes()})
    e = next(x for x in r["files"] if x["filename"].endswith(".pdf"))
    assert e["status"] == "ok"
    assert e["sha256"] == sha256_file(SYLLABUS)
    assert e["page_count"] == 4
    assert e["doc_id"].startswith("doc-") and len(e["doc_id"]) == 20
    assert (store / "docs" / f"{e['doc_id']}.json").exists()
    # Re-run: same content -> duplicate, same doc_id, nothing new written.
    r2, _ = _run_again(tmp_path, "CT601-N Artificial Intelligence.pdf")
    e2 = next(x for x in r2["files"] if x["filename"].endswith(".pdf"))
    assert e2["status"] == "duplicate"
    assert e2["doc_id"] == e["doc_id"]


def _run_again(tmp_path, name):
    imp = tmp_path / "imp"
    store = tmp_path / "store"
    return import_documents(imp, store, subject_code=IMP,
                           subject_name="Artificial Intelligence"), store


def test_rejects_unsupported_extension(tmp_path):
    r, _ = _run(tmp_path, {"notes.txt": b"hello"})
    assert r["files"][0]["status"] == "rejected"
    assert "extension" in r["files"][0]["reason"].lower()


def _run_sized(tmp_path, files, max_size):
    imp = tmp_path / "imp"
    imp.mkdir(exist_ok=True)
    store = tmp_path / "store"
    for name, data in files.items():
        (imp / name).write_bytes(data)
    return import_documents(imp, store, subject_code=IMP,
                           subject_name="Artificial Intelligence",
                           max_file_size=max_size)


def test_oversized_only_rejected_when_over_cap(tmp_path):
    data = SYLLABUS.read_bytes()
    r = _run_sized(tmp_path, {"s.pdf": data}, max_size=len(data) + 1)
    assert r["files"][0]["status"] == "ok"
    r = _run_sized(tmp_path, {"s.pdf": data}, max_size=len(data) - 1)
    assert r["files"][0]["status"] == "rejected"
    assert "too large" in r["files"][0]["reason"].lower()


def test_malformed_pdf_reports_error_not_blank_doc(tmp_path):
    r, store = _run(tmp_path, {"bad.pdf": b"%PDF-1.4 this is not really a pdf"})
    e = r["files"][0]
    assert e["status"] == "error"
    assert not list((store / "docs").glob("*.json")) if (store / "docs").exists() else True


def test_empty_pdf_reports_error(tmp_path):
    r, _ = _run(tmp_path, {"empty.pdf": b""})
    assert r["files"][0]["status"] == "error"


def test_encrypted_pdf_reports_error(tmp_path):
    from pypdf import PdfReader, PdfWriter
    w = PdfWriter()
    w.append(PdfReader(str(SYLLABUS)))
    w.encrypt("pw")
    buf = Path(tmp_path) / "enc.pdf"
    with open(buf, "wb") as f:
        w.write(f)
    r, _ = _run(tmp_path, {"enc.pdf": buf.read_bytes()})
    e = r["files"][0]
    assert e["status"] == "error"
    assert "encrypt" in e["error"].lower()


def test_metadata_never_becomes_arbitrary_path(tmp_path):
    """A traversal-bearing subject/filename must not escape the store.

    import_documents writes only docs/<doc_id>.json (doc_id is
    content-derived hex) and manifest.json; subject/filename strings are
    stored data, never used to build a path."""
    imp = tmp_path / "imp"
    imp.mkdir()
    (imp / "s.pdf").write_bytes(SYLLABUS.read_bytes())
    store = tmp_path / "store"
    import_documents(imp, store, subject_code=IMP,
                    subject_name="../../evil/traversal")
    written = [p for p in store.rglob("*") if p.is_file()]
    for p in written:
        assert p.resolve().is_relative_to(store.resolve())
        # only the doc record + manifest, no traversal component anywhere
        assert ".." not in str(p.relative_to(store))
        assert "evil" not in p.name
    # the doc record stores the raw subject_name verbatim (data, not a path)
    import json as _json
    rec = _json.loads(next(store.glob("docs/*.json")).read_text(encoding="utf-8"))
    assert rec["subject_name"] == "../../evil/traversal"
