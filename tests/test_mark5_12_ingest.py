"""Mark 5.12 Phase 3 — corpus-scale ingestion contract (TDD red-first).

Two controlled additions to the Mark 5.11 pipeline, pinned before code:

  - an empty *user* password is a common PDF export setting (the real
    CT601-N file AI_darshan.pdf is flagged encrypted but fully readable
    without any secret): such files must ingest as ok, not error.
    Genuinely password-protected files stay hard errors.
  - `only_files` lets a controlled import name exactly which top-level
    files to process, so irrelevant material sharing the directory
    (other subjects, reference books) is kept out by policy, not by
    luck. Unlisted files are not read, not reported.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.document_ingest import import_documents  # noqa: E402

SYLLABUS = ROOT / "data" / "import" / "CT601-N" / "CT601-N Artificial Intelligence.pdf"


def _run(tmp_path, files, **kw):
    imp = tmp_path / "imp"
    imp.mkdir(exist_ok=True)
    store = tmp_path / "store"
    for name, data in files.items():
        (imp / name).write_bytes(data)
    return import_documents(imp, store, subject_code="CT601-N",
                           subject_name="Artificial Intelligence", **kw), store


def test_empty_user_password_pdf_is_ingested(tmp_path):
    from pypdf import PdfReader, PdfWriter
    w = PdfWriter()
    w.append(PdfReader(str(SYLLABUS)))
    w.encrypt(b"")  # empty user password: "encrypted" but readable
    buf = Path(tmp_path) / "enc.pdf"
    with open(buf, "wb") as f:
        w.write(f)
    r, _ = _run(tmp_path, {"enc.pdf": buf.read_bytes()})
    e = r["files"][0]
    assert e["status"] == "ok", e
    assert e["page_count"] == 4


def test_password_protected_pdf_still_fails(tmp_path):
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


def _blank_pdf() -> bytes:
    from pypdf import PdfWriter
    import io
    w = PdfWriter()
    w.add_blank_page(612, 792)
    out = io.BytesIO()
    w.write(out)
    return out.getvalue()


def test_only_files_limits_the_call(tmp_path):
    r, store = _run(tmp_path, {"a.pdf": SYLLABUS.read_bytes(),
                               "b.pdf": _blank_pdf()},
                    only_files={"a.pdf"})
    assert [e["filename"] for e in r["files"]] == ["a.pdf"]
    assert [e["status"] for e in r["files"]] == ["ok"]
    assert len(list((store / "docs").glob("*.json"))) == 1
    # a later controlled call picks up the rest; dedup still works across calls
    r2, store2 = _run(tmp_path, {"a.pdf": SYLLABUS.read_bytes(),
                                 "b.pdf": _blank_pdf()},
                      only_files={"b.pdf"})
    assert [e["filename"] for e in r2["files"]] == ["b.pdf"]
    assert [e["status"] for e in r2["files"]] == ["ok"]
    assert len(list((store2 / "docs").glob("*.json"))) == 2
