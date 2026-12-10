# -*- coding: utf-8 -*-
"""Mark 5.13 — AI Study Desk: documents library, restricted PDF endpoint, notes source filter."""

import hashlib
import json
import threading
import urllib.request
import urllib.error
from pathlib import Path

import pytest

from src.study_assistant import create_server


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_docstore(docstore: Path, pdf_bytes: bytes) -> dict:
    """Create a minimal live-shape docstore: docs/<doc_id>.json + manifest.json."""
    sha = _sha256_bytes(pdf_bytes)
    doc_id = "doc-" + sha[:16]
    record = {
        "doc_id": doc_id,
        "subject_code": "CT601-N",
        "subject_name": "Artificial Intelligence",
        "filename": "TinyDoc.pdf",
        "sha256": sha,
        "page_count": 1,
        "pages": ["tiny page text"],
    }
    (docstore / "docs").mkdir(parents=True)
    (docstore / "docs" / f"{doc_id}.json").write_text(
        json.dumps(record), encoding="utf-8")
    (docstore / "manifest.json").write_text(
        json.dumps({sha: {"doc_id": doc_id, "page_count": 1}}), encoding="utf-8")
    return record


def _make_server(tmp_path, running=False):
    notes = tmp_path / "notes"
    docstore = tmp_path / "docstore"
    tree = tmp_path / "import" / "CT601-N"
    (tree / "ARTIFICIAL INTELLIGENCE").mkdir(parents=True)
    pdf = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n"

    # Two files with the same basename in different subdirs: only one matches
    # the docstore SHA-256. The endpoint must pick the matching one.
    (tree / "TinyDoc.pdf").write_bytes(b"%PDF-other-file\n")
    (tree / "ARTIFICIAL INTELLIGENCE" / "TinyDoc.pdf").write_bytes(pdf)

    record = _make_docstore(docstore, pdf)
    server = create_server(0, notes, docstore_dir=docstore, docs_root=tree.parent)

    if running:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
    return server, record


class TestDocumentsEndpoint:
    def test_list_documents(self, tmp_path):
        server, record = _make_server(tmp_path, running=True)
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/documents") as r:
                data = json.loads(r.read())
            docs = data["documents"]
            assert len(docs) == 1
            assert docs[0]["doc_id"] == record["doc_id"]
            assert docs[0]["filename"] == "TinyDoc.pdf"
            assert docs[0]["subject_code"] == "CT601-N"
            assert docs[0]["page_count"] == 1
            assert docs[0]["sha256"] == record["sha256"]
            assert docs[0]["source"] == "Artificial Intelligence"
            assert docs[0]["pdf_present"] is True
            assert data["total"] == 1
            assert data["subject_code"] == "CT601-N"
            assert data["subject_name"] == "Artificial Intelligence"
        finally:
            server.shutdown()

    def test_list_empty_docstore(self, tmp_path):
        docstore = tmp_path / "empty-docstore"
        (docstore / "docs").mkdir(parents=True)
        server = create_server(0, tmp_path / "n", docstore_dir=docstore,
                               docs_root=tmp_path)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        port = server.server_address[1]
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/documents") as r:
                data = json.loads(r.read())
            assert data["documents"] == []
            assert data["total"] == 0
        finally:
            server.shutdown()


class TestPdfEndpoint:
    def test_serves_matching_pdf(self, tmp_path):
        server, record = _make_server(tmp_path, running=True)
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/pdf/{record['doc_id']}") as r:
                body = r.read()
                assert r.headers.get("Content-Type") == "application/pdf"
                expected = (tmp_path / "import" / "CT601-N" / "ARTIFICIAL INTELLIGENCE"
                            / "TinyDoc.pdf").read_bytes()
                assert body == expected  # the SHA-matching copy, not the other one
                assert "TinyDoc.pdf" in r.headers.get("Content-Disposition", "")
        finally:
            server.shutdown()

    def test_unknown_doc_id_404(self, tmp_path):
        server, _ = _make_server(tmp_path, running=True)
        try:
            port = server.server_address[1]
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/pdf/doc-0000000000000000")
            assert exc.value.code == 404
        finally:
            server.shutdown()

    def test_missing_source_pdf_404(self, tmp_path):
        server, record = _make_server(tmp_path, running=True)
        try:
            port = server.server_address[1]
            (tmp_path / "import" / "CT601-N" / "ARTIFICIAL INTELLIGENCE"
             / "TinyDoc.pdf").unlink()
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/pdf/{record['doc_id']}")
            assert exc.value.code == 404
            data = json.loads(urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/documents").read())
            assert data["documents"][0]["pdf_present"] is False
        finally:
            server.shutdown()

    def test_pdf_path_traversal_blocked(self, tmp_path):
        server, _ = _make_server(tmp_path, running=True)
        try:
            port = server.server_address[1]
            for evil in ("..%2Fsecret.pdf", "..", "%2e%2e/secret.pdf"):
                with pytest.raises(urllib.error.HTTPError) as exc:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/pdf/{evil}")
                assert exc.value.code in (400, 404)
        finally:
            server.shutdown()


class TestNotesSourceFilter:
    def test_default_list_is_user_notes_only(self, tmp_path):
        notes = tmp_path / "notes"
        docstore = tmp_path / "docstore"
        tree = tmp_path / "import"
        record = _make_docstore(docstore, b"%PDF-1.4\n")
        chunk_id = "ch-" + record["sha256"][:16]  # real chunk_id convention
        # Pre-populate the notes dir BEFORE the server boots: the running
        # server caches its note index in memory at startup (doc chunks are
        # ingested on disk ahead of server start in the live flow).
        from src.study_assistant import NoteStore
        store = NoteStore(notes)
        user = store.create("My note", "content", ["tag"])
        # Simulate an ingested document chunk: ch- id, no source field.
        store.upsert_note({
            "id": chunk_id, "title": "Chunk", "content": "chunk text",
            "tags": [], "created": "",
            "doc": {"doc_id": record["doc_id"], "filename": "TinyDoc.pdf"},
        })
        server = create_server(0, notes, docstore_dir=docstore, docs_root=tree)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/notes") as r:
                data = json.loads(r.read())
            titles = [n["title"] for n in data["notes"]]
            assert "My note" in titles
            assert "Chunk" in titles  # default still returns everything (unchanged)
            assert data["total"] == 2

            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/notes?source=user") as r:
                data = json.loads(r.read())
            assert [n["title"] for n in data["notes"]] == ["My note"]

            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/notes?source=documents") as r:
                data = json.loads(r.read())
            assert [n["title"] for n in data["notes"]] == ["Chunk"]
        finally:
            server.shutdown()

    def test_get_note_still_returns_doc_chunks(self, tmp_path):
        """GET /api/notes/{id} must keep serving document chunks by id."""
        notes = tmp_path / "notes"
        record = _make_docstore(tmp_path / "docstore", b"%PDF-1.4\n")
        chunk_id = "ch-" + record["sha256"][:16]
        server = create_server(0, notes, docstore_dir=tmp_path / "docstore",
                               docs_root=tmp_path / "import")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            from src.study_assistant import NoteStore
            store = NoteStore(notes)
            store.upsert_note({
                "id": chunk_id, "title": "Chunk", "content": "chunk text",
                "tags": [], "created": "",
                "doc": {"doc_id": record["doc_id"], "filename": "TinyDoc.pdf"},
            })
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/notes/{chunk_id}") as r:
                data = json.loads(r.read())
            assert data["title"] == "Chunk"
            assert data["doc"]["filename"] == "TinyDoc.pdf"
        finally:
            server.shutdown()
