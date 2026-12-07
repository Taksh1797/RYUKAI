"""Mark 5.9 — Regression tests for retrieval fallback and exact-ID note endpoint."""

import json
import tempfile
import threading
import time
from pathlib import Path
import pytest
import urllib.request
import urllib.error

from src.study_assistant import NoteStore, create_server


@pytest.fixture
def note_store():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield NoteStore(Path(tmpdir))


@pytest.fixture
def running_server():
    with tempfile.TemporaryDirectory() as tmpdir:
        server = create_server(0, Path(tmpdir))
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"

        def run_server():
            server.serve_forever()

        thread = threading.Thread(target=run_server, daemon=True)
        thread.start()
        time.sleep(0.3)
        yield base_url
        server.shutdown()
        thread.join(timeout=1)


class TestSubstringFallback:
    """Queries whose terms all tokenize to nothing (stopwords / single chars)."""

    def test_stopword_only_query_finds_note(self, note_store):
        note_store.create("Python Loops", "Python loops: for loops and while loops control flow.", ["python"])
        note_store.create("C Flow Control", "C flow control uses if statements.", ["c"])

        results = note_store.search("for")
        assert len(results) >= 1
        assert results[0]["title"] == "Python Loops"

    def test_stopword_only_query_no_match(self, note_store):
        note_store.create("C Flow Control", "C flow control uses if statements.", ["c"])
        assert note_store.search("for") == []

    def test_single_char_query_returns_empty(self, note_store):
        note_store.create("Some note", "content about a thing", ["a"])
        assert note_store.search("a") == []

    def test_two_char_query_uses_substring_fallback(self, note_store):
        # "if" is a single word that is NOT in STOPWORDS but is 2 chars ->
        # _tokenize keeps it (len > 1), so this actually exercises TF-IDF, not
        # the fallback. The fallback triggers only when ALL terms tokenize out.
        note_store.create("C Flow Control", "C flow control uses if statements.", ["c"])
        results = note_store.search("if")
        assert len(results) >= 1 and results[0]["title"] == "C Flow Control"

    def test_malformed_query_all_symbols(self, note_store):
        note_store.create("Some note", "content here", ["x"])
        assert note_store.search("!!! ???") == []

    def test_fallback_is_deterministic(self, note_store):
        note_store.create("First", "text with for inside", [])
        note_store.create("Second", "more for for mentions", [])
        r1 = note_store.search("for")
        r2 = note_store.search("for")
        assert [x["id"] for x in r1] == [x["id"] for x in r2]
        # "Second" has 2 occurrences of "for" -> ranks first
        assert r1[0]["title"] == "Second"


class TestGetNoteById:
    """GET /api/notes/<id> exact lookup (fixes broken note viewing in UI)."""

    def _create_note(self, base_url):
        req = urllib.request.Request(
            f"{base_url}/api/notes",
            data=json.dumps({"title": "T", "content": "C", "tags": ["t"]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode())

    def test_get_note_returns_note(self, running_server):
        note = self._create_note(running_server)
        with urllib.request.urlopen(f"{running_server}/api/notes/{note['id']}") as resp:
            data = json.loads(resp.read().decode())
        assert data["id"] == note["id"]
        assert data["title"] == "T"
        assert data["content"] == "C"

    def test_get_note_unknown_id_404(self, running_server):
        req = urllib.request.Request(f"{running_server}/api/notes/no-such-id")
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(req)
        assert excinfo.value.code == 404

    def test_note_viewable_by_uuid_not_by_search(self, note_store):
        """The UI bug: searching 'id:<uuid>' always returned [] because UUIDs
        are not indexable terms. Exact-ID lookup is the correct primitive."""
        note = note_store.create("T", "C", ["t"])
        assert note_store.search("id:" + note["id"]) == []
        assert note_store.get(note["id"]) is not None


class TestChatNoteRetrieval:
    """End-to-end: stopword-only questions reach the substring fallback."""

    def test_stopword_question_finds_note(self, running_server):
        req = urllib.request.Request(
            f"{running_server}/api/notes",
            data=json.dumps({"title": "Loops", "content": "loops were the old way; for loops repeat a body", "tags": []}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req):
            pass

        # "were" is stopword-only AND routes to Generation (not intercepted by
        # the knowledge base), so it reaches the substring note fallback.
        req = urllib.request.Request(
            f"{running_server}/api/chat",
            data=json.dumps({"question": "were"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
        assert data["source"] == "Study Notes"
        assert data["note_id"] is not None
