"""Mark 5.8 Study Assistant — Unit and integration tests."""

import json
import tempfile
import threading
import time
from pathlib import Path
import pytest
import urllib.request
import urllib.error
import urllib.parse

# Import study assistant components
from src.study_assistant import (
    NoteStore,
    RateLimiter,
    create_server,
    RETRIEVAL_THRESHOLD,
    RETRIEVAL_TOP_K,
    SOURCE_LABELS_STUDY,
    STUDY_NOTES_ROUTE,
    MAX_QUESTION_LEN,
    MAX_NOTE_TITLE_LEN,
    MAX_NOTE_CONTENT_LEN,
    MAX_TAG_COUNT,
    MAX_TAG_LEN,
    MAX_SEARCH_QUERY_LEN,
    MAX_BODY_SIZE,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def temp_notes_dir():
    """Create a temporary notes directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def note_store(temp_notes_dir):
    """Create a NoteStore instance with temp directory."""
    return NoteStore(temp_notes_dir)


@pytest.fixture
def running_server(temp_notes_dir):
    """Start a test server and yield (server, base_url)."""
    server = create_server(0, temp_notes_dir)  # port 0 = auto-assign
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"

    def run_server():
        server.serve_forever()

    thread = threading.Thread(target=run_server, daemon=True)
    thread.start()
    time.sleep(0.3)  # wait for server to start

    yield server, base_url

    server.shutdown()
    thread.join(timeout=1)


# ============================================================================
# NoteStore Tests
# ============================================================================

class TestNoteCRUD:
    """Create, read, list, search notes."""

    def test_create_note(self, note_store):
        note = note_store.create("Test Title", "Test content", ["tag1", "tag2"])
        assert note["id"] is not None
        assert note["title"] == "Test Title"
        assert note["content"] == "Test content"
        assert note["tags"] == ["tag1", "tag2"]
        assert note["source"] == "user"
        assert "created" in note

    def test_create_note_validation_errors(self, note_store):
        with pytest.raises(ValueError, match="Title is required"):
            note_store.create("", "content", [])
        with pytest.raises(ValueError, match="Content is required"):
            note_store.create("title", "", [])
        with pytest.raises(ValueError, match="Title too long"):
            note_store.create("x" * (MAX_NOTE_TITLE_LEN + 1), "content", [])
        with pytest.raises(ValueError, match="Content too long"):
            note_store.create("title", "x" * (MAX_NOTE_CONTENT_LEN + 1), [])
        with pytest.raises(ValueError, match="Too many tags"):
            note_store.create("title", "content", ["t"] * (MAX_TAG_COUNT + 1))
        with pytest.raises(ValueError, match="Invalid tag"):
            note_store.create("title", "content", ["x" * (MAX_TAG_LEN + 1)])

    def test_get_note(self, note_store):
        created = note_store.create("Test", "Content", ["tag"])
        retrieved = note_store.get(created["id"])
        assert retrieved["id"] == created["id"]
        assert retrieved["title"] == "Test"

    def test_get_nonexistent_note(self, note_store):
        assert note_store.get("nonexistent-id") is None

    def test_list_notes(self, note_store):
        note_store.create("Note 1", "Content 1", ["a"])
        note_store.create("Note 2", "Content 2", ["b"])
        notes = note_store.list()
        assert len(notes) == 2
        assert notes[0]["title"] in ("Note 1", "Note 2")
        assert notes[1]["title"] in ("Note 1", "Note 2")


class TestRetrievalScoring:
    """Deterministic keyword overlap scoring."""

    def test_basic_search(self, note_store):
        note_store.create("Python loops", "for x in range(5): print(x)", ["python", "loops"])
        note_store.create("JavaScript loops", "for (let i = 0; i < 5; i++) {}", ["javascript", "loops"])

        results = note_store.search("Python loop")
        assert len(results) == 1
        assert results[0]["title"] == "Python loops"
        assert results[0]["score"] > 0
        assert "python" in results[0]["matched_terms"]
        # "loop" doesn't match "loops" exactly (no stemming in TF-IDF-lite)
        assert "loop" not in results[0]["matched_terms"]

    def test_search_ranking(self, note_store):
        note_store.create("Python basics", "Introduction to Python variables", ["python"])
        note_store.create("Advanced Python", "Deep dive into Python internals", ["python", "advanced"])
        note_store.create("JavaScript basics", "JS variables and functions", ["javascript"])

        results = note_store.search("Python")
        assert len(results) == 2
        # Both have same TF for "python" (3 each: title + content + tags)
        # Stable sort preserves creation order
        assert results[0]["title"] == "Python basics"
        assert results[1]["title"] == "Advanced Python"

    def test_search_empty_query(self, note_store):
        assert note_store.search("") == []
        assert note_store.search("   ") == []

    def test_search_no_matches(self, note_store):
        note_store.create("Title", "Content", ["tag"])
        results = note_store.search("unrelated")
        assert results == []

    def test_search_threshold(self, note_store):
        # Note with very low relevance should be excluded by threshold
        note_store.create("Relevant", "Python programming guide", ["python"])
        note_store.create("Barely relevant", "Random text with python once", ["random"])

        results = note_store.search("Python guide")
        # Only the first should meet threshold
        assert len(results) >= 1
        for r in results:
            assert r["score"] >= RETRIEVAL_THRESHOLD

    def test_search_top_k_limit(self, note_store):
        for i in range(10):
            note_store.create(f"Note {i}", f"Content about python {i}", ["python"])
        results = note_store.search("python")
        assert len(results) <= RETRIEVAL_TOP_K

    def test_search_deterministic(self, note_store):
        note_store.create("A", "python code", ["python"])
        note_store.create("B", "python code", ["python"])

        r1 = note_store.search("python")
        r2 = note_store.search("python")
        assert [r["id"] for r in r1] == [r["id"] for r in r2]
        assert [r["score"] for r in r1] == [r["score"] for r in r2]


class TestRouterPriority:
    """Router priority: Arithmetic > Unknown > KB > Study Notes > Generation."""

    def test_arithmetic_beats_notes(self, running_server):
        _, base_url = running_server
        # Create a note that could match arithmetic
        data = json.dumps({"title": "Math", "content": "2+2=4", "tags": ["math"]}).encode()
        req = urllib.request.Request(f"{base_url}/api/notes", data=data, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req).read()

        # Ask arithmetic question
        data = json.dumps({"question": "What is 2+2?"}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["route"] == "arithmetic"
        assert resp["source"] == "Calculator"
        assert resp["answer"] == "4"

    def test_unknown_beats_notes(self, running_server, temp_notes_dir):
        # Write to the SAME isolated dir the running server reads (never the
        # real user store; the server's NoteStore caches the index in memory).
        _, base_url = running_server
        note_store = NoteStore(temp_notes_dir)
        note_store.create("Future", "The answer is 42", ["future"])

        data = json.dumps({"question": "What will happen tomorrow?"}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["route"] == "unknown"
        assert resp["source"] == "Unknown"

    def test_kb_beats_notes(self, running_server, temp_notes_dir):
        _, base_url = running_server
        note_store = NoteStore(temp_notes_dir)
        note_store.create("France", "Capital is Lyon", ["france"])

        data = json.dumps({"question": "What is the capital of France?"}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["route"] == "knowledge"
        assert resp["source"] == "Knowledge Base"
        assert resp["answer"] == "Paris"

    def test_notes_before_generation(self, running_server):
        _, base_url = running_server
        # Create note via API (uses server's NoteStore)
        data = json.dumps({"title": "Python", "content": "Use for loops for iteration", "tags": ["python"]}).encode()
        req = urllib.request.Request(f"{base_url}/api/notes", data=data, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req).read()

        data = json.dumps({"question": "How do I loop in Python?"}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["route"] == "study_notes"
        assert resp["source"] == "Study Notes"
        assert "for loops" in resp["answer"]
        assert resp["note_id"] is not None

    def test_generation_fallback(self, running_server):
        _, base_url = running_server
        data = json.dumps({"question": "What is the meaning of life?"}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["route"] == "generation"
        assert resp["source"] == "Unknown"
        assert resp["answer"] == "I do not know"
        assert resp["note_id"] is None


class TestSourceLabels:
    """Each route maps to correct badge label."""

    @pytest.mark.parametrize("question,expected_source", [
        ("What is 2+2?", "Calculator"),
        ("What is the capital of France?", "Knowledge Base"),
        ("What will happen tomorrow?", "Unknown"),
        ("What is the meaning of life?", "Unknown"),
    ])
    def test_source_labels(self, running_server, question, expected_source):
        _, base_url = running_server
        data = json.dumps({"question": question}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["source"] == expected_source


class TestInputValidation:
    """Length limits, missing fields, bad JSON."""

    def test_question_length_limit(self, running_server):
        _, base_url = running_server
        long_q = "x" * (MAX_QUESTION_LEN + 1)
        data = json.dumps({"question": long_q}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req)
            assert False, "Expected 400 error"
        except urllib.error.HTTPError as e:
            assert e.code == 400
            body = json.loads(e.read().decode())
            assert body["error"]["code"] == "VALIDATION_ERROR"

    def test_empty_question(self, running_server):
        _, base_url = running_server
        data = json.dumps({"question": ""}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req)
            assert False, "Expected 400 error"
        except urllib.error.HTTPError as e:
            assert e.code == 400

    def test_missing_question_field(self, running_server):
        _, base_url = running_server
        data = json.dumps({}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req)
            assert False, "Expected 400 error"
        except urllib.error.HTTPError as e:
            assert e.code == 400

    def test_invalid_json(self, running_server):
        _, base_url = running_server
        data = b"not json"
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req)
            assert False, "Expected 400 error"
        except urllib.error.HTTPError as e:
            assert e.code == 400

    def test_note_field_validation(self, running_server):
        _, base_url = running_server
        # Missing title
        data = json.dumps({"content": "c", "tags": []}).encode()
        req = urllib.request.Request(f"{base_url}/api/notes", data=data, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req)
            assert False, "Expected 400 error"
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # Invalid types
        data = json.dumps({"title": 123, "content": "c", "tags": []}).encode()
        req = urllib.request.Request(f"{base_url}/api/notes", data=data, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req)
            assert False, "Expected 400 error"
        except urllib.error.HTTPError as e:
            assert e.code == 400

    def test_search_query_length(self, running_server):
        _, base_url = running_server
        long_q = "x" * (MAX_SEARCH_QUERY_LEN + 1)
        req = urllib.request.Request(f"{base_url}/api/notes/search?q={long_q}")
        try:
            urllib.request.urlopen(req)
            assert False, "Expected 400 error"
        except urllib.error.HTTPError as e:
            assert e.code == 400

    def test_search_missing_query(self, running_server):
        _, base_url = running_server
        req = urllib.request.Request(f"{base_url}/api/notes/search")
        try:
            urllib.request.urlopen(req)
            assert False, "Expected 400 error"
        except urllib.error.HTTPError as e:
            assert e.code == 400

    def test_request_body_size_limit(self, running_server):
        _, base_url = running_server
        large_body = "x" * (MAX_BODY_SIZE + 1)
        data = json.dumps({"question": large_body}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req)
            assert False, "Expected 400 error"
        except urllib.error.HTTPError as e:
            assert e.code == 400


class TestPathTraversal:
    """Path traversal blocked in static serving."""

    def test_path_traversal_blocked(self, running_server):
        _, base_url = running_server
        req = urllib.request.Request(f"{base_url}/web/../../etc/passwd")
        try:
            urllib.request.urlopen(req)
            assert False, "Expected 404 error"
        except urllib.error.HTTPError as e:
            assert e.code == 404

    def test_path_traversal_variants(self, running_server):
        _, base_url = running_server
        for path in ["/web/..", "/web/../", "/web/../../"]:
            req = urllib.request.Request(f"{base_url}{path}")
            try:
                urllib.request.urlopen(req)
                assert False, "Expected 404 error"
            except urllib.error.HTTPError as e:
                assert e.code == 404


class TestXSSPrevention:
    """HTML/JS injection in note content rendered safely."""

    def test_note_content_not_executed(self, running_server):
        _, base_url = running_server
        # Create note with XSS payload
        xss_content = '<script>alert("xss")</script><img src=x onerror=alert(1)>'
        data = json.dumps({"title": "XSS Test", "content": xss_content, "tags": []}).encode()
        req = urllib.request.Request(f"{base_url}/api/notes", data=data, headers={"Content-Type": "application/json"})
        resp = urllib.request.urlopen(req)
        assert resp.status == 201

        # Search for it
        data = json.dumps({"question": "XSS Test"}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["source"] == "Study Notes"
        # Content should be returned as-is (not executed)
        assert "<script>" in resp["answer"]


class TestBindAddress:
    """Server binds 127.0.0.1 only."""

    def test_bind_address(self, temp_notes_dir):
        server = create_server(0, temp_notes_dir)
        assert server.server_address[0] == "127.0.0.1"
        # Do not call shutdown() on a server that never ran serve_forever()
        # (ThreadingHTTPServer.shutdown() deadlocks per Python docs if called
        # from the same thread without a running serve_forever loop.)
        server.server_close()


class TestPersistence:
    """Notes survive server restart."""

    def test_persistence_across_restart(self, temp_notes_dir):
        # First server instance
        server1 = create_server(0, temp_notes_dir)
        port1 = server1.server_address[1]
        base_url1 = f"http://127.0.0.1:{port1}"

        def run_server(s):
            s.serve_forever()

        t1 = threading.Thread(target=run_server, args=(server1,), daemon=True)
        t1.start()
        time.sleep(0.3)

        # Create a note
        data = json.dumps({"title": "Persistent", "content": "Survives restart", "tags": ["test"]}).encode()
        req = urllib.request.Request(f"{base_url1}/api/notes", data=data, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req).read()

        server1.shutdown()
        t1.join(timeout=1)

        # Second server instance with same notes dir
        server2 = create_server(0, temp_notes_dir)
        port2 = server2.server_address[1]
        base_url2 = f"http://127.0.0.1:{port2}"

        t2 = threading.Thread(target=run_server, args=(server2,), daemon=True)
        t2.start()
        time.sleep(0.3)

        # Verify note exists
        req = urllib.request.Request(f"{base_url2}/api/notes")
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["total"] == 1
        assert resp["notes"][0]["title"] == "Persistent"

        # Search works
        data = json.dumps({"question": "Persistent"}).encode()
        req = urllib.request.Request(f"{base_url2}/api/chat", data=data, headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["source"] == "Study Notes"
        assert "Survives restart" in resp["answer"]

        server2.shutdown()
        t2.join(timeout=1)


class TestRateLimiter:
    """Rate limiting on chat endpoint."""

    def test_rate_limit_enforced(self, temp_notes_dir):
        # Create server with low limit for testing
        server = create_server(0, temp_notes_dir)
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"

        def run_server():
            server.serve_forever()

        t = threading.Thread(target=run_server, daemon=True)
        t.start()
        time.sleep(0.3)

        # Make requests up to limit
        for i in range(30):
            data = json.dumps({"question": f"Test {i}"}).encode()
            req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
            resp = urllib.request.urlopen(req)
            assert resp.status == 200

        # Next request should be rate limited
        data = json.dumps({"question": "Test rate limit"}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        try:
            resp = urllib.request.urlopen(req)
            assert False, "Expected 429"
        except urllib.error.HTTPError as e:
            assert e.code == 429
            body = json.loads(e.read().decode())
            assert body["error"]["code"] == "RATE_LIMITED"

        server.shutdown()
        t.join(timeout=1)


# ============================================================================
# Integration Tests (E2E flows)
# ============================================================================

class TestIntegration:
    """End-to-end flows."""

    def test_add_note_then_chat(self, running_server):
        _, base_url = running_server
        # Add note via API
        data = json.dumps({"title": "Python loops", "content": "Use for x in range(n):", "tags": ["python"]}).encode()
        req = urllib.request.Request(f"{base_url}/api/notes", data=data, headers={"Content-Type": "application/json"})
        create_resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert "id" in create_resp

        # Chat uses note
        data = json.dumps({"question": "How to loop in Python?"}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data, headers={"Content-Type": "application/json"})
        chat_resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert chat_resp["source"] == "Study Notes"
        assert "for x in range" in chat_resp["answer"]

    def test_search_then_chat(self, running_server):
        _, base_url = running_server
        # Add notes
        for title, content in [("A", "Python basics"), ("B", "JavaScript basics")]:
            data = json.dumps({"title": title, "content": content, "tags": []}).encode()
            urllib.request.urlopen(urllib.request.Request(f"{base_url}/api/notes", data=data, headers={"Content-Type": "application/json"})).read()

        # Search
        req = urllib.request.Request(f"{base_url}/api/notes/search?q=Python")
        search_resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert search_resp["total"] == 1
        assert search_resp["results"][0]["title"] == "A"

    def test_note_list_and_search_ui_flow(self, running_server):
        _, base_url = running_server
        # List empty initially
        req = urllib.request.Request(f"{base_url}/api/notes")
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["total"] == 0

        # Add 3 notes with unique tags
        for i in range(3):
            data = json.dumps({"title": f"Note {i}", "content": f"Content {i}", "tags": [f"tag{i}"]}).encode()
            urllib.request.urlopen(urllib.request.Request(f"{base_url}/api/notes", data=data, headers={"Content-Type": "application/json"})).read()

        # List all
        req = urllib.request.Request(f"{base_url}/api/notes")
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["total"] == 3

        # Search filters - use unique tag
        req = urllib.request.Request(f"{base_url}/api/notes/search?q={urllib.parse.quote('tag1')}")
        resp = json.loads(urllib.request.urlopen(req).read().decode())
        assert resp["total"] == 1
        assert resp["results"][0]["title"] == "Note 1"


# ============================================================================
# Mark 5.14.1 Regression Tests
# Reproductions of the four failure questions from the Mark 5.14 transcript.
# These pin retrieval relevance + follow-up context at the NoteStore level.
# ============================================================================

class TestMark5_14_1_Relevance:
    """Generic-term inflation and informative-term requirement (TF-IDF-lite)."""

    def test_generic_terms_do_not_score(self, note_store):
        # A note whose ONLY overlap with the query is a generic verb must not
        # be returned: generic words are stripped from scoring.
        note_store.create("Question bank", "explain describe differentiate example outline", ["questions"])
        note_store.create("Peas definition", "Peas are seeds of the Pisum sativum plant", ["peas"])

        results = note_store.search("explain peas")
        titles = [r["title"] for r in results]
        assert "Question bank" not in titles
        assert results and results[0]["title"] == "Peas definition"

    def test_informative_term_required(self, note_store):
        # A query made entirely of generic/stopword terms has nothing topical
        # to rank on; search returns [].
        note_store.create("Notes", "explain describe discuss", ["note"])
        assert note_store.search("explain describe") == []

    def test_informative_term_must_occur(self, note_store):
        # A note matching only generic query verbs is not returned even when
        # other informative terms exist in the query.
        note_store.create("Boilerplate", "list the following types", ["list"])
        note_store.create("Real page", "peas plants and seed biology", ["peas"])

        results = note_store.search("list peas types")
        titles = [r["title"] for r in results]
        assert "Boilerplate" not in titles
        assert "Real page" in titles


class TestMark5_14_1_FollowUpContext:
    """Context folding: preceding questions orient follow-up retrieval."""

    def test_context_orientes_fragment(self, note_store):
        # A fragment alone retrieves the wrong subject; with the preceding
        # question's terms folded in it retrieves the subject under discussion.
        note_store.create("Prolog grading", "Prolog grading uses rule chains", ["prolog", "grading"])
        note_store.create("Python grading", "Python grading uses tests", ["python", "grading"])

        # Without context: fragment "grading" alone may rank either
        results_no_ctx = note_store.search("grading")
        assert len(results_no_ctx) >= 1

        # With preceding Prolog question: Prolog page should rank above Python
        results_ctx = note_store.search("explain the grading", context=["tell me about prolog"])
        assert results_ctx
        assert results_ctx[0]["title"] == "Prolog grading"

    def test_context_is_oldest_first_list(self, note_store):
        # context is a list of preceding questions (oldest first); passing it
        # is a no-op on a self-contained question.
        note_store.create("Definition of AI", "Artificial intelligence studies intelligent agents", ["ai"])
        results = note_store.search("definition of AI", context=[])
        assert results and results[0]["title"] == "Definition of AI"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])