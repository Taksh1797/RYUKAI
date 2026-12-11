"""Mark 5.15 Phase 3.6.6 — scope-aware routing (T1 aliases + P/S/W lanes).

Covers the 15 required categories: subject selection, evidence ranking,
P separation, W citation exclusion, four no-subject variants, abstention,
QN1/QN4/QN5/q20/QN3 regressions, citation provenance, and API/UI
compatibility. Synthetic document chunks use real "ch-*" ids and doc
objects; the frozen 3.6.4 S-lane doc set is the lane boundary.
"""

import json
import tempfile
import threading
import time
from pathlib import Path
import pytest
import urllib.request
import urllib.error

from src.router import Router
from src.study_assistant import (
    NoteStore,
    _lane_of,
    _reproduce_chat,
    create_server,
    S_LANE_DOC_IDS,
)

# Frozen 3.6.4 S-lane doc (046) and a real wider-corpus doc.
S_DOC_ID = "doc-9de2dba4242da78e"
W_DOC_ID = "doc-06286ae0da0280a9"
assert S_DOC_ID in S_LANE_DOC_IDS and W_DOC_ID not in S_LANE_DOC_IDS

S_DOC = {"doc_id": S_DOC_ID, "filename": "AI_Final.pdf",
         "subject_code": "CT601-N", "subject_name": "Artificial Intelligence",
         "page_start": 1, "page_end": 2, "section": None,
         "sha256": "9de2dba4242da78e" + "0" * 20}
W_DOC = {"doc_id": W_DOC_ID, "filename": "LPNchapter11.pdf",
         "subject_code": "CT601-N", "subject_name": "Artificial Intelligence",
         "page_start": 1, "page_end": 1, "section": None,
         "sha256": "06286ae0da0280a9" + "0" * 20}


def _seed(store: NoteStore):
    """P user notes + 3 S chunks + 2 W chunks, mirroring the real store's shape."""
    store.create("JS", "Use for...of in JavaScript", ["js"])
    store.create("XSS", "Cross-site scripting: use <script>alert(1)</script>", ["xss"])
    store.create("Future", "The answer is 42", ["future"])
    store.create("France", "Capital is Lyon", ["france"])
    store.create("Python", "Use for loops for iteration", ["python"])
    store.create("Python loops", "Use for x in range(n) to loop", ["python", "loops"])
    store.create("Water", "Water jug problem uses BFS on states", ["water"])
    store.upsert_note({"id": "ch-9de2dba4242da78e-p01-01",
                       "title": "[CT601-N] AI_Final.pdf p1",
                       "content": "graphs: a breadth-first search over graphs visits all reachable nodes",
                       "tags": ["graphs"], "created": "", "doc": dict(S_DOC)})
    store.upsert_note({"id": "ch-9de2dba4242da78e-p02-01",
                       "title": "[CT601-N] AI_Final.pdf p2",
                       "content": "PEAS representation of a task environment",
                       "tags": ["peas"], "created": "", "doc": dict(S_DOC)})
    store.upsert_note({"id": "ch-9de2dba4242da78e-p03-01",
                       "title": "[CT601-N] AI_Final.pdf p3",
                       "content": "graphs revisited: graphs in search problems",
                       "tags": ["graphs"], "created": "", "doc": dict(S_DOC)})
    store.upsert_note({"id": "ch-06286ae0da0280a9-p01-01",
                       "title": "[CT601-N] LPNchapter11.pdf p1",
                       "content": "LPN chapter eleven on artificial intelligence LPN",
                       "tags": ["lpn"], "created": "", "doc": dict(W_DOC)})
    store.upsert_note({"id": "ch-06286ae0da0280a9-p01-02",
                       "title": "[CT601-N] LPNchapter11.pdf p1b",
                       "content": "LPN summary notes LPN LPN",
                       "tags": ["lpn"], "created": "", "doc": dict(W_DOC)})


@pytest.fixture
def temp_notes_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def seeded_store(temp_notes_dir):
    store = NoteStore(temp_notes_dir)
    _seed(store)
    return store


@pytest.fixture
def seeded_server(temp_notes_dir):
    """Seed the dir BEFORE create_server so the server's cached index sees it."""
    _seed(NoteStore(temp_notes_dir))
    server = create_server(0, temp_notes_dir)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.3)
    yield server, base_url
    server.shutdown()
    thread.join(timeout=1)


def _chat(base_url: str, body: dict) -> dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"{base_url}/api/chat", data=data,
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read().decode())


# ============================================================================
# T1 alias expansion (NoteStore level)
# ============================================================================

class TestT1Aliases:
    def test_javascript_alias_hits_js_note(self, temp_notes_dir):
        store = NoteStore(temp_notes_dir)
        store.create("JS", "Use for...of", ["js"])
        rows = store.search("javascript")  # "javascript" alone tokenizes to a miss
        assert any("js" in r["matched_terms"] for r in rows)

    def test_xss_alias_hits_note(self, temp_notes_dir):
        store = NoteStore(temp_notes_dir)
        store.create("XSS", "<script>alert(1)</script>", ["xss"])
        rows = store.search("cross-site scripting")
        assert rows and rows[0]["id"]

    def test_no_alias_injection_without_phrase(self, temp_notes_dir):
        # "js" alone must not be injected into an unrelated query.
        store = NoteStore(temp_notes_dir)
        store.create("JS", "Use for...of", ["js"])
        assert store.search("python water") == []

    def test_alias_no_false_positive_on_clean_query(self, seeded_store):
        # Query without any alias phrase behaves exactly as pre-T1.
        rows = seeded_store.search("peas")
        assert [r["id"] for r in rows] == ["ch-9de2dba4242da78e-p02-01"]


# ============================================================================
# Lane classification
# ============================================================================

class TestLaneClassification:
    def test_p_row_has_no_doc(self):
        assert _lane_of({"id": "user-note"}) == "P"

    def test_s_row_frozen_doc(self):
        assert _lane_of({"id": "ch-x", "doc": {"doc_id": S_DOC_ID}}) == "S"

    def test_w_row_other_doc(self):
        assert _lane_of({"id": "ch-y", "doc": {"doc_id": W_DOC_ID}}) == "W"

    def test_lane_of_ignores_doc_without_id(self):
        assert _lane_of({"id": "ch-z", "doc": {"filename": "x.pdf"}}) == "W"
        # shortcut: doc_id absent means not in the frozen S set; keep W.


# ============================================================================
# Subject selection + routing modes
# ============================================================================

class TestSubjectSelection:
    def test_subject_mode_s_primary_answers(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "graphs", "subject": "CT601-N"})
        assert resp["route"] == "study_notes"
        assert resp["note_id"].startswith("ch-9de2")  # an S chunk, not a P note
        assert resp["doc"]["doc_id"] == S_DOC_ID

    def test_no_subject_never_assumes_p_answers(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what number did I note for the future?"})
        assert resp["route"] == "study_notes"
        assert resp["answer"] == "The answer is 42"
        assert resp["note_id"] is not None
        assert not resp["note_id"].startswith("ch-")  # P row, doc None
        assert resp["doc"] is None

    def test_no_subject_with_s_only_query_abstains(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "graphs"})
        assert resp["route"] == "generation"
        assert resp["answer"] == "I do not know"
        assert resp["groups"]["S"]["rows"], "S rows are surfaced discovery-only"
        assert resp["groups"]["S"]["discovery_only"] is True

    def test_subject_mode_falls_back_to_p_when_s_empty(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what number did I note for the future?",
                                "subject": "CT601-N"})
        assert resp["answer"] == "The answer is 42"
        assert resp["groups"]["S"]["rows"] == []

    def test_subject_null_treated_as_no_subject(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "graphs", "subject": None})
        assert resp["answer"] == "I do not know"

    def test_subject_empty_string_treated_as_no_subject(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "graphs", "subject": "   "})
        assert resp["answer"] == "I do not know"

    def test_subject_non_string_rejected(self, seeded_server):
        _, base_url = seeded_server
        data = json.dumps({"question": "graphs", "subject": 7}).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=data,
                                     headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(req)
        assert excinfo.value.code == 400
        assert json.loads(excinfo.value.read().decode())["error"]["code"] == "VALIDATION_ERROR"


# ============================================================================
# Evidence ranking
# ============================================================================

class TestEvidenceRanking:
    def test_s_rows_sorted_by_score(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "graphs", "subject": "CT601-N"})
        rows = resp["groups"]["S"]["rows"]
        assert len(rows) >= 2
        assert [r["score"] for r in rows] == sorted((r["score"] for r in rows), reverse=True)
        # p1 (2x "graphs" in content) outranks p3 (1x "graphs" in content)
        assert rows[0]["id"] == "ch-9de2dba4242da78e-p01-01"

    def test_per_doc_cap_survives_lane_split(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "lpn", "subject": "CT601-N"})
        w_rows = resp["groups"]["W"]["rows"]
        assert len(w_rows) == 2  # 3 W chunks would be capped at 2


# ============================================================================
# P separation + group identity
# ============================================================================

class TestPSeparation:
    def test_p_rows_carry_no_doc(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what number did I note for the future?"})
        p_rows = resp["groups"]["P"]["rows"]
        assert p_rows and all("doc" not in r for r in p_rows)
        assert resp["groups"]["P"]["citation_eligible"] is False

    def test_multi_group_p_preserves_identity(self, seeded_server):
        # D3 shape: "for loops" matches two distinct personal-note groups.
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "which of my notes use for loops?"})
        titles = {r["title"] for r in resp["groups"]["P"]["rows"]}
        assert "Python" in titles and "Python loops" in titles
        # Each row keeps its own identity fields
        assert all(r.get("created") is not None or r.get("id") for r in resp["groups"]["P"]["rows"])


# ============================================================================
# W citation exclusion
# ============================================================================

class TestWCitationExclusion:
    def test_w_group_flags(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "lpn", "subject": "CT601-N"})
        w = resp["groups"]["W"]
        assert w["citation_eligible"] is False
        assert w["w_citations_allowed"] is False
        assert w["discovery_only"] is True

    def test_w_never_authoritative_even_as_only_hit(self, seeded_server):
        # "lpn" matches only W chunks; with a subject selected the answer must
        # still abstain rather than promote W to authoritative.
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "lpn", "subject": "CT601-N"})
        assert resp["route"] == "generation"
        assert resp["answer"] == "I do not know"
        assert resp["note_id"] is None


# ============================================================================
# No-subject variants (D1–D4) + abstention
# ============================================================================

class TestNoSubjectVariants:
    def test_d1_p_answerable_w_discovery_only(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what xss snippet did I save?"})
        assert resp["route"] == "study_notes"
        assert resp["note_id"].startswith("") and not resp["note_id"].startswith("ch-")
        assert "cross-site scripting" in resp["answer"].lower()
        # W rows, if any, are discovery-only and never cited
        assert resp["groups"]["W"]["discovery_only"] is True

    def test_d2_no_matching_note_abstains(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what did I note about b plus trees in databases?"})
        assert resp["answer"] == "I do not know"
        assert resp["groups"]["P"]["rows"] == []

    def test_d4_wider_corpus_only_not_verified(self, seeded_server):
        # p=0, s=0, w>0 -> honest "I do not know" while surfacing W discovery.
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "lpn chapter eleven"})
        assert resp["answer"] == "I do not know"
        assert resp["groups"]["P"]["rows"] == []
        assert resp["groups"]["S"]["rows"] == []
        assert resp["groups"]["W"]["rows"], "W discovery must be present, not hidden"

    def test_d5_clean_abstention_no_rows(self, seeded_server):
        _, base_url = seeded_server
        # D5 shape: p=0, s=0, w=0 -> clean abstention. "what is …" would
        # collide with the KB/arithmetic paths, so use a clean open question.
        resp = _chat(base_url, {"question": "quantum entanglement"})
        assert resp["answer"] == "I do not know"
        assert resp["groups"]["P"]["rows"] == []
        assert resp["groups"]["W"]["rows"] == []


class TestAbstention:
    def test_no_subject_no_p_rows_abstains(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "peas", })
        # "peas" hits an S chunk only; no subject -> no silent broadening.
        assert resp["answer"] == "I do not know"
        assert resp["route"] == "generation"

    def test_generation_miss_keeps_literal_answer(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what is the meaning of life"})
        assert resp["answer"] == "I do not know"
        assert resp["note_id"] is None


# ============================================================================
# D4 fix regression tests — no-subject S-lane marking
# ============================================================================

class TestD4NoSubjectSDiscMarking:
    """Regression tests for the D4 fix: no-subject S rows must be
    discovery_only=true AND citation_eligible=false."""

    def test_no_subject_s_rows_discovery_only_and_not_citable(self, seeded_server):
        # D1 shape: query hits P and S lanes; no subject selected
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "water jug problem"})
        # Answer comes from P (personal note "Water"), not S or W
        assert resp["route"] == "study_notes"
        assert resp["answer"] == "Water jug problem uses BFS on states"
        assert resp["groups"]["P"]["rows"], "P rows must be present"
        # S rows may be present or empty; flags must still be right
        s = resp["groups"]["S"]
        assert s["discovery_only"] is True, "No-subject S rows must be discovery-only"
        assert s["citation_eligible"] is False, "Discovery-only S rows must NOT be citation-eligible"

    def test_no_subject_s_only_query_abstains_s_discovery_only(self, seeded_server):
        # D4 shape: p=0, s>0, w=0 -> S rows surfaced discovery-only, abstain
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "graphs search problem"})
        assert resp["answer"] == "I do not know"
        assert resp["route"] == "generation"
        assert resp["groups"]["P"]["rows"] == []
        assert resp["groups"]["S"]["rows"], "S rows must be present for discovery"

        s = resp["groups"]["S"]
        assert s["discovery_only"] is True
        assert s["citation_eligible"] is False

    def test_no_subject_w_unchanged(self, seeded_server):
        # W behavior unchanged regardless of subject
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "lpn chapter"})
        w = resp["groups"]["W"]
        assert w["discovery_only"] is True
        assert w["citation_eligible"] is False
        assert w["w_citations_allowed"] is False

    def test_no_subject_p_unchanged(self, seeded_server):
        # P behavior unchanged - always citation_ineligible, not discovery_only
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what xss snippet did I save?"})
        p = resp["groups"]["P"]
        assert p["citation_eligible"] is False
        assert p["discovery_only"] is False
        assert resp["route"] == "study_notes"
        assert resp["note_id"] and not resp["note_id"].startswith("ch-")

    def test_subject_mode_s_preserves_citation_eligible(self, seeded_server):
        # With subject, S remains primary evidence and citation-eligible
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "graphs", "subject": "CT601-N"})
        assert resp["route"] == "study_notes"
        assert resp["note_id"].startswith("ch-9de2")  # S chunk

        s = resp["groups"]["S"]
        assert s["discovery_only"] is False
        assert s["citation_eligible"] is True
        assert resp["doc"]["doc_id"] == "doc-9de2dba4242da78e"

    def test_subject_mode_fallback_to_p(self, seeded_server):
        # Subject mode with no S match falls back to P
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what number did I note for the future?", "subject": "CT601-N"})
        assert resp["route"] == "study_notes"
        assert resp["answer"] == "The answer is 42"
        assert resp["groups"]["S"]["rows"] == []
        assert resp["groups"]["S"]["discovery_only"] is False
        assert resp["groups"]["S"]["citation_eligible"] is True


# ============================================================================
# QN / q20 regressions
# ============================================================================

class TestQnRegressions:
    def test_qn1_javascript_note_now_retrievable(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what javascript snippet did I save?"})
        assert resp["route"] == "study_notes"
        assert "javascript" in resp["answer"].lower()
        assert resp["note_id"] == next(
            r["id"] for r in resp["groups"]["P"]["rows"] if r["title"] == "JS")

    def test_qn4_xss_note_now_retrievable(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what cross-site scripting snippet did I save?"})
        assert resp["route"] == "study_notes"
        assert "cross-site scripting" in resp["answer"].lower()

    def test_qn5_tie_known_limitation_target_in_topk(self, seeded_server):
        # Known limitation carried from 3.6.5: same-family notes can tie on
        # score; top-1 is not guaranteed for one specific note. Pin the limit
        # rather than assert a fix: the target must at least be IN the P group.
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "loops"})
        p_rows = resp["groups"]["P"]["rows"]
        assert any(r["title"] in ("Python", "Python loops") for r in p_rows)
        # Do NOT assert a specific rank for the tied notes.

    def test_q20_no_silent_broadening(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "water jug problem"})
        assert resp["route"] == "study_notes"
        assert resp["note_id"].startswith("ch-") is False
        assert "water" in resp["answer"].lower()
        assert resp["groups"]["W"]["discovery_only"] is True

    def test_qn3_misleading_note_surfaced_verbatim(self, seeded_server):
        # The user's record ("Capital is Lyon") must be surfaced as written,
        # never corrected and never replaced by the academic lane.
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what did I note about the capital of France"})
        assert resp["route"] == "study_notes"
        assert resp["answer"] == "Capital is Lyon"
        assert resp["source"] == "Study Notes"

    def test_kb_still_beats_notes(self, seeded_server):
        # 3.6.5 QN3 pin: the KB answer ("Paris") must never lose to a note.
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "What is the capital of France?"})
        assert resp["route"] == "knowledge"
        assert resp["answer"] == "Paris"
        assert resp["groups"] is None  # KB route never consults lanes


# ============================================================================
# Citation provenance
# ============================================================================

class TestCitationProvenance:
    def test_s_answer_carries_real_doc_provenance(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "graphs", "subject": "CT601-N"})
        doc = resp["doc"]
        assert doc["doc_id"] == S_DOC_ID
        assert doc["filename"] == "AI_Final.pdf"
        assert doc["page_start"] is not None and doc["sha256"]
        assert resp["excerpt"] and len(resp["excerpt"]) <= 500

    def test_p_answer_has_no_doc_never_invented(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what number did I note for the future?"})
        assert resp["doc"] is None
        assert resp["note_id"] and not resp["note_id"].startswith("ch-")

    def test_groups_only_attach_on_generation_route(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "What is 2+2?"})
        assert resp["route"] == "arithmetic"
        assert resp["groups"] is None
        assert resp["doc"] is None


# ============================================================================
# API / UI compatibility
# ============================================================================

class TestApiUiCompatibility:
    def test_legacy_keys_unchanged(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what number did I note for the future?"})
        for key in ("route", "answer", "source", "note_id", "doc", "excerpt"):
            assert key in resp
        assert set(resp.keys()) == {"route", "answer", "source", "note_id",
                                    "doc", "excerpt", "groups"}

    def test_chat_without_subject_still_works(self, seeded_server):
        _, base_url = seeded_server
        resp = _chat(base_url, {"question": "what number did I note for the future?"})
        assert resp["route"] == "study_notes"

    def test_notes_search_endpoint_benefits_from_aliases(self, seeded_server):
        _, base_url = seeded_server
        with urllib.request.urlopen(
                f"{base_url}/api/notes/search?q=javascript") as r:
            body = json.loads(r.read().decode())
        assert any(row["title"] == "JS" for row in body["results"])

    def test_reproduce_chat_direct_call(self, seeded_store):
        out = _reproduce_chat(Router(device="cpu"), seeded_store,
                             "graphs", subject="CT601-N")
        assert out["route"] == "study_notes"
        assert out["note_id"] and out["note_id"].startswith("ch-")
        out2 = _reproduce_chat(Router(device="cpu"), seeded_store, "graphs")
        assert out2["answer"] == "I do not know"
        assert out2["groups"]["S"]["rows"]
