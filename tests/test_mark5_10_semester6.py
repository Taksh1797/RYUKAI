"""Mark 5.10 — router-path regression tests (deterministic, no model, no HTTP).

Pins the Semester VI eval observations so a retrieval/router change that
silently breaks them fails here:
  - no corpus query is intercepted by the Knowledge Base or caught by the
    Unknown stage (all 122 reach the Generation stage),
  - the 4 out-of-corpus unanswerable queries get an honest "I do not know"
    (source "Unknown", note_id null),
  - source attribution is always honest ("Study Notes" <=> a note id),
  - the handler logic is deterministic.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EVAL_DIR = ROOT / "evaluations" / "mark5_10_semester6"
sys.path.insert(0, str(EVAL_DIR))

from src.router import Router, RouteType  # noqa: E402
from src.study_assistant import NoteStore  # noqa: E402
from run_router_eval import handler_chat, kb_intercept  # noqa: E402
from run_eval import seed_store  # noqa: E402

_CORPUS = json.loads((EVAL_DIR / "corpus.json").read_text(encoding="utf-8"))


def _chat_rows():
    router = Router(device="cpu")
    with tempfile.TemporaryDirectory() as tmp:
        store = seed_store(Path(tmp), _CORPUS)
        return [handler_chat(router, store, q["text"]) for q in _CORPUS["queries"]]


def test_no_kb_or_unknown_interception():
    for q in _CORPUS["queries"]:
        assert kb_intercept(q["text"]) is None, q["id"]
    for row in _chat_rows():
        assert row["router_stage"] in ("GENERATION", "study_notes")


def test_out_of_corpus_queries_answer_unknown():
    router = Router(device="cpu")
    with tempfile.TemporaryDirectory() as tmp:
        store = seed_store(Path(tmp), _CORPUS)
        for i in ("q-093", "q-109", "q-110", "q-113"):
            q = next(x for x in _CORPUS["queries"] if x["id"] == i)
            row = handler_chat(router, store, q["text"])
            assert row["router_stage"] == "GENERATION"
            assert row["source"] == "Unknown"
            assert row["note_id"] is None
            assert row["answer"] == "I do not know"


def test_attribution_honest():
    for row in _chat_rows():
        assert (row["source"] == "Study Notes") == (row["note_id"] is not None)


def test_handler_deterministic():
    assert _chat_rows() == _chat_rows()
