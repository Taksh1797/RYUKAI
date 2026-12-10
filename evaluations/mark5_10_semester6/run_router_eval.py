"""Mark 5.10 Phase 7 — full router-path validation (router + notes, no HTTP).

Reproduces the EXACT decision logic of `StudyAssistantHandler._handle_chat`
(`src/study_assistant.py` lines 398-420) without the HTTP layer:

    route_type, answer = router.route(question)          # 4-stage priority
    if route_type == GENERATION:
        results = note_store.search(question)             # notes consulted only here
        if results: top result becomes the answer, source = "Study Notes"

Runs every corpus query through the unmodified `Router` + `NoteStore`
against the seeded temp store, and records per query:
  - stage the router landed on (arithmetic/unknown/knowledge/generation)
  - whether notes were consulted (generation stage only)
  - whether a KB key intercepted the query (empirical AUDIT.md §3 check)
  - final route/source attribution exactly as the handler would emit it
  - for answerable queries: whether the top note is the expected one

Deterministic: Router uses no model on the Generation stage (literal
"I do not know"), no randomness anywhere. Writes router_results.json.

Usage: python evaluations/mark5_10_semester6/run_router_eval.py
"""

import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.router import Router, RouteType, load_knowledge_base  # noqa: E402
from src.study_assistant import NoteStore, STUDY_NOTES_ROUTE, SOURCE_LABELS  # noqa: E402
from run_eval import seed_store  # noqa: E402

HERE = Path(__file__).resolve().parent


def norm(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


def kb_intercept(query: str) -> str | None:
    """Return the KB key the query would be intercepted by, or None.
    Bidirectional containment on normalized text — the router's rule."""
    nq = norm(query)
    kb = load_knowledge_base()
    for key, _ in kb.items():
        nk = norm(key)
        if nq and nk and (nq in nk or nk in nq):
            return key
    return None


def handler_chat(router: Router, store: NoteStore, question: str) -> dict:
    """Mirror of the handler's Generation branch + attribution (lines 399-420)."""
    route_type, answer = router.route(question)
    note_id = None
    source = SOURCE_LABELS.get(route_type, "Unknown")
    notes_consulted = False
    if route_type == RouteType.GENERATION:
        results = store.search(question)
        notes_consulted = True
        if results:
            best = results[0]
            answer = best["content"]
            source = "Study Notes"
            note_id = best["id"]
            route_type = STUDY_NOTES_ROUTE
    return {
        "route": route_type.value if hasattr(route_type, "value") else str(route_type),
        "answer": answer,
        "source": source,
        "note_id": note_id,
        "notes_consulted": notes_consulted,
        "router_stage": (route_type.name if hasattr(route_type, "name")
                         else "study_notes"),
        "kb_intercept_key": kb_intercept(question),
    }


def main():
    corpus = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    router = Router(device="cpu")  # no model loaded; generation is literal

    with tempfile.TemporaryDirectory() as tmp:
        store = seed_store(Path(tmp), corpus)
        rows = []
        for q in corpus["queries"]:
            out = handler_chat(router, store, q["text"])
            out.update({
                "id": q["id"], "text": q["text"], "subject": q["subject"],
                "style": q["style"], "answerable": len(q["relevant"]) > 0,
                "expected": sorted(q["relevant"]),
            })
            rows.append(out)

    stage_counts = Counter(r["router_stage"] for r in rows)
    by_answer = {
        "answerable": [r for r in rows if r["answerable"]],
        "unanswerable": [r for r in rows if not r["answerable"]],
    }

    def attribution(rows_):
        src = Counter(r["source"] for r in rows_)
        notes_right = sum(1 for r in rows_
                          if r["answerable"] and r.get("note_id") in r["expected"])
        notes_any = sum(1 for r in rows_
                        if r["answerable"] and r["note_id"] is not None)
        return {"sources": dict(src),
                "top_note_correct": notes_right,
                "top_note_present": notes_any}

    results = {
        "corpus": "corpus.json",
        "n_queries": len(rows),
        "router_stages": dict(stage_counts),
        "kb_intercepts": {
            "count": sum(1 for r in rows if r["kb_intercept_key"]),
            "keys": sorted({r["kb_intercept_key"] for r in rows
                            if r["kb_intercept_key"]}),
        },
        "answerable": attribution(by_answer["answerable"]),
        "unanswerable": attribution(by_answer["unanswerable"]),
        "attribution_honest": all(
            (r["source"] == "Study Notes") == (r["note_id"] is not None)
            for r in rows),
        "queries": rows,
    }
    out = HERE / "router_results.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"wrote {out}")
    print("router stages:", dict(stage_counts))
    print("kb intercepts:", results["kb_intercepts"]["count"],
          results["kb_intercepts"]["keys"] or "(none)")
    print("attribution_honest:", results["attribution_honest"])
    a = results["answerable"]
    print(f"answerable ({a['top_note_present']} got a note): top note "
          f"{a['top_note_correct']}/{a['top_note_present']} correct")
    u = results["unanswerable"]
    print(f"unanswerable: sources={u['sources']}")


if __name__ == "__main__":
    main()
