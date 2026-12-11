"""Phase 3.6.2, Phase 2 — run the UNCHANGED production retrieval path per question.

Read-only: loads the live NoteStore (default ~/.ryukai/notes), calls
NoteStore.search(query) exactly as the app does (top-K=5, threshold 0.1,
_cap_documents), and records raw rankings + mechanical flags.
Ground truth is NEVER passed to the retrieval code; only the question text is the query.

Reproducible command:
    python -I evaluations/mark5_15_kb/phase3_6_2/phase2_retrieval.py
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from src.study_assistant import NoteStore  # noqa: E402

NOTES_DIR = Path.home() / ".ryukai" / "notes"

DOC2SRC = {
    "doc-9de2dba4242da78e": "SRC-CT601-046",
    "doc-fd9bdd1401a77d94": "SRC-CT601-047",
    "doc-a1ad598f66c898d0": "SRC-CT601-052",
    "doc-e141686cdf4e9fe7": "SRC-CT601-057",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _expand(pg: str):
    """'5' -> [5]; '35-37' -> [35,36,37]."""
    if "-" in pg:
        a, b = pg.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(pg)]


def parse_expected_pages(spec, default_src):
    """Normalize expected_pages to {source_label: [pages]}."""
    out = {}
    for item in spec:
        if isinstance(item, str) and ":" in item:
            src, pg = item.split(":", 1)
            out[src] = out.get(src, []) + _expand(pg)
        else:
            out[default_src] = out.get(default_src, []) + [int(item)]
    return out


def main() -> None:
    qs = json.loads((HERE / "QUESTION_SET.json").read_text(encoding="utf-8"))
    index_sha_before = sha256(NOTES_DIR / "index.json")

    store = NoteStore(NOTES_DIR)
    n_notes = len(store.list())

    results = []
    for q in qs["questions"]:
        default_src = q["expected_source"][0] if q["expected_source"] else None
        exp_pages = parse_expected_pages(q["expected_pages"], default_src) if q["expected_pages"] else {}

        rows = store.search(q["question"])
        row_recs = []
        for rank, r in enumerate(rows, 1):
            doc = r.get("doc")
            doc_id = doc.get("doc_id") if doc else None
            if doc_id and doc_id in DOC2SRC:
                source = DOC2SRC[doc_id]
            elif doc_id:
                source = "other_document"
            else:
                source = "user_note" if not r["id"].startswith("ch-") else "chunk_no_doc"
            row_recs.append({
                "rank": rank,
                "note_id": r["id"],
                "source": source,
                "doc_id": doc_id,
                "page_start": doc.get("page_start") if doc else None,
                "page_end": doc.get("page_end") if doc else None,
                "score": r.get("score"),
                "matched_terms": r.get("matched_terms", []),
                "title": r.get("title", ""),
                "snippet": (r.get("content") or "")[:240],
            })

        srcs_in_top = [r_["source"] for r_ in row_recs]
        # mechanical flags only — no relevance judgments here (Phase 3)
        exp_present = {
            src: [p for p in pages
                  if any(r_["source"] == src
                         and r_["page_start"] is not None
                         and r_["page_start"] <= p <= r_["page_end"]
                         for r_ in row_recs)]
            for src, pages in exp_pages.items()
        }
        results.append({
            "question_id": q["question_id"],
            "category": q["category"],
            "answerability": q["answerability"],
            "query": q["question"],
            "expected_source": q["expected_source"],
            "expected_pages": exp_pages,
            "rows": row_recs,
            "n_rows": len(row_recs),
            "top1_source": srcs_in_top[0] if srcs_in_top else None,
            "ours_sources_in_top": [s for s in srcs_in_top if s in DOC2SRC.values()],
            "expected_source_in_top": [s for s in q["expected_source"] if s in srcs_in_top],
            "expected_pages_hit": exp_present,
        })

    index_sha_after = sha256(NOTES_DIR / "index.json")
    out = {
        "phase": "3.6.2-phase2",
        "date": "2026-12-11",
        "retrieval_path": "src.study_assistant.NoteStore.search(query) — unchanged production path; top-K=5, threshold=0.1, per-doc cap 2",
        "notes_indexed_at_run": n_notes,
        "index_sha_before": index_sha_before,
        "index_sha_after": index_sha_after,
        "read_only": index_sha_before == index_sha_after,
        "note": "Relevance / passage-support judgments are added in Phase 3 classification; this file records raw rankings plus mechanical expected-source/expected-page flags only.",
        "results": results,
    }
    out_path = HERE / "PHASE3_6_2_RETRIEVAL_RESULTS.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path} ({len(results)} questions, {out['notes_indexed_at_run']} notes indexed)")
    print("read_only:", out["read_only"])
    for r_ in results:
        t1 = r_["top1_source"] or "EMPTY"
        mark = "" if not r_["expected_source"] else ("+" if r_["expected_source_in_top"] else "-")
        print(f'{r_["question_id"]:>4} {mark} top1={t1:<18} ours_in_top={len(r_["ours_sources_in_top"])} n_rows={r_["n_rows"]}')


if __name__ == "__main__":
    main()
