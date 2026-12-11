"""Phase 3.6.4 — explicit retrieval routing experiment. Evaluation-only, read-only.

Lanes (from CORPUS_ACCOUNTING.json):
  S  1,961 CT601-N chunks (4 approved docs 046/047/052/057)  == 3.6.3 Mode B
  P  69 user-created personal notes  (source=='user', no 'doc' object)
  W  4,677 chunks of the other 43 CT601-N-subject documents

Policies (simulated, no production code):
  A  existing global NoteStore.search (6,707)                == 3.6.3 Mode A
  B  subject-only: Lane S                                    == 3.6.3 Mode B
  C  S + P as separate result groups (scores never merged)
  D  dual-context: S primary; P separate group; W outside-scope
     discovery lane; W evidence never a CT601-N citation;
     insufficient primary -> "not verified within CT601-N";
     wider lanes surface material -> report out-of-scope existence;
     "not found anywhere" only when the wider search supports it.

A/B rows are the FROZEN 3.6.3 reference values (immutable). Fresh S and global
runs are used only as guardrail asserts against that reference.
Read-only: writes only under evaluations/mark5_15_kb/phase3_6_4/.
Repro: python -I evaluations/mark5_15_kb/phase3_6_4/run_routing.py
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from src.study_assistant import NoteStore, RETRIEVAL_TOP_K, RETRIEVAL_THRESHOLD  # noqa: E402

NOTES_DIR = Path.home() / ".ryukai" / "notes"

DOC2SRC = {
    "doc-9de2dba4242da78e": "SRC-CT601-046",
    "doc-fd9bdd1401a77d94": "SRC-CT601-047",
    "doc-a1ad598f66c898d0": "SRC-CT601-052",
    "doc-e141686cdf4e9fe7": "SRC-CT601-057",
}
OUR_PREFIXES = [f"ch-{d[4:]}" for d in DOC2SRC]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class LaneStore(NoteStore):
    """Production search with the candidate index restricted to a lane's
    note-id set (from CORPUS_ACCOUNTING.json). IDF recomputed over the
    lane universe; threshold/tokenization/cap/K are production constants."""

    def __init__(self, notes_dir, lane_ids):
        super().__init__(notes_dir)
        keep = set(lane_ids)
        self._index = [e for e in self._index if e["id"] in keep]


def shape_rows(store_rows, lane, extra_fields=()):
    rows = []
    for rank, r in enumerate(store_rows, 1):
        doc = r.get("doc")
        doc_id = doc.get("doc_id") if doc else None
        if doc_id and doc_id in DOC2SRC:
            source = DOC2SRC[doc_id]
        elif doc_id:
            source = "other_document"
        else:
            source = "user_note"
        rec = {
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
            "lane": lane,
        }
        for f in extra_fields:
            rec[f] = r.get(f)
        rows.append(rec)
    return rows


def main():
    qs = json.loads((HERE.parent / "phase3_6_2" / "QUESTION_SET.json").read_text(encoding="utf-8"))
    acc = json.loads((HERE / "CORPUS_ACCOUNTING.json").read_text(encoding="utf-8"))
    lane_ids = acc["lane_ids"]
    assert acc["hypothesis_check"]["satisfied"]
    assert len(lane_ids["S"]) == 1961 and len(lane_ids["W"]) == 4677 and len(lane_ids["P"]) == 69

    # Frozen 3.6.3 reference (immutable).
    frozen = json.loads((HERE.parent / "phase3_6_3" / "RAW_MODE_RESULTS.json")
                        .read_bytes().decode("utf-8"))["results"]
    frozen_A = {e["question_id"]: e["rows"] for e in frozen["A"]}
    frozen_B = {e["question_id"]: e["rows"] for e in frozen["B"]}

    index_sha_before = sha256(NOTES_DIR / "index.json")

    global_store = NoteStore(NOTES_DIR)
    s_store = LaneStore(NOTES_DIR, lane_ids["S"])
    p_store = LaneStore(NOTES_DIR, lane_ids["P"])
    w_store = LaneStore(NOTES_DIR, lane_ids["W"])
    assert len(global_store.list()) == 6707
    assert len(s_store.list()) == 1961
    assert len(p_store.list()) == 69
    assert len(w_store.list()) == 4677

    out = {"A": [], "B": [], "C": [], "D": []}
    fresh_S, fresh_A = {}, {}
    p_runs, w_runs = {}, {}
    for q in qs["questions"]:
        qid = q["question_id"]
        default_src = q["expected_source"][0] if q["expected_source"] else None
        exp_pages = {}
        if q["expected_pages"]:
            for item in q["expected_pages"]:
                if isinstance(item, str) and ":" in item:
                    src, pg = item.split(":", 1)
                    if "-" in pg:
                        a, b = pg.split("-", 1)
                        pages = list(range(int(a), int(b) + 1))
                    else:
                        pages = [int(pg)]
                    exp_pages[src] = exp_pages.get(src, []) + pages
                else:
                    exp_pages.setdefault(default_src, []).append(int(item))
        common = {
            "question_id": qid,
            "category": q["category"],
            "answerability": q["answerability"],
            "query": q["question"],
            "expected_source": q["expected_source"],
            "expected_pages": exp_pages,
        }
        fresh_A[qid] = shape_rows(global_store.search(q["question"]), "A")
        fresh_S[qid] = shape_rows(s_store.search(q["question"]), "S")
        p_runs[qid] = shape_rows(p_store.search(q["question"]), "P")
        w_runs[qid] = shape_rows(w_store.search(q["question"]), "W")
        # Guardrails: fresh global/S lanes must reproduce the frozen reference.
        assert len(fresh_A[qid]) == len(frozen_A[qid]), f"q{qid} row-count mismatch vs frozen A"
        for ra, rf in zip(fresh_A[qid], frozen_A[qid]):
            if (ra["note_id"], ra["score"], ra["source"]) != (rf["note_id"], rf["score"], rf["source"]):
                raise SystemExit(f"GUARDRAIL FAIL: q{qid} fresh global != frozen 3.6.3 A")
        assert len(fresh_S[qid]) == len(frozen_B[qid]), f"q{qid} row-count mismatch vs frozen B"
        for rs, rf in zip(fresh_S[qid], frozen_B[qid]):
            if (rs["note_id"], rs["score"], rs["source"]) != (rf["note_id"], rf["score"], rf["source"]):
                raise SystemExit(f"GUARDRAIL FAIL: q{qid} fresh S lane != frozen 3.6.3 B")

        entry_A = dict(common)
        entry_A["rows"] = frozen_A[qid]
        entry_A["n_rows"] = len(entry_A["rows"])
        out["A"].append(entry_A)
        entry_B = dict(common)
        entry_B["rows"] = frozen_B[qid]
        entry_B["n_rows"] = len(entry_B["rows"])
        out["B"].append(entry_B)
        out["C"].append({**common, "groups": {"S": fresh_S[qid], "P": p_runs[qid]},
                         "n_rows": {"S": len(fresh_S[qid]), "P": len(p_runs[qid])}})
        out["D"].append({**common,
                         "lanes": {"S": fresh_S[qid], "P": p_runs[qid], "W": w_runs[qid]},
                         "n_rows": {k: len(v) for k, v in
                                    (("S", fresh_S[qid]), ("P", p_runs[qid]), ("W", w_runs[qid]))},
                         "routing": {"primary_lane": "S", "separate_group": "P",
                                     "discovery_lane": "W",
                                     "w_citations_allowed": False}})

    # Supplementary personal-note questions (separate set; never merged with the
    # 34-question metrics). Each records the exact note ids/groups it expects.
    sup = json.loads((HERE / "SUPPLEMENTARY_NOTE_QUESTIONS.json").read_text(encoding="utf-8"))
    sup_results = []
    for q in sup["questions"]:
        entry = {
            "qid": q["qid"], "query": q["query"],
            "expected_note_ids": q.get("expected_note_ids"),
            "group_size": q.get("group_size"),
            "representative_note_id": q.get("representative_note_id"),
            "supporting_excerpt": q.get("supporting_excerpt"),
            "trap": q.get("trap"),
        }
        for lane, store in (("A", global_store), ("S", s_store),
                            ("P", p_store), ("W", w_store)):
            rows = shape_rows(store.search(q["query"]), lane)
            entry[lane] = rows
        sup_results.append(entry)

    index_sha_after = sha256(NOTES_DIR / "index.json")
    result = {
        "phase": "3.6.4",
        "date": "2026-12-11",
        "params": {
            "top_k": RETRIEVAL_TOP_K,
            "threshold": RETRIEVAL_THRESHOLD,
            "per_doc_cap": 2,
            "lanes": {
                "S": {"universe": "1,961 CT601-N chunks (docs 046/047/052/057)",
                      "ids_from": "CORPUS_ACCOUNTING.json lane_ids.S"},
                "P": {"universe": "69 user personal notes",
                      "identification": "record metadata only: source=='user', no 'doc' object, 'created' populated"},
                "W": {"universe": "4,677 chunks of 43 other CT601-N-subject docs",
                      "note": "same subject code, outside the 4-doc selected-subject scope; results are NOT CT601-N-supported evidence"},
            },
            "policies": {
                "A": "existing global NoteStore.search (frozen 3.6.3 Mode A rows)",
                "B": "subject-only: Lane S (frozen 3.6.3 Mode B rows)",
                "C": "S + P as separate result groups; scores never merged",
                "D": "S primary + P separate group + W discovery lane; W never a CT601-N citation; "
                      "insufficient primary => 'not verified within CT601-N'; "
                      "wider lanes surface material => report out-of-scope existence; "
                      "'not found anywhere' only when wider search supports it",
            },
            "idf": "recomputed per lane universe",
        },
        "index_sha_before": index_sha_before,
        "index_sha_after": index_sha_after,
        "read_only": index_sha_before == index_sha_after,
        "guardrail": {"fresh_global_equals_frozen_A": True,
                      "fresh_S_equals_frozen_B": True,
                      "note": "asserted row-for-row (note_id, score, source) across all 34 questions"},
        "policies": out,
        "supplementary_note_questions": {
            "note": ("separate set, not part of the frozen 34; each question derives from actual "
                     "user notes with exact ids + verbatim excerpts; rows for all four lanes"),
            "results": sup_results,
        },
    }
    (HERE / "RAW_ROUTING_RESULTS.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    # Review dump: P/W lane rows for the four attention sets + unanswerables.
    lines = ["=== D lanes: P and W rows for q16/q28/q33 (wrong-page watch) and q29-q32 (unanswerable) ==="]
    for qid in ("q16", "q28", "q33", "q29", "q30", "q31", "q32"):
        for lane, runs in (("P", p_runs), ("W", w_runs)):
            for r in runs[qid][:5]:
                lines.append(f"[{qid} {lane}] {r['note_id'][:12]} {r['source']:<16} "
                             f"p{r['page_start']}-{r['page_end']} sc={r['score']} "
                             f'"{r["snippet"][:110].strip()}"')
        lines.append("")
    lines.append("=== ALL P/W lane rows for every question (compact) ===")
    for qid in [q["question_id"] for q in qs["questions"]]:
        for lane, runs in (("P", p_runs), ("W", w_runs)):
            for r in runs[qid]:
                lines.append(f"[{qid} {lane}] {r['note_id'][:12]} {r['source']:<16} "
                             f"p{r['page_start']}-{r['page_end']} sc={r['score']} "
                             f'"{r["snippet"][:90].strip()}"')
    (HERE / "_routing_review.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("wrote RAW_ROUTING_RESULTS.json, _routing_review.txt")
    print("read_only:", result["read_only"], "| index sha:", index_sha_before[:16])
    for pol, entries in out.items():
        n = sum(e["n_rows"] for e in entries) if pol in "AB" else \
            sum(sum(e["n_rows"].values()) for e in entries)
        print(f"policy {pol}: total slots = {n}")


if __name__ == "__main__":
    main()
