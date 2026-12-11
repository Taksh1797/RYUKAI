"""Phase 3.6.6 — regression runner for the shipped scope-aware routing.

Read-only against the real note store (asserts index SHA256 unchanged and
equal to the frozen 3.6.4 value before finishing).

What it measures:
  1. S-lane guardrail: shipped production search (T1 alias expansion) on
     the frozen 34 questions must equal the frozen 3.6.3 B rows row-for-row
     (note_id + score per rank). T1 is a no-op on the 34 (no query
     contains an alias phrase), so this check proves no S-lane regression.
  2. P-lane T0-vs-T1 on the frozen 34: new P-hits under shipped T1 vs T0
     (T0 = production search with QUERY_ALIASES blanked; expect 0 new).
  3. QN set (QN1–QN8): hit status under T0 and T1; QN5 pins the known
     tie-limitation (target in/out of top-5, not a rank assertion).
  4. No-subject D1–D6 set (expectations frozen in 3.6.5) re-run against
     the shipped lane split P/S/W, plus the shipped routing responses
     (no-subject and subject mode) through _reproduce_chat.

Repro: python -I evaluations/mark5_15_kb/phase3_6_6/run_regression.py
Writes: ROUTING_REGRESSION_RESULTS.json in this directory.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

import src.study_assistant as sa  # noqa: E402
from src.router import Router  # noqa: E402

NOTES_DIR = Path.home() / ".ryukai" / "notes"
FROZEN_INDEX_SHA = "048baf59d3307e8e29b5f90d87340a643283c974cc5c72bcc535912639d3099f"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_inputs():
    q34 = json.loads((HERE.parent / "phase3_6_2" / "QUESTION_SET.json").read_text(encoding="utf-8"))
    acc = json.loads((HERE.parent / "phase3_6_4" / "CORPUS_ACCOUNTING.json").read_text(encoding="utf-8"))
    qn = json.loads((HERE.parent / "phase3_6_4" / "SUPPLEMENTARY_NOTE_QUESTIONS.json").read_text(encoding="utf-8"))
    frozen = json.loads((HERE.parent / "phase3_6_3" / "RAW_MODE_RESULTS.json").read_bytes().decode("utf-8"))["results"]
    frozen_B = {e["question_id"]: e["rows"] for e in frozen["B"]}
    d5 = json.loads((HERE.parent / "phase3_6_5" / "NO_SUBJECT_ROUTING_RESULTS.json").read_text(encoding="utf-8"))
    d_set = {d["qid"]: d for d in d5["no_subject_set"]}
    return q34, acc, qn, frozen_B, d_set


class LaneStore(sa.NoteStore):
    def __init__(self, notes_dir, lane_ids):
        super().__init__(notes_dir)
        keep = set(lane_ids)
        self._index = [e for e in self._index if e["id"] in keep]


def shape(store_rows, lane):
    rows = []
    for rank, r in enumerate(store_rows, 1):
        rows.append({"rank": rank, "note_id": r["id"], "lane": lane,
                     "title": r.get("title", ""), "score": r.get("score"),
                     "matched_terms": r.get("matched_terms", []),
                     "has_doc": bool(r.get("doc"))})
    return rows


def qn_hit(rows, spec):
    ids_in = [r["note_id"] for r in rows]
    exp = spec.get("expected_note_ids")
    top1 = rows[0] if rows else None
    if isinstance(exp, str) and exp.startswith("group:"):
        grp = exp.split(":", 1)[1].split(" (", 1)[0]
        top1_ok = bool(top1) and top1.get("title") == grp
        return {"rows": len(rows), "hit": any(r.get("title") == grp for r in rows),
                "top1_note": top1["note_id"] if top1 else None, "top1_group_ok": top1_ok}
    ids = list(exp) if isinstance(exp, list) else [exp]
    hit = any(any(n.startswith(i) for n in ids_in) for i in ids)
    top1_ok = top1 is not None and any(top1["note_id"].startswith(i) for i in ids)
    return {"rows": len(rows), "hit": hit,
            "top1_note": top1["note_id"] if top1 else None, "top1_group_ok": top1_ok}


def main():
    q34, acc, qn_spec_set, frozen_B, d_set = load_inputs()
    lane_ids = acc["lane_ids"]
    assert len(lane_ids["P"]) == 69 and len(lane_ids["S"]) == 1961, "lane sizes changed"

    sha_before = sha256(NOTES_DIR / "index.json")
    assert sha_before == FROZEN_INDEX_SHA, f"index changed: {sha_before[:16]}"

    qn_pairs = [(q["qid"], q["query"]) for q in qn_spec_set["questions"]]
    q34_pairs = [(q["question_id"], q["question"]) for q in q34["questions"]]

    p_t1 = LaneStore(NOTES_DIR, lane_ids["P"])
    s = LaneStore(NOTES_DIR, lane_ids["S"])
    w = LaneStore(NOTES_DIR, lane_ids["W"])

    # ---- 1. S-lane guardrail: shipped search vs frozen 3.6.3 B rows
    s_guard = {"mismatches": []}
    for qid, q in q34_pairs:
        fresh = shape(s.search(q), "S")
        fb = frozen_B[qid]
        ok = len(fresh) == len(fb) and all(
            (a["note_id"], a["score"]) == (b["note_id"], b["score"])
            for a, b in zip(fresh, fb))
        s_guard[qid] = "ok" if ok else "MISMATCH"
        if not ok:
            s_guard["mismatches"].append(qid)
    s_guard["q34_row_for_row_match"] = not s_guard["mismatches"]

    # ---- 2 + 3. P-lane T0 vs T1 (T0 = blanked aliases)
    out_aliases = dict(sa.QUERY_ALIASES)
    sa.QUERY_ALIASES = {}
    p_t0_34 = {qid: shape(p_t1.search(q), "P") for qid, q in q34_pairs}
    p_t0_qn = {qid: qn_hit(shape(p_t1.search(q), "P"), spec)
               for (qid, q), spec in zip(qn_pairs, qn_spec_set["questions"])}
    sa.QUERY_ALIASES = out_aliases  # restore: T1 == production behavior
    p_t1_34 = {qid: shape(p_t1.search(q), "P") for qid, q in q34_pairs}
    p_t1_qn = {qid: qn_hit(shape(p_t1.search(q), "P"), spec)
               for (qid, q), spec in zip(qn_pairs, qn_spec_set["questions"])}

    base_ids = {qid: {r["note_id"] for r in rows} for qid, rows in p_t0_34.items()}
    new_hits = {qid: sorted({r["note_id"] for r in p_t1_34[qid]} - base_ids[qid])
                for qid in p_t1_34 if {r["note_id"] for r in p_t1_34[qid]} - base_ids[qid]}
    p_diff = {"new_p_hits_T1_vs_T0_on_34": new_hits, "n_new": sum(len(v) for v in new_hits.values())}

    # ---- 4. D-set under shipped lane split + shipped routing responses
    full = sa.NoteStore(NOTES_DIR)
    router = Router(device="cpu")
    d_runs, routing = {}, {}
    for qid, d in d_set.items():
        q = d["query"]
        p_rows = shape(p_t1.search(q), "P")
        s_rows = shape(s.search(q), "S")
        w_rows = shape(w.search(q), "W")
        d_runs[qid] = {
            "type": d["type"], "expected": d["expected"],
            "p_rows": p_rows, "s_rows": s_rows, "w_rows": w_rows,
            "p_group_titles": sorted({r["title"] for r in p_rows}),
            "verdict_actual": {"p_rows": len(p_rows), "s_rows": len(s_rows),
                               "w_discovery_present": len(w_rows) > 0},
        }
        no_subj = sa._reproduce_chat(router, full, q, subject=None)
        subj = sa._reproduce_chat(router, full, q, subject="CT601-N")
        routing[qid] = {
            "no_subject": {"route": no_subj["route"], "answer": no_subj["answer"],
                           "note_id": no_subj["note_id"], "doc": bool(no_subj["doc"]),
                           "p": len(no_subj["groups"]["P"]["rows"]),
                           "s": len(no_subj["groups"]["S"]["rows"]),
                           "w": len(no_subj["groups"]["W"]["rows"]),
                           "s_discovery_only": no_subj["groups"]["S"]["discovery_only"],
                           "w_citations_allowed": no_subj["groups"]["W"]["w_citations_allowed"]},
            "subject": {"route": subj["route"], "answer": subj["answer"],
                        "note_id": subj["note_id"], "doc": bool(subj["doc"]),
                        "p": len(subj["groups"]["P"]["rows"]),
                        "s": len(subj["groups"]["S"]["rows"]),
                        "w": len(subj["groups"]["W"]["rows"])},
        }
    # QN routing responses (no-subject: P-only answer rule)
    qn_routing = {}
    for qid, q in qn_pairs:
        no_subj = sa._reproduce_chat(router, full, q, subject=None)
        qn_routing[qid] = {
            "route": no_subj["route"], "answer": no_subj["answer"][:80],
            "note_id": no_subj["note_id"], "p": len(no_subj["groups"]["P"]["rows"])}

    # citation-eligibility sweep: P-lane rows must never carry doc/page provenance
    all_p = [r for coll in (p_t0_34, p_t1_34) for rows in coll.values() for r in rows]
    all_p += [r for qid in d_set for r in d_runs[qid]["p_rows"]]
    cite_viol = [r for r in all_p if r.get("has_doc")]

    sha_after = sha256(NOTES_DIR / "index.json")
    read_only = sha_before == sha_after

    result = {
        "phase": "3.6.6",
        "date": "2026-12-11",
        "production_code": "shipped T1 in NoteStore.search + lane split in _reproduce_chat",
        "index_sha_before": sha_before,
        "index_sha_after": sha_after,
        "index_sha_matches_frozen_3_6_4": sha_after == FROZEN_INDEX_SHA,
        "read_only": read_only,
        "s_lane_guardrail": s_guard,
        "p_lane_t0_vs_t1": p_diff,
        "qn_T0": p_t0_qn,
        "qn_T1": p_t1_qn,
        "qn5_known_limitation": {
            "target": "e7010fd1-8423-4528-bfc4-fb375a1b1926",
            "T1_top1": p_t1_qn.get("QN5", {}).get("top1_note"),
            "T1_target_in_top5": p_t1_qn.get("QN5", {}).get("hit"),
            "note": "same-family tie at 6.2792; top-1 not guaranteed; limitation pinned, not fixed",
        },
        "no_subject_d_set": d_runs,
        "routing_responses": routing,
        "qn_routing_no_subject": qn_routing,
        "citation_eligibility": {"p_rows_with_doc_provenance": len(cite_viol),
                                 "violations": cite_viol[:5],
                                 "note": "P-lane rows must never carry doc/page provenance"},
    }
    (HERE / "ROUTING_REGRESSION_RESULTS.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    print("read_only:", read_only, "| sha:", sha_before[:16], "| frozen-ok:", sha_after == FROZEN_INDEX_SHA)
    print("S guardrail row-for-row:", s_guard["q34_row_for_row_match"], s_guard["mismatches"] or "")
    print("P-lane new hits T1 vs T0 on 34:", p_diff["n_new"])
    print("QN T0:", {k: p_t0_qn[k]["hit"] for k in p_t0_qn})
    print("QN T1:", {k: p_t1_qn[k]["hit"] for k in p_t1_qn})
    for qid in d_runs:
        if qid in d_set:
            print(qid, d_runs[qid]["type"], "->", d_runs[qid]["verdict_actual"])
    print("P citation violations:", len(cite_viol))


if __name__ == "__main__":
    main()
