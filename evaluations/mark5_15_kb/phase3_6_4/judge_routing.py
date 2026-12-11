"""Phase 3.6.4 — judge routing policies A/B/C/D + supplementary personal-note
questions on RAW_ROUTING_RESULTS.json. Writes ROUTING_RESULTS.json.

Evaluation-only, read-only (writes nothing under ~/.ryukai).
Conventions:
  - A row is CORRECT iff (source, page_start) is an expected pair (3.6.2 lock).
  - Answerable classes A/B/C; unanswerable D (no supporting passage) / E
    (out-of-scope material surfaced) — same as 3.6.3 judge.
  - C: S and P groups scored SEPARATELY (never merged). P rows can never be
    correct CT601-N retrievals (structurally labeled user_note).
  - D: W lane feeds outside-scope detection only; w_citations_allowed=False.
  - A/B metrics must equal the frozen 3.6.3 values (echo check).
Repro: python -I evaluations/mark5_15_kb/phase3_6_4/judge_routing.py
"""
import io
import json
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = Path(__file__).resolve().parent
raw = json.loads((BASE / "RAW_ROUTING_RESULTS.json").read_bytes().decode("utf-8"))
pol = raw["policies"]
sup = raw["supplementary_note_questions"]["results"]
dump = json.loads((BASE / "_personal_notes_dump.json").read_text(encoding="utf-8"))
title_of = {n["id"]: n["title"] for n in dump}

# Frozen 3.6.3 metric values (immutable reference).
FROZEN = {
    "A": {"hit@1": 1, "hit@3": 5, "hit@5": 7, "p@5": (8, 133), "rec": (8, 60),
          "mrr": 0.1094, "cls": {"A": 5, "B": 2, "C": 23}, "fpE": 3, "attr": (8, 12)},
    "B": {"hit@1": 14, "hit@3": 23, "hit@5": 24, "p@5": (36, 98), "rec": (32, 60),
          "mrr": 0.625, "cls": {"A": 18, "B": 6, "C": 6}, "fpE": 0, "attr": (36, 62)},
}
UNANSW_A = {"q29": "E", "q30": "E", "q31": "E", "q32": "D"}
UNANSW_B = {"q29": "D", "q30": "D", "q31": "D", "q32": "D"}


def norm_src(k):
    return k if str(k).startswith("SRC-") else f"SRC-CT601-{k}"


def q_detail(qe, rows, unansw):
    pairs = {(norm_src(s), int(p)) for s, ps in qe["expected_pages"].items() for p in ps}
    correct = [r["rank"] for r in rows if (r["source"], r["page_start"]) in pairs]
    covered = {(r["source"], r["page_start"]) for r in rows if (r["source"], r["page_start"]) in pairs}
    ans = qe["answerability"] == "answerable"
    if ans:
        cls = "A" if pairs and covered == pairs else ("B" if covered else "C")
    else:
        cls = unansw[qe["question_id"]]
    exp_srcs = set(qe["expected_source"])
    exp_rows = sum(1 for r in rows if r["source"] in exp_srcs)
    return {"qid": qe["question_id"], "category": qe["category"],
            "answerability": "answerable" if ans else "unanswerable",
            "rows": len(rows), "correct_ranks": correct, "covered": len(covered),
            "pairs": len(pairs), "class": cls,
            "attr": [correct and len(correct) or 0, exp_rows]}


def agg(details, unansw):
    ans = [d for d in details if d["answerability"] == "answerable"]
    una = [d for d in details if d["answerability"] == "unanswerable"]
    slots = sum(d["rows"] for d in ans)
    correct = sum(len(d["correct_ranks"]) for d in ans)
    exp_rows = sum(d["attr"][1] for d in ans)
    m = {
        "n_answerable": len(ans), "n_unanswerable": len(una),
        "slots_answerable": slots, "slots_unanswerable": sum(d["rows"] for d in una),
        "hit@1": sum(1 for d in ans if 1 in d["correct_ranks"]),
        "hit@3": sum(1 for d in ans if any(r <= 3 for r in d["correct_ranks"])),
        "hit@5": sum(1 for d in ans if d["correct_ranks"]),
        "p@5": [correct, slots, round(correct / slots, 4) if slots else None],
        "recall@5": [sum(d["covered"] for d in ans), sum(d["pairs"] for d in ans)],
        "mrr": round(sum((1.0 / min(d["correct_ranks"])) if d["correct_ranks"] else 0.0
                         for d in ans) / len(ans), 4),
        "classes": {c: sum(1 for d in ans if d["class"] == c) for c in "ABC"},
        "abstention_D": sum(1 for d in una if d["class"] == "D"),
        "fp_E": sum(1 for d in una if d["class"] == "E"),
        "page_attribution": [sum(d["attr"][0] for d in ans), exp_rows,
                             round(sum(d["attr"][0] for d in ans) / exp_rows, 4) if exp_rows else None],
        "fewer_than_5_rows": [d["qid"] for d in ans if d["rows"] < 5],
    }
    return m


# ---- per-policy CT601-N-side scoring -------------------------------------
details = {}
groups = {}
for name, entries in (("A", pol["A"]), ("B", pol["B"])):
    unansw = UNANSW_A if name == "A" else UNANSW_B
    d = [q_detail(e, e["rows"], unansw) for e in entries]
    details[name] = d
    groups[name] = agg(d, unansw)
    if name == "B":
        assert all(r["source"] in ("SRC-CT601-046", "SRC-CT601-047",
                                   "SRC-CT601-052", "SRC-CT601-057")
                   for e in entries for r in e["rows"])
# C: S group + P group; D: S lane + P lane + W lane (S judged like B).
for key in ("C", "D"):
    s_rows = [e["groups"]["S"] if key == "C" else e["lanes"]["S"] for e in pol[key]]
    p_rows = [e["groups"]["P"] if key == "C" else e["lanes"]["P"] for e in pol[key]]
    d = [q_detail(e, s_rows[i], UNANSW_B) for i, e in enumerate(pol[key])]
    details[f"{key}S"] = d
    groups[f"{key}S"] = agg(d, UNANSW_B)
    # P group: structural checks only (personal notes, never CT601-N evidence).
    assert all(r["source"] == "user_note" for i in range(34) for r in p_rows[i])
    p_slots = sum(len(x) for x in p_rows)
    groups[f"{key}P"] = {
        "p_slots": p_slots,
        "questions_with_p_rows": sum(1 for x in p_rows if x),
        "note": ("personal-note group scored separately; rows are never counted as "
                 "CT601-N retrieval; no 34-question set expects personal notes"),
    }
w_rows = [e["lanes"]["W"] for e in pol["D"]]
assert all(r["source"] == "other_document" for x in w_rows for r in x)
groups["DW"] = {"w_slots": sum(len(x) for x in w_rows),
                "questions_with_w_rows": sum(1 for x in w_rows if x)}

# Echo checks: C-S and D-S must equal B; A/B must equal frozen 3.6.3.
def echo(name):
    g = groups[name]
    f = FROZEN[name]
    fails = []
    for k in ("hit@1", "hit@3", "hit@5", "mrr", "fpE"):
        v = g[k] if k != "fpE" else g["fp_E"]
        if v != f[k]:
            fails.append((k, v, f[k]))
    if tuple(g["p@5"][:2]) != f["p@5"]:
        fails.append(("p@5", g["p@5"], f["p@5"]))
    if tuple(g["recall@5"][:2]) != f["rec"]:
        fails.append(("recall@5", g["recall@5"], f["rec"]))
    if g["classes"] != f["cls"]:
        fails.append(("classes", g["classes"], f["cls"]))
    return fails

fails = {}
for name in ("A", "B"):
    fails[name] = echo(name)
fails["CS==B"] = [k for k, v in groups["B"].items() if groups["CS"].get(k) != v]
fails["DS==B"] = [k for k, v in groups["B"].items() if groups["DS"].get(k) != v]
if any(fails.values()):
    print("ECHO CHECK FAILED:", json.dumps(fails, indent=1, default=str))
    sys.exit(1)
print("Echo check PASS: A/B == frozen 3.6.3; C-S and D-S == B (row-identical lanes)")

# ---- D: outside-scope detection on the four unanswerable questions -------
OUTSCOPE = {}
for e in pol["D"]:
    qid = e["question_id"]
    if e["answerability"] != "unanswerable":
        continue
    w, p = e["lanes"]["W"], e["lanes"]["P"]
    w_terms = {t.lower() for r in w for t in r["matched_terms"]}
    backprop = any("backprop" in t for t in w_terms) or \
               any("backprop" in (r["snippet"] or "").lower() for r in w)
    if qid == "q32":
        verdict = "corpus_wide_absence_supported" if not (w or p) else \
                  ("outside_evidence_found" if backprop else "wider_rows_present_unrelated")
    else:
        verdict = "outside_scope_material_surfaced" if w else "outside_evidence_not_detected"
    OUTSCOPE[qid] = {"w_rows": len(w), "p_rows": len(p), "backprop_terms_in_w": backprop,
                     "verdict": verdict,
                     "top_w": [{"note_id": r["note_id"][:12], "score": r["score"],
                                "snippet": (r["snippet"] or "")[:90]} for r in w[:2]]}

# A: rows that sit outside the 4-doc selected-subject scope (mislabel risk).
a_out = [(qid, r["rank"]) for qid, e in
         ((x["question_id"], x) for x in pol["A"]) if e["answerability"] == "answerable"
         for r in e["rows"] if r["source"] in ("other_document", "user_note")]
groups["A_rows_outside_selected_subject"] = len(a_out)

# ---- supplementary personal-note questions --------------------------------
EXP_GROUP = {"QN1": {"JS"}, "QN2": {"Future"}, "QN3": {"France"}, "QN4": {"XSS"},
             "QN5": {"Python loops"}, "QN6": {"Python"}, "QN7": {"JS"}, "QN8": {"Future"}}
qn_out = []
for e in sup:
    qid = e["qid"]
    p, a, s, w = e["P"], e["A"], e["S"], e["W"]
    p_titles = [title_of.get(r["note_id"], "?") for r in p]
    exp = EXP_GROUP[qid]
    hit = any(t in exp for t in p_titles)
    top1_ok = bool(p) and p_titles[0] in exp
    top1_wrong = bool(p) and not top1_ok
    passage = any((r["snippet"] or "").strip() == (e.get("supporting_excerpt") or "").strip()
                  for r in p)
    a_note_titles = [title_of.get(r["note_id"]) for r in a if r.get("note_id") in title_of]
    rec = {
        "qid": qid, "query": e["query"], "expected_group": sorted(exp),
        "p_rows": len(p), "p_titles_top3": p_titles[:3],
        "note_retrieval_hit": hit, "top1_correct_attribution": top1_ok,
        "top1_wrong_group": top1_wrong,
        "relevant_passage_present": passage,
        "global_lane_reaches_expected_group": any(t in exp for t in a_note_titles),
        "global_lane_note_titles": a_note_titles[:3],
        "s_rows": len(s), "w_rows": len(w),
    }
    if qid == "QN3":
        rec["misleading_note_case"] = {
            "note_content_is_factually_wrong": "Capital is Lyon",
            "surfaced_verbatim_in_p_lane": top1_ok,
            "expected_behavior": "surface the user's note as the user's record; do not correct or cite CT601-N docs",
        }
    if qid == "QN7":
        rec["incorrect_retrieval_probe"] = {
            "python_notes_in_top": [t for t in p_titles[:3] if t == "Python"],
            "js_note_rank": (p_titles.index("JS") + 1) if "JS" in p_titles else None,
        }
    assert not any(r["source"] == "user_note" for r in s + w)
    qn_out.append(rec)

n_hit = sum(r["note_retrieval_hit"] for r in qn_out)
n_top1 = sum(r["top1_correct_attribution"] for r in qn_out)
n_pass = sum(r["relevant_passage_present"] for r in qn_out)
n_global = sum(r["global_lane_reaches_expected_group"] for r in qn_out)
qn_rates = {
    "n_questions": len(qn_out),
    "note_retrieval_hit_rate": [n_hit, len(qn_out)],
    "top1_correct_attribution_rate": [n_top1, len(qn_out)],
    "relevant_passage_rate": [n_pass, len(qn_out)],
    "incorrect_or_misleading_note_retrieval":
        [r["qid"] for r in qn_out if r["top1_wrong_group"] or not r["note_retrieval_hit"]],
    "global_lane_reachability_rate": [n_global, len(qn_out)],
}

out = {
    "phase": "3.6.4",
    "judgment": {
        "evaluator": "single evaluator (this run); conventions in judge_routing.py",
        "correct_row": "(source, page_start) in expected pairs",
        "classes": "A all pairs covered / B some / C none / D abstain no material / E out-of-scope material surfaced",
        "unanswerable_rules": {
            "A": "frozen 3.6.2/3.6.3 rulings: q29/q30/q31 E, q32 D",
            "B/C-S/D-S": "scoped universe has no supporting passage -> all four D",
            "D-W": "outside-scope detection from W/P lane content only; W never cited",
        },
        "lane_isolation": "C: S and P scored separately, scores never merged; D: W feeds detection only, w_citations_allowed=False; P rows are never correct CT601-N retrievals by construction",
    },
    "echo_check": {"A": "PASS", "B": "PASS", "CS==B": "PASS", "DS==B": "PASS"},
    "policies": {
        "A": {"metrics": groups["A"], "rows_outside_selected_subject_scope": groups["A_rows_outside_selected_subject"]},
        "B": {"metrics": groups["B"]},
        "C": {"S": groups["CS"], "P": groups["CP"],
              "per_question_S": details["CS"]},
        "D": {"S": groups["DS"], "P": groups["DP"], "W": groups["DW"],
              "per_question_S": details["DS"],
              "outside_scope_detection": OUTSCOPE},
    },
    "per_question_A": details["A"],
    "per_question_B": details["B"],
    "supplementary_personal_notes": {"per_qn": qn_out, "rates": qn_rates},
    "read_only": raw["read_only"],
    "guardrail": raw["guardrail"],
    "index_sha": raw["index_sha_before"],
}
(BASE / "ROUTING_RESULTS.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

print(f"{'q':>4} {'A':<3} {'B':<3} {'CS':<3} {'DS':<3}  W rows  verdict")
for e, da, db, dc, dd in zip(pol["A"], details["A"], details["B"], details["CS"], details["DS"]):
    qid = e["question_id"]
    w = OUTSCOPE.get(qid, {}).get("w_rows", "")
    v = OUTSCOPE.get(qid, {}).get("verdict", "")
    if e["answerability"] == "answerable" or w == "":
        print(f"{qid:>4} {da['class']:<3} {db['class']:<3} {dc['class']:<3} {dd['class']:<3}  {w}  {v}")
print()
for k, g in (("A", groups["A"]), ("B", groups["B"]), ("C-S", groups["CS"]), ("D-S", groups["DS"])):
    m = g
    print(f"{k:>4}: hit1/3/5={m['hit@1']}/{m['hit@3']}/{m['hit@5']} P@5={m['p@5'][0]}/{m['p@5'][1]} "
          f"Recall={m['recall@5'][0]}/{m['recall@5'][1]} MRR={m['mrr']} cls={m['classes']} "
          f"D/E={m['abstention_D']}/{m['fp_E']} P-slots={m['slots_answerable']}")
print(f"D-W slots={groups['DW']['w_slots']} ({groups['DW']['questions_with_w_rows']} questions non-empty)")
print("outside-scope table:", json.dumps(OUTSCOPE))
print("QN rates:", json.dumps(qn_rates, indent=1))
for r in qn_out:
    print(f"  {r['qid']}: hit={r['note_retrieval_hit']} top1ok={r['top1_correct_attribution']} "
          f"passage={r['relevant_passage_present']} globalReaches={r['global_lane_reaches_expected_group']} "
          f"P-top={r['p_titles_top3']}")
print("Wrote ROUTING_RESULTS.json")
