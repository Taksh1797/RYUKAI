# Phase 3.6.3 — judge Modes A/B/C on the shared 34-question set and compute
# per-mode metrics with the same definitions/denominators as Phase 3.6.2.
# Evaluation-only: reads RAW_MODE_RESULTS.json, writes EXPERIMENT_RESULTS.json.
# No production, docstore, or index writes.
#
# Judgment convention (locked, single evaluator — recorded in output):
#  - A question's expected ground truth = set of (source, page) pairs from
#    RAW_MODE_RESULTS.json (identical to Phase 3.6.2 QUESTION_SET.json).
#  - A returned row is CORRECT iff its (source, page_start) is an expected pair.
#    (Ground truth is defined by source+page, so label match IS the evidence check.)
#  - Answerable classes: A = ALL expected pairs covered by correct rows;
#    B = some but not all; C = none.
#  - Unanswerable classes: D = no supporting passage in returned rows
#    (correct abstention); E = out-of-scope/supporting material surfaced
#    (false positive). Judged from row content; table + justifications below.
import json, sys, io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = Path(__file__).resolve().parent

raw = json.loads((BASE / "RAW_MODE_RESULTS.json").read_bytes().decode("utf-8"))
results = raw["results"]  # {'A': [34 questions], 'B': [...], 'C': [...]}
params = raw["params"]

# Unanswerable D/E rulings per mode (justifications in NOTES).
UNANSW = {
    "A": {"q29": "E", "q30": "E", "q31": "E", "q32": "D"},  # reused frozen 3.6.2
    "B": {"q29": "D", "q30": "D", "q31": "D", "q32": "D"},
    "C": {"q29": "E", "q30": "E", "q31": "E", "q32": "D"},  # re-judged on Mode C rows
}
UNANSW_NOTES = {
    "A": "Frozen Phase 3.6.2 rulings: q29/q30/q31 surfaced off-topic material (E); q32 returned no backpropagation content (D).",
    "B": "Scoped universe contains no supporting passage for any gap question -> all D. q31's rows are bare in-scope exam stems that mention Wumpus but explain nothing, so they are NOT supporting material -> D. E is structurally unreachable in Mode B: the scope boundary forbids returning out-of-scope material, so a scoped search cannot detect it (reported as a scope-boundary caveat, not an abstention capability).",
    "C": "Re-judged on Mode C rows (identical candidate set to A): q29 PEAS-style material surfaced from non-CT601-N docs -> E; q30 agent-type material -> E; q31 Wumpus explanations from other docs -> E; q32 only general ANN notes, no backpropagation passage -> D.",
}

def norm_src(k):
    # expected_pages keys are sometimes the short form ("047") while row
    # source labels are full ("SRC-CT601-047"); normalize to full form.
    return k if str(k).startswith("SRC-") else f"SRC-CT601-{k}"

def pairs_for(q):
    ep = q["expected_pages"]
    if isinstance(ep, dict):
        return {(norm_src(s), int(p)) for s, ps in ep.items() for p in ps}
    return {(norm_src(s), int(p)) for s, p in ((x.split(":", 1)) for x in ep)}

def q_detail(mode, q):
    pairs = pairs_for(q)
    rows = q["rows"]
    correct = [r["rank"] for r in rows if (r["source"], r["page_start"]) in pairs]
    covered = {(r["source"], r["page_start"]) for r in rows if (r["source"], r["page_start"]) in pairs}
    exp_srcs = set(q["expected_source"])
    exp_src_rows = sum(1 for r in rows if r["source"] in exp_srcs)
    ans = q["answerability"] == "answerable"
    if ans:
        cls = "A" if pairs and covered == pairs else ("B" if covered else "C")
    else:
        cls = UNANSW[mode][q["question_id"]]
    return {
        "question_id": q["question_id"], "category": q["category"],
        "answerability": "answerable" if ans else "unanswerable",
        "expected_pairs": len(pairs), "expected_sources": sorted(exp_srcs),
        "rows_returned": len(rows), "correct_ranks": correct, "covered_pairs": len(covered),
        "expected_source_rows": exp_src_rows, "class": cls,
    }

def aggregate(mode, details):
    ans = [d for d in details if d["answerability"] == "answerable"]
    una = [d for d in details if d["answerability"] == "unanswerable"]
    slots = sum(d["rows_returned"] for d in ans)
    un_slots = sum(d["rows_returned"] for d in una)
    correct = sum(len(d["correct_ranks"]) for d in ans)
    covered = sum(d["covered_pairs"] for d in ans)
    pairs = sum(d["expected_pairs"] for d in ans)
    mrr_num = sum((1.0 / min(d["correct_ranks"])) if d["correct_ranks"] else 0.0 for d in ans)
    attr_num = correct  # correct rows are by construction on expected sources
    attr_den = sum(d["expected_source_rows"] for d in ans)
    cls_counts = {c: sum(1 for d in ans if d["class"] == c) for c in "ABC"}
    fp = sum(1 for d in una if d["class"] == "E")
    m = {
        "n_answerable": len(ans), "n_unanswerable": len(una),
        "slots_answerable": slots, "slots_unanswerable": un_slots,
        "slots_total": slots + un_slots,
        "questions_returned_fewer_than_5": [d["question_id"] for d in ans if d["rows_returned"] < 5],
        "hit@1": sum(1 for d in ans if any(r == 1 for r in d["correct_ranks"])),
        "hit@3": sum(1 for d in ans if any(r <= 3 for r in d["correct_ranks"])),
        "hit@5": sum(1 for d in ans if d["correct_ranks"]),
        "precision@5": {"correct_rows": correct, "returned_slots": slots,
                        "rate": round(correct / slots, 4) if slots else None},
        "recall@5": {"covered_pairs": covered, "total_pairs": pairs,
                    "rate": round(covered / pairs, 4) if pairs else None},
        "mrr": {"raw_sum": round(mrr_num, 4), "rate": round(mrr_num / len(ans), 4)},
        "page_attribution": {"correct_on_expected_source_rows": attr_num,
                            "rows_on_expected_sources": attr_den,
                            "rate": round(attr_num / attr_den, 4) if attr_den else None},
        "evidence_supported_rate": cls_counts["A"] / len(ans),
        "partial_retrieval_rate": cls_counts["B"] / len(ans),
        "wrong_retrieval_rate": cls_counts["C"] / len(ans),
        "class_counts_answerable": cls_counts,
        "unanswerable_fp_rate": {"E": fp, "n": len(una), "rate": fp / len(una)},
        "correct_abstention_rate": {"D": len(una) - fp, "n": len(una), "rate": (len(una) - fp) / len(una)},
    }
    return m

def by_category(mode, details):
    ans = [d for d in details if d["answerability"] == "answerable"]
    out = {}
    for d in ans:
        c = out.setdefault(d["category"], {"questions": [], "hit@5": 0, "correct_rows": 0, "slots": 0})
        c["questions"].append(d["question_id"])
        c["hit@5"] += 1 if d["correct_ranks"] else 0
        c["correct_rows"] += len(d["correct_ranks"])
        c["slots"] += d["rows_returned"]
    for c in out.values():
        c["precision@5"] = round(c["correct_rows"] / c["slots"], 4) if c["slots"] else None
        c["hit@5"] = c["hit@5"]  # kept as count; rate implied by len(questions)
    return out

def by_source(details):
    out = {}
    for d in [x for x in details if x["answerability"] == "answerable"]:
        for s in d["expected_sources"]:
            c = out.setdefault(s, {"questions": 0, "hit@5": 0, "correct_rows": 0, "covered_pairs": 0, "expected_pairs": 0})
            c["questions"] += 1
            c["hit@5"] += 1 if d["correct_ranks"] else 0
            c["correct_rows"] += len(d["correct_ranks"])
            c["covered_pairs"] += d["covered_pairs"]
            c["expected_pairs"] += d["expected_pairs"]
    return out

out = {"phase": "3.6.3", "params": params,
       "judgment": {"evaluator": "single evaluator (this run), conventions documented in judge_modes.py",
                    "unanswerable_rules": UNANSW_NOTES},
       "modes": {}}
per_q = {}
for mode in "ABC":
    details = [q_detail(mode, q) for q in results[mode]]
    for d in details:
        per_q.setdefault(d["question_id"], {"category": d["category"], "answerability": d["answerability"],
                                            "expected_pairs": d["expected_pairs"]})[mode] = d
    out["modes"][mode] = {"metrics": aggregate(mode, details), "by_category": by_category(mode, details),
                          "by_expected_source": by_source(details),
                          "questions": details}

# Per-question cross-mode table (directive: per-question mode differences).
out["per_question"] = per_q

# Frozen Phase 3.6.2 cross-check — Mode A must reproduce the frozen baseline.
frozen = out["modes"]["A"]["metrics"]
expect = {"hit@1": 1, "hit@3": 5, "hit@5": 7,
          "precision@5": {"correct_rows": 8, "returned_slots": 133},
          "recall@5": {"covered_pairs": 8, "total_pairs": 60},
          "mrr": {"rate": 0.1094}, "class_counts_answerable": {"A": 5, "B": 2, "C": 23},
          "unanswerable_fp_rate": {"E": 3}}
fails = []
for k, v in expect.items():
    got = frozen[k]
    if k in ("precision@5", "recall@5", "mrr", "class_counts_answerable", "unanswerable_fp_rate"):
        ok = all(got.get(f) == v[f] for f in v) if isinstance(v, dict) else v == got
    else:
        ok = got == v
    if not ok:
        fails.append((k, got, v))
if isinstance(expect["mrr"], dict):
    pass
if fails:
    print("FROZEN CHECK FAILED:")
    for k, g, v in fails:
        print(f"  {k}: got {g}, expected {v}")
    sys.exit(1)
print("Frozen 3.6.2 cross-check (Mode A): PASS — hit@1=1 hit@3=5 hit@5=7 P@5=8/133 MRR=0.1094 Recall=8/60 classes 5/2/23 FP=3/4")

out["frozen_cross_check"] = "PASS"
(BASE / "EXPERIMENT_RESULTS.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

# Verification print: per-question classes + correct rows, all modes.
print(f"{'q':>3} {'cat':<22} {'A cls':<5} {'B cls':<5} {'C cls':<5}  B correct ranks  C correct ranks")
for qid, row in per_q.items():
    a, b, c = row["A"], row["B"], row["C"]
    print(f"{qid:>3} {row['category']:<22} {a['class']:<5} {b['class']:<5} {c['class']:<5}  "
          f"{b['correct_ranks']} ({b['covered_pairs']}/{b['expected_pairs']}, {b['rows_returned']} rows)  "
          f"{c['correct_ranks']} ({c['covered_pairs']}/{c['expected_pairs']}, {c['rows_returned']} rows)")
print()
for mode in "ABC":
    m = out["modes"][mode]["metrics"]
    print(f"Mode {mode}: slots={m['slots_total']} (ans={m['slots_answerable']}, una={m['slots_unanswerable']}) "
          f"hit1/3/5={m['hit@1']}/{m['hit@3']}/{m['hit@5']} P@5={m['precision@5']['correct_rows']}/{m['precision@5']['returned_slots']} "
          f"Recall={m['recall@5']['covered_pairs']}/{m['recall@5']['total_pairs']} MRR={m['mrr']['rate']} "
          f"attr={m['page_attribution']['correct_on_expected_source_rows']}/{m['page_attribution']['rows_on_expected_sources']} "
          f"classes={m['class_counts_answerable']} FP={m['unanswerable_fp_rate']['E']}/4")
print("Wrote", BASE / "EXPERIMENT_RESULTS.json")
