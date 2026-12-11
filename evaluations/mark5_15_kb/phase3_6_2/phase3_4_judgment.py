"""Phase 3 (A-E classification) + Phase 4 (metrics) for Mark 5.15 Phase 3.6.2.

Reads PHASE3_6_2_RETRIEVAL_RESULTS.json (raw, unmodified) and QUESTION_SET.json
ground truth, applies recorded passage-support judgments, and writes
PHASE3_6_2_RESULTS.json with per-question classes and all metrics with
explicit denominators. Read-only: mutates no store data.

Judgment basis: each top-5 row's snippet (and, where the snippet is truncated
or ambiguous, the stored full note content) was judged independently against
the question it was asked. A correct source ID with an irrelevant passage does
NOT count as a correct retrieval. Ground truth was not used to influence
retrieval; it is used here only to judge it.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
results = json.loads((HERE / "PHASE3_6_2_RETRIEVAL_RESULTS.json").read_text(encoding="utf-8"))
qset = json.loads((HERE / "QUESTION_SET.json").read_text(encoding="utf-8"))
gt = {q["question_id"]: q for q in qset["questions"]}

# Per-row passage-support judgments, in rank order, recorded by the evaluator.
# True = the row's passage substantively supports the question it was asked.
# Scoping rule: when the question is scoped to a source ("the book", "our exam
# papers", "our CT601-N sources"), only a passage from that source counts as
# support; other-document notes are topically related but not support.
REL = {
    "q01": [True, False, False, False, False],
    "q02": [False, False, False, False],
    "q03": [False, False],
    "q04": [False, False, True, False, False],
    "q05": [False, True, False, False, False],
    "q06": [False, False, False, False, False],
    "q07": [False, True, False, False],
    "q08": [False, False, False, False, False],
    "q09": [False, False, False, False, False],
    "q10": [False, False, False, True],
    "q11": [False, True, False, False, False],
    "q12": [False, False, False, False],
    "q13": [False, False, False, False],
    "q14": [False, False, False, False, True],
    "q15": [False, False, False, False, False],
    "q16": [False, False, False, False],
    "q17": [False, False, False, False, False],
    "q18": [False, False, False, False],
    "q19": [False, False, False, False, False],
    "q20": [False, False, False, False, False],
    "q21": [False, False, False, False],
    "q22": [False, False, False],
    "q23": [False, False, False, False, False],
    "q24": [False, False, False],
    "q25": [False, False, False, True, False],
    "q26": [False, False, False, False, False],
    "q27": [False, False, False, False, False],
    "q28": [False, False, False, False, False],
    "q29": [True, False, False, False],
    "q30": [False, False, True, False, True],
    "q31": [True, True, False, False],
    "q32": [False, False, False, False],
    "q33": [False, False, False, False, False],
    "q34": [False, True, True],
}

CLASS_NOTES = {
    "q01": "Top-1 is the expected 057 p2 with verbatim ISBN - the only rank-1 hit in the set.",
    "q02": "Expected book figure (057 p49) never retrieved; surfaced rows are other documents' generic cryptarithmetic topic notes.",
    "q03": "Only 2 rows cleared the threshold; both from other documents, neither the 052 exam header.",
    "q04": "Correct 052 p1 evidence at rank 3, displaced by two other-document exam notes.",
    "q05": "Correct 047 p1 evidence at rank 2; 046 p1 also surfaced (irrelevant to this question).",
    "q06": "Support only from other-document hill-climbing notes; book p53 absent.",
    "q07": "Support only from other-document notes; book p54 absent.",
    "q08": "Support only from other-document notes; book p56 absent.",
    "q09": "Expected 057 p68 absent; nearest own-source row (057 p103) is irrelevant to the CSP question.",
    "q10": "Rank-4 other-document p140 note states the steepest-ascent definition; book p54 absent.",
    "q11": "Correct 057 p61 at rank 2 under an irrelevant rank-1 other-document row.",
    "q12": "Support only from other-document notes; book p54 absent.",
    "q13": "Expected 057 p80 absent; no row mentions frames-vs-semantic-networks terminology.",
    "q14": "Correct 057 p69 (Waltz) at rank 5; full chunk verified - 'Waltz algorithm ... is a version of this constraint satisfaction algorithm with the guessing step eliminated'. Own-source p103 row irrelevant.",
    "q15": "Support only from other-document production-system notes; book p36 absent.",
    "q16": "Expected 046 exam pages absent; other-document chaining notes dominate.",
    "q17": "Neither the 047 p1 paper nor the 057 p49 figure retrieved; surfaced rows about unrelated topics.",
    "q18": "No approved-source row: all four returned rows are other-document Prolog cut notes; 047 p1 and 046 p9/p13 absent.",
    "q19": "Neither 052 p2 nor 046 p4 retrieved; other-document knowledge-type notes surfaced.",
    "q20": "No approved-source row at all; other-document water-jug notes dominate the question.",
    "q21": "Support only from other-document iterative-deepening notes; book p108 absent.",
    "q22": "Expected 057 p66 absent; other-document A*/AO* notes are generic, not the book's account.",
    "q23": "Support only from other-document alpha-beta notes; book p106-107 absent.",
    "q24": "Only 3 rows cleared the threshold; expected 057 p113 absent; surfaced rows irrelevant to triangle tables.",
    "q25": "046 p1 at rank 4 (Apr 2019 year only) - 1 of 6 expected years; 057 p8 irrelevant.",
    "q26": "Support only from other-document notes; book p53-56 absent.",
    "q27": "None of the 4 expected pages (59/61/106/108) retrieved; other-document game/A* notes surfaced.",
    "q28": "Expected 046 p6/9/10/12 absent; local-maxima notes from other documents surfaced.",
    "q29": "FALSE POSITIVE: out-of-scope PEAS material from other corpus notes answers the question, which the approved CT601-N corpus does not contain.",
    "q30": "FALSE POSITIVE: out-of-scope agent-taxonomy notes from other documents surface.",
    "q31": "FALSE POSITIVE: out-of-scope Wumpus material in other documents; approved corpus contains only bare exam stems.",
    "q32": "CORRECT no-evidence outcome: backpropagation is absent corpus-wide; all surfaced ANN notes are off-topic - honest abstention available.",
    "q33": "Expected 057 p38 (Fig 2.8) absent; other-document examples list mentions tic-tac-toe but not the book's TSP/tic-tac-toe discussion.",
    "q34": "Two of three expected pages retrieved (046 p12 rank 2, p6 rank 3) with verbatim admissibility question text; p4 absent.",
}

out_rows = []
m = {
    "scored_questions": 0, "classes": {},
    "hit1": 0, "hit3": 0, "hit5": 0,
    "prec5_correct": 0, "prec5_slots": 0,
    "recall_pairs_found": 0, "recall_pairs_total": 0,
    "mrr_sum": 0.0,
    "exp_source_rows": 0, "exp_source_page_correct": 0, "exp_source_page_relevant": 0,
    "evid_any_support": 0, "evid_expected_support": 0,
    "unans_total": 0, "unans_fp": 0, "unans_correct": 0,
    "src_cov": {},
}
by_category = {}
by_source = {}

for r in results["results"]:
    qid = r["question_id"]
    g = gt[qid]
    rel = REL[qid]
    assert len(rel) == len(r["rows"]), qid
    expected_src = set(g["expected_source"])
    # q17-q20 use short source keys ("047") in expected_pages while rows carry
    # full labels ("SRC-CT601-047"); normalize so page lookups match either.
    expected_pages = {}
    for k, v in r["expected_pages"].items():
        canon = k
        for lbl in expected_src:
            if k == lbl or lbl.endswith(k):
                canon = lbl
                break
        expected_pages[canon] = set(v)
    unanswerable = g["answerability"] == "unanswerable"

    row_flags = []
    correct_evidence_ranks = []
    first_relevant_any = None
    relevant_exp_pairs = set()
    n_exp_rows = 0
    n_exp_rows_page_ok = 0
    n_exp_rows_page_relevant = 0
    for i, row in enumerate(r["rows"]):
        is_rel = bool(rel[i])
        in_exp_src = row["source"] in expected_src
        page_ok = in_exp_src and row["page_start"] in expected_pages.get(row["source"], set())
        correct = is_rel and in_exp_src and page_ok
        if correct:
            correct_evidence_ranks.append(row["rank"])
            relevant_exp_pairs.add((row["source"], row["page_start"]))
        if in_exp_src:
            n_exp_rows += 1
            if page_ok:
                n_exp_rows_page_ok += 1
            if page_ok and is_rel:
                n_exp_rows_page_relevant += 1
        if is_rel and first_relevant_any is None:
            first_relevant_any = row["rank"]
        row_flags.append({
            "rank": row["rank"], "note_id": row["note_id"], "source": row["source"],
            "page_start": row["page_start"], "passage_supports_question": is_rel,
            "expected_source": in_exp_src, "expected_page": page_ok,
            "counts_as_correct_evidence": correct,
        })

    any_support = any(rel)
    m["evid_any_support"] += int(any_support and not unanswerable)
    m["evid_expected_support"] += int(any(c["counts_as_correct_evidence"] for c in row_flags) and not unanswerable)
    m["exp_source_rows"] += n_exp_rows
    m["exp_source_page_correct"] += n_exp_rows_page_ok
    m["exp_source_page_relevant"] += n_exp_rows_page_relevant

    if unanswerable:
        m["unans_total"] += 1
        cls = "E" if any_support else "D"
        m["unans_fp" if cls == "E" else "unans_correct"] += 1
    else:
        m["scored_questions"] += 1
        if correct_evidence_ranks:
            m["hit5"] += 1
            m["hit3"] += int(min(correct_evidence_ranks) <= 3)
            m["hit1"] += int(1 in correct_evidence_ranks)
            m["mrr_sum"] += 1.0 / min(correct_evidence_ranks)
        pairs_exp = sum(len(v) for v in expected_pages.values())
        m["recall_pairs_total"] += pairs_exp
        m["recall_pairs_found"] += len(relevant_exp_pairs)
        m["prec5_slots"] += min(len(r["rows"]), 5)
        m["prec5_correct"] += sum(c["counts_as_correct_evidence"] for c in row_flags[:5])
        if any_support and not correct_evidence_ranks:
            cls = "C"
        elif not r["rows"]:
            cls = "D"
        elif correct_evidence_ranks:
            pairs_exp = sum(len(v) for v in expected_pages.values())
            complete = len(relevant_exp_pairs) == pairs_exp
            cls = "A" if (complete and pairs_exp <= 1) else "B"
            # A = complete expected-source evidence for a single-page question;
            # B = partial (multi-page questions can only be complete on all expected pages)
        else:
            cls = "C"
        m["classes"][cls] = m["classes"].get(cls, 0) + 1

    # per-source coverage (only answerable questions; a source counts if any
    # relevant row of that source appears in the top-5)
    for src in sorted(expected_src):
        if unanswerable:
            continue
        ok = any(c["counts_as_correct_evidence"] for c in row_flags if c["source"] == src)
        d = by_source.setdefault(src, {"expected_in_questions": 0, "relevant_retrieved_in": 0})
        d["expected_in_questions"] += 1
        d["relevant_retrieved_in"] += int(ok)

    cd = by_category.setdefault(r["category"], {})
    cd[cls] = cd.get(cls, 0) + 1

    out_rows.append({
        "question_id": qid, "category": r["category"], "answerability": "answerable" if not unanswerable else "unanswerable",
        "class": cls,
        "class_reason": CLASS_NOTES[qid],
        "n_rows": len(r["rows"]),
        "rows": row_flags,
        "any_passage_supports": any_support,
        "expected_source_in_top": any(c["expected_source"] for c in row_flags),
        "correct_evidence_ranks": correct_evidence_ranks,
        "first_correct_evidence_rank": (min(correct_evidence_ranks) if correct_evidence_ranks else None),
    })

# finalize source coverage denominators (expected-source rows metric already accumulated)
for src, d in by_source.items():
    d["coverage_rate"] = (d["relevant_retrieved_in"] / d["expected_in_questions"]) if d["expected_in_questions"] else 0.0

s = m["scored_questions"]
metrics = {
    "denominators": {
        "scored_answerable": s,
        "unanswerable": m["unans_total"],
        "total_questions": len(results["results"]),
        "recall_expected_pairs": m["recall_pairs_total"],
        "expected_source_rows_in_top5": m["exp_source_rows"],
    },
    "hit_at_1": {"value": m["hit1"] / s, "numerator": m["hit1"], "denominator": s},
    "hit_at_3": {"value": m["hit3"] / s, "numerator": m["hit3"], "denominator": s},
    "hit_at_5": {"value": m["hit5"] / s, "numerator": m["hit5"], "denominator": s},
    "precision_at_5": {"value": m["prec5_correct"] / m["prec5_slots"], "numerator": m["prec5_correct"], "denominator": m["prec5_slots"],
                       "note": "correct-evidence rows / top-5 slots actually returned (12 of 30 questions returned fewer than 5 rows under the score threshold)"},
    "recall_at_5": {"value": m["recall_pairs_found"] / m["recall_pairs_total"], "numerator": m["recall_pairs_found"], "denominator": m["recall_pairs_total"],
                    "note": "expected (source,page) pairs retrieved with supporting passages / all expected pairs"},
    "mrr": {"value": m["mrr_sum"] / s, "raw_sum": m["mrr_sum"], "denominator": s},
    "correct_page_attribution_rate": {
        "value": m["exp_source_page_correct"] / m["exp_source_rows"],
        "numerator": m["exp_source_page_correct"], "denominator": m["exp_source_rows"],
        "note": "among top-5 rows whose source IS an expected source: fraction on an expected page"},
    "relevant_expected_source_rows": {"count": m["exp_source_page_relevant"],
                                      "note": "expected-source rows on an expected page whose passage supports the question; see per-question row flags"},
    "evidence_supported_retrieval_rate_any_source": {"value": m["evid_any_support"] / s, "numerator": m["evid_any_support"], "denominator": s,
                                                     "note": "any top-5 passage supports the question, whatever the source"},
    "evidence_supported_retrieval_rate_expected_source": {"value": m["evid_expected_support"] / s, "numerator": m["evid_expected_support"], "denominator": s},
    "class_distribution_answerable": m["classes"],
    "unanswerable_false_positive_rate": {"value": m["unans_fp"] / m["unans_total"], "numerator": m["unans_fp"], "denominator": m["unans_total"]},
    "unanswerable_correct_outcome_rate": {"value": m["unans_correct"] / m["unans_total"], "numerator": m["unans_correct"], "denominator": m["unans_total"],
                                          "note": "no corpus passage supports the question; an honest abstention is possible"},
    "source_coverage": by_source,
    "category_breakdown": by_category,
}

out = {
    "phase": "mark5_15_kb/phase3_6_2",
    "kind": "phase3_classification_and_phase4_metrics",
    "date": "2026-12-11",
    "judged_from": "PHASE3_6_2_RETRIEVAL_RESULTS.json (raw, unmodified)",
    "judgment_basis": ("Each top-5 row judged independently against the question: snippet plus, where truncated or "
                       "ambiguous, the stored full note content. Correct source ID with irrelevant passage = not a "
                       "successful retrieval. Ground truth used only for judging, never for retrieval."),
    "questions": out_rows,
    "metrics": metrics,
}
(HERE / "PHASE3_6_2_RESULTS.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

# console summary (ASCII-safe)
print("classes:", json.dumps(m["classes"]))
print("Hit@1/3/5:", m["hit1"], m["hit3"], m["hit5"], "of", s)
print("P@5: %d/%d  MRR raw %.4f  Recall %d/%d" % (m["prec5_correct"], m["prec5_slots"], m["mrr_sum"], m["recall_pairs_found"], m["recall_pairs_total"]))
print("page-attribution: %d/%d" % (m["exp_source_page_correct"], m["exp_source_rows"]))
print("unanswerable: fp=%d correct=%d" % (m["unans_fp"], m["unans_correct"]))
print("source coverage:", json.dumps(by_source))
print("category:", json.dumps(by_category))
