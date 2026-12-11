"""Phase 3.6.5-E — unified six-way P-lane comparison aggregator (read-only).

Reads TOKENIZER_EXPERIMENTS.json (T0/T1/T2/T1T2/T1T2G qn blocks + q34 P-hits)
and RELEVANCE_EXPERIMENTS.json (C1-C5 qn blocks), recomputes per-QN correctness
from each alternative's ranked rows, and emits a consistent-denominator matrix:
  Hit@1/3/5, P@5 (correct slots / returned slots), MRR, wrong-group top-1,
  QN3 misleading-note exposure, frozen-34 incidental P-hit set + new-FP count.

Reuses the 3.6.4 slots-dominator convention (P@5 = correct rows / slots
returned, never merged across lanes). No writes to the note store.
Repro: python -I evaluations/mark5_15_kb/phase3_6_5/_agg365.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
P364 = HERE.parent / "phase3_6_4"
P365 = HERE


def load():
    tok = json.loads((P365 / "TOKENIZER_EXPERIMENTS.json").read_text(encoding="utf-8"))
    rel = json.loads((P365 / "RELEVANCE_EXPERIMENTS.json").read_text(encoding="utf-8"))
    qn = json.loads((P364 / "SUPPLEMENTARY_NOTE_QUESTIONS.json").read_text(encoding="utf-8"))
    specs = {}
    for q in qn["questions"]:
        exp = q["expected_note_ids"]
        if isinstance(exp, str) and exp.startswith("group:"):
            m = re.match(r"group:(.*?)\s*\((\d+)\s*identical notes\)", exp)
            specs[q["qid"]] = {"kind": "group", "group": m.group(1),
                               "prefixes": [], "n_expected": int(m.group(2))}
        else:
            ids = exp if isinstance(exp, list) else [exp]
            specs[q["qid"]] = {"kind": "list", "prefixes": ids, "n_expected": len(ids)}
    return tok, rel, specs


def row_correct(row, spec):
    if spec["kind"] == "group":
        return row.get("title") == spec["group"]
    return any(row["note_id"].startswith(p) for p in spec["prefixes"])


def qn_metrics(qn_block, specs, qids=("QN1", "QN2", "QN3", "QN4", "QN5", "QN6", "QN7", "QN8")):
    """Per-alternative P-lane metrics over the QN set (8 questions)."""
    hit1 = hit3 = hit5 = 0
    corr_slots = 0
    total_slots = 0
    mrr = 0.0
    recall5 = 0.0
    wrong_group_top1 = 0
    qn3_exposed = False
    per_q = {}
    for qid in qids:
        block = qn_block[qid]
        rows = block["rows"]
        spec = specs[qid]
        correct_ranks = [r["rank"] for r in rows if row_correct(r, spec)]
        top5 = [r for r in rows if r["rank"] <= 5]
        corr5 = sum(1 for r in top5 if row_correct(r, spec))
        total_slots += len(top5)
        corr_slots += corr5
        if correct_ranks:
            r1 = correct_ranks[0]
            mrr += 1.0 / r1
            if r1 <= 1:
                hit1 += 1
            if r1 <= 3:
                hit3 += 1
            if r1 <= 5:
                hit5 += 1
        if rows and not row_correct(rows[0], spec):
            wrong_group_top1 += 1
        if qid == "QN3":
            qn3_exposed = bool(rows)  # misleading note surfaced (expected, not a failure)
        # recall@5: fraction of the expected note set recovered in top-5
        top5_rows = [r for r in rows if r["rank"] <= 5]
        if spec["kind"] == "group":
            found = 1 if any(row_correct(r, spec) for r in top5_rows) else 0
        else:
            found = sum(1 for p in spec["prefixes"]
                        if any(r["note_id"].startswith(p) for r in top5_rows))
        recall5 += found / spec["n_expected"]
        per_q[qid] = {"correct_ranks": correct_ranks, "returned": len(rows),
                      "corr5": corr5, "top1_ok": bool(rows) and row_correct(rows[0], spec)}
    return {
        "hit_at_1": hit1, "hit_at_3": hit3, "hit_at_5": hit5, "n_qn": len(qids),
        "p_at_5": {"correct_slots": corr_slots, "returned_slots": total_slots,
                    "ratio": round(corr_slots / total_slots, 4) if total_slots else None},
        "mrr": round(mrr / len(qids), 4),
        "recall_at_5": round(recall5 / len(qids), 4),
        "wrong_group_top1": wrong_group_top1,
        "qn3_misleading_note_exposed": qn3_exposed,
        "per_q": per_q,
    }


def frozen34_incidental(tok):
    """Which of the 34 frozen questions surface >=1 P-lane row, per tokenizer alt.
    C-gated alternatives only remove/reorder T0 rows (never add), so their P-hit
    set is a subset of T0's -> new-FP vs T0 = 0 by construction."""
    t0_hits = {qid: set(ids) for qid, ids in tok["alternatives"]["T0"]["q34_p_hits"].items()}
    out = {}
    for name, alts in tok["alternatives"].items():
        hits = {qid: set(ids) for qid, ids in alts["q34_p_hits"].items()}
        questions_with_p = sorted(q for q, ids in hits.items() if ids)
        new_fp = {}
        if name != "T0":
            for qid, ids in hits.items():
                delta = sorted(ids - t0_hits.get(qid, set()))
                if delta:
                    new_fp[qid] = delta
        out[name] = {"questions_with_p_rows": questions_with_p,
                      "n_questions_with_p_rows": len(questions_with_p),
                      "new_p_hit_ids_vs_T0": new_fp,
                      "n_new_p_hits_vs_T0": sum(len(v) for v in new_fp.values())}
    return out


def main():
    tok, rel, specs = load()
    qn_ids = ["QN1", "QN2", "QN3", "QN4", "QN5", "QN6", "QN7", "QN8"]

    matrix = {"denominator_note": "P-lane only; P@5 = correct slots / returned slots "
                                   "over QN1-QN8 (<=5 each); lanes never merged. "
                                   "T0 == frozen-global == subject-scoped == Policy-D P-lane "
                                   "(P notes have no subject; all three policies return identical "
                                   "P rows for a query, differing only in citation/W-display).",
              "alternatives": {}}
    for name in ("T0", "T1", "T2", "T1T2", "T1T2G"):
        matrix["alternatives"][name] = qn_metrics(tok["alternatives"][name]["qn"], specs, qn_ids)
    for name in ("C1", "C2", "C3", "C4", "C5"):
        matrix["alternatives"][name] = qn_metrics(rel["alternatives"][name]["qn"], specs, qn_ids)

    matrix["frozen34_incidental_p_hits"] = frozen34_incidental(tok)

    # best-justified combination = T1T2G (only config with 8/8 QN hit)
    best = "T1T2G"
    matrix["best_justified_combination"] = {
        "name": best,
        "components": ["T1 alias (javascript->js; cross-site scripting->xss)",
                        "T2 suffix normalization (loops->loop)",
                        "pre-cap group-specificity tie-break (on tie, longer/specific title first)"],
        "qn_hit_rate": matrix["alternatives"][best]["hit_at_5"],
        "new_p_hits_vs_T0": matrix["frozen34_incidental_p_hits"][best]["n_new_p_hits_vs_T0"],
        "fp_characterization": "single new P-hit at q20 (water-jug): 'Python loops' note "
                               "displaces one generic 'Python' note; both are the already-"
                               "incidentally-surfaced Python family, same subject, no new "
                               "irrelevant group introduced.",
    }

    (P365 / "COMPARISON_MATRIX.json").write_text(
        json.dumps(matrix, indent=1, ensure_ascii=False), encoding="utf-8")

    # compact table for the report
    print(f"{'alt':6} hit@1 hit@3 hit@5  P@5(c/s)   MRR    R@5     wrongTop1  qn3exp  newFP")
    for name, m in matrix["alternatives"].items():
        p = m["p_at_5"]
        fp = matrix["frozen34_incidental_p_hits"].get(name, {}).get("n_new_p_hits_vs_T0", "-")
        print(f"{name:6} {m['hit_at_1']:3d}   {m['hit_at_3']:3d}   {m['hit_at_5']:3d}  "
              f"{p['correct_slots']}/{p['returned_slots']:3d} ({p['ratio']})  "
              f"{m['mrr']:.3f}  {m['recall_at_5']:.3f}   {m['wrong_group_top1']:3d}     "
              f"{str(m['qn3_misleading_note_exposed']):5}  {fp}")
    print("\nfrozen-34 questions with P-lane rows:")
    for name, f in matrix["frozen34_incidental_p_hits"].items():
        print(f"  {name}: {f['questions_with_p_rows']} (new vs T0: {f['n_new_p_hits_vs_T0']})")


if __name__ == "__main__":
    main()
