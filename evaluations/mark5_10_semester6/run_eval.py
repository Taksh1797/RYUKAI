"""Mark 5.10 Phase 4 — Semester VI deterministic retrieval baseline.

Runs every query in corpus.json through the UNMODIFIED app retrieval
(`NoteStore.search`, the same path the router's Generation branch uses)
against a seeded temp note store, and scores the results.

Metric definitions (denominators stated; nothing else is averaged):
  per query, top-K = 5 results R, relevance set rel:
    P@5        = |R ∩ rel| / 5                    (0 if R empty)
    R@5        = |R ∩ rel| / |rel|                (0 if rel empty)
    Hit@5      = 1 if R ∩ rel != ∅ else 0
    RR         = 1 / rank of first relevant result in R, else 0
    result_top1_subject = subject of R[0]'s note if R non-empty else null

  Aggregates over a query set S:
    P@5, R@5, Hit@5, MRR = mean of the per-query values over S
    unanswerable-FP rate  = (# of unanswerable q in S with |R| > 0) / (# unanswerable in S)
    answerable-no-result  = (# of answerable q in S with |R| = 0) / (# answerable in S)
    cross-subject confusion = (# of answerable q in S with |R| > 0 and
                              result_top1_subject != q.subject) /
                              (# of answerable q in S with |R| > 0)

  Subject/style reports are macro-averaged (one row per subject); "five-theory"
  is the combined 5 theory subjects (micro over its queries). Project I and
  Seminar are reported separately. A "micro" overall is the whole-corpus mean.

Usage:
  python evaluations/mark5_10_semester6/run_eval.py            -> results.json
  python evaluations/mark5_10_semester6/run_eval.py --baseline  -> baseline_results.json + baseline_report.md
"""

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.study_assistant import NoteStore, RETRIEVAL_TOP_K  # noqa: E402

HERE = Path(__file__).resolve().parent
FIVE_THEORY = ["ct601", "ce602", "ce603", "ct604", "ct605a"]
SUBJECT_ORDER = ["ct601", "ce602", "ce603", "ct604", "ct605a", "ct606", "ct607"]


def seed_store(tmp_dir: Path, corpus: dict) -> NoteStore:
    """Seed fixed-ID note files + index.json exactly as the corpus defines
    (index order = corpus order = the only tie-break), then load via NoteStore."""
    for n in corpus["notes"]:
        payload = dict(n)
        payload["subject"] = n["subject"]  # runner-only bookkeeping; app ignores it
        # deterministic timestamp: search() echoes note["created"]; corpus has no wall clock
        payload.setdefault("created", "2026-12-07T00:00:00Z")
        (tmp_dir / f"{n['id']}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    (tmp_dir / "index.json").write_text(
        json.dumps([{k: n.get(k) for k in ("id", "title", "tags") if n.get(k) is not None}
                    for n in corpus["notes"]], ensure_ascii=False),
        encoding="utf-8")
    return NoteStore(tmp_dir)


def per_query_scores(query: dict, retrieved: list, note_subjects: dict) -> dict:
    rel = set(query["relevant"])
    r_ids = [r["id"] for r in retrieved]
    n_rel = len(rel & set(r_ids))
    first = next((i for i, rid in enumerate(r_ids, 1) if rid in rel), None)
    return {
        "id": query["id"],
        "text": query["text"],
        "subject": query["subject"],
        "style": query["style"],
        "answerable": len(rel) > 0,
        "expected": sorted(rel),
        "retrieved_ids": r_ids,
        "result_count": len(r_ids),
        "retrieved_top1_subject": (note_subjects.get(retrieved[0]["id"])
                                   if r_ids else None),
        "first_relevant_rank": first,
        "p5": n_rel / RETRIEVAL_TOP_K,
        "r5": (n_rel / len(rel)) if rel else 0.0,
        "hit5": int(first is not None),
        "rr": (1.0 / first) if first else 0.0,
    }


def aggregate(rows: list) -> dict:
    """Macro-over-rows aggregate of per-query scores (all rows same query set)."""
    n = len(rows)
    ans = [r for r in rows if r["answerable"]]
    un = [r for r in rows if not r["answerable"]]
    with_res = [r for r in ans if r["result_count"] > 0]
    out = {
        "n_queries": n,
        "n_answerable": len(ans),
        "n_unanswerable": len(un),
        "p5_mean": sum(r["p5"] for r in rows) / n,
        "r5_mean": sum(r["r5"] for r in rows) / n,
        "hit5_mean": sum(r["hit5"] for r in ans) / len(ans) if ans else 0.0,
        "mrr_mean": sum(r["rr"] for r in ans) / len(ans) if ans else 0.0,
        "unanswerable_fp_rate": (
            sum(1 for r in un if r["result_count"] > 0) / len(un)) if un else None,
        "answerable_no_result_rate": (
            sum(1 for r in ans if r["result_count"] == 0) / len(ans)) if ans else None,
        "cross_subject_confusion_rate": (
            sum(1 for r in with_res if r["retrieved_top1_subject"] != r["subject"])
            / len(with_res)) if with_res else None,
    }
    for key in ("p5_mean", "r5_mean", "hit5_mean", "mrr_mean",
                "unanswerable_fp_rate", "answerable_no_result_rate",
                "cross_subject_confusion_rate"):
        if out[key] is not None:
            out[key] = round(out[key], 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true",
                    help="write baseline_results.json + baseline_report.md")
    args = ap.parse_args()

    corpus = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    subjects = {code: subjects_name for code, subjects_name in corpus["subjects"].items()}
    note_subjects = {n["id"]: n["subject"] for n in corpus["notes"]}
    style_names = sorted({q["style"] for q in corpus["queries"]})

    with tempfile.TemporaryDirectory() as tmp:
        store = seed_store(Path(tmp), corpus)
        rows = [per_query_scores(q, store.search(q["text"]), note_subjects)
                for q in corpus["queries"]]

    by_subject, by_style = defaultdict(list), defaultdict(list)
    for r in rows:
        by_subject[r["subject"]].append(r)
        by_style[r["style"]].append(r)

    reports = {
        "by_subject": {s: aggregate(by_subject.get(s, []))
                       for s in SUBJECT_ORDER if by_subject.get(s)},
        "by_style": {st: aggregate(by_style[st]) for st in style_names},
        "five_theory_combined": aggregate(
            [r for s in FIVE_THEORY for r in by_subject.get(s, [])]),
        "overall_micro": aggregate(rows),
    }
    reports["cross_subject_pairs"] = sorted(
        f"{s}->{t}" for s in SUBJECT_ORDER for t in SUBJECT_ORDER if s != t
        for r in by_subject.get(s, [])
        if r["answerable"] and r["result_count"] > 0
        and r["retrieved_top1_subject"] == t)

    results = {
        "corpus": "corpus.json",
        "notes": len(corpus["notes"]),
        "n_queries": len(corpus["queries"]),
        "top_k": RETRIEVAL_TOP_K,
        "subjects": subjects,
        "definitions": {
            "p5_mean": "mean over queries of |top5 ∩ relevant| / 5",
            "r5_mean": "mean over queries of |top5 ∩ relevant| / |relevant| (0 if none relevant)",
            "hit5_mean": "fraction of answerable queries with ≥1 relevant in top5",
            "mrr_mean": "mean over answerable queries of 1/rank of first relevant (0 if none)",
            "unanswerable_fp_rate": "fraction of unanswerable queries returning ≥1 result",
            "answerable_no_result_rate": "fraction of answerable queries returning 0 results",
            "cross_subject_confusion_rate": ("fraction of answerable queries with ≥1 result "
                                              "whose top-1 result's subject != query subject"),
        },
        "reports": reports,
        "queries": rows,
    }

    out_name = "baseline_results.json" if args.baseline else "results.json"
    out_path = HERE / out_name
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"wrote {out_path}")
    for name, rep in [("OVERALL", reports["overall_micro"]),
                      ("FIVE-THEORY", reports["five_theory_combined"])]:
        print(f"{name}: P@5={rep['p5_mean']} R@5={rep['r5_mean']} "
              f"Hit@5={rep['hit5_mean']} MRR={rep['mrr_mean']} "
              f"unans-FP={rep['unanswerable_fp_rate']} "
              f"no-result={rep['answerable_no_result_rate']} "
              f"xsub={rep['cross_subject_confusion_rate']}")

    if args.baseline:
        write_report(results, HERE / "baseline_report.md")


def fmt(x):
    return "n/a" if x is None else f"{x:.4f}"


def write_report(results: dict, path: Path):
    rep = results["reports"]
    L = ["# Mark 5.10 — Semester VI Retrieval Baseline Report",
         "",
         f"Corpus: {results['notes']} synthetic notes, {results['n_queries']} queries, "
         f"top-K = {results['top_k']}. Unmodified `NoteStore.search` "
         "(router-free, deterministic; index order is the only tie-break).",
         "",
         "## Definitions",
         *[f"- **{k}**: {v}" for k, v in results["definitions"].items()],
         "",
         "## Per subject (macro rows)",
         "| subject | queries | P@5 | R@5 | Hit@5 | MRR | unans-FP | ans-no-result | x-subject |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s, r in rep["by_subject"].items():
        L.append(f"| {s} ({results['subjects'][s]}) | {r['n_queries']} | "
                 f"{fmt(r['p5_mean'])} | {fmt(r['r5_mean'])} | {fmt(r['hit5_mean'])} | "
                 f"{fmt(r['mrr_mean'])} | {fmt(r['unanswerable_fp_rate'])} | "
                 f"{fmt(r['answerable_no_result_rate'])} | "
                 f"{fmt(r['cross_subject_confusion_rate'])} |")
    for key, label in [("five_theory_combined", "Five theory subjects (micro)"),
                       ("overall_micro", "Overall (micro, all 7 subjects)")]:
        r = rep[key]
        L += ["", f"## {label}",
              f"queries={r['n_queries']} (answerable {r['n_answerable']}, "
              f"unanswerable {r['n_unanswerable']})",
              f"P@5={fmt(r['p5_mean'])}  R@5={fmt(r['r5_mean'])}  "
              f"Hit@5={fmt(r['hit5_mean'])}  MRR={fmt(r['mrr_mean'])}",
              f"unanswerable-FP={fmt(r['unanswerable_fp_rate'])}  "
              f"answerable-no-result={fmt(r['answerable_no_result_rate'])}  "
              f"cross-subject-confusion={fmt(r['cross_subject_confusion_rate'])}"]
    L += ["", "## Per style",
          "| style | queries | P@5 | R@5 | Hit@5 | MRR |",
          "|---|---|---|---|---|---|"]
    for st, r in rep["by_style"].items():
        L.append(f"| {st} | {r['n_queries']} | {fmt(r['p5_mean'])} | "
                 f"{fmt(r['r5_mean'])} | {fmt(r['hit5_mean'])} | {fmt(r['mrr_mean'])} |")
    L += ["", "## Cross-subject top-1 flow (query subject -> top-1 note subject)",
          "```"]
    counts = defaultdict(int)
    for pair in rep["cross_subject_pairs"]:
        counts[pair] += 1
    L += [f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1])] \
        if counts else ["(none)"]
    L += ["```",
          "",
          "## Notable failures (answerable, no relevant in top5)"]
    misses = [q for q in results["queries"]
              if q["answerable"] and q["first_relevant_rank"] is None]
    if misses:
        L.append("| query | text | expected | retrieved top5 |")
        L.append("|---|---|---|---|")
        for q in misses:
            L.append(f"| {q['id']} | {q['text']} | {', '.join(q['expected'])} | "
                     f"{', '.join(q['retrieved_ids']) or '(none)'} |")
    else:
        L.append("(none — every answerable query has a relevant note in its top5)")
    path.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
