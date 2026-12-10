"""Mark 5.12 Phase 5 — retrieval eval against the LIVE store.

Same metric definitions as evaluations/mark5_11_ct601/run_eval.py:
  P@5 = relevant_in_top5 / min(5, returned)
  R@5 = relevant_in_top5 / relevant_total   (relevant chunk = its doc_id and
          page_start match a grounded expected (doc_id, pages) pair)
  Hit@5, MRR, no-result rate, unans-FP rate, attribution correctness
          (doc block: doc_id present, 1<=page_start<=page_end, filename set)

Difference from Mark 5.11: no temp rebuild — the live NoteStore at
~/.ryukai/notes (4,740 entries) is queried in place, and the relevant
universe for R@5 is the chunk set of the expected docs taken from the
live docstore (~/.ryukai/docstore/docs). Extraction quality is NOT scored
here: this measures retrieval only.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from src.chunking import chunk_document  # noqa: E402
from src.study_assistant import NoteStore  # noqa: E402

K = 5
DOCS_DIR = Path.home() / ".ryukai" / "docstore" / "docs"
NOTES_DIR = Path.home() / ".ryukai" / "notes"


def chunk_universe():
    chunks = []
    for f in sorted(DOCS_DIR.glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        chunks.extend(chunk_document(rec))
    return chunks


def relevant(hit, q):
    d = hit.get("doc")
    if not d:
        return False
    return any(d.get("doc_id") == e["doc_id"] and d.get("page_start") in e["pages"]
               for e in q.get("expected", []))


def attribution_ok(hit):
    d = hit.get("doc")
    return bool(d) and d.get("doc_id") and 1 <= d.get("page_start", 0) <= d.get("page_end", 0) \
        and bool(d.get("filename"))


def main():
    data = json.loads((HERE / "EVAL_SET.json").read_text(encoding="utf-8"))
    queries = data["queries"]
    universe = chunk_universe()
    store = NoteStore(NOTES_DIR)
    rows = []
    for q in queries:
        res = store.search(q["q"])
        hits = res[:K]
        rel = [h for h in hits if relevant(h, q)]
        ranks = [i for i, h in enumerate(hits, 1) if relevant(h, q)]
        total_rel = None
        if q["answerable"]:
            total_rel = max(
                sum(1 for c in universe
                    if c["doc_id"] in [e["doc_id"] for e in q["expected"]]
                    and c["page_start"] in [p for e in q["expected"]
                                            if e["doc_id"] == c["doc_id"] for p in e["pages"]]), 1)
        rows.append({
            "id": q["id"], "cat": q["cat"], "q": q["q"],
            "answerable": q["answerable"],
            "returned": len(hits),
            "rel_in_top5": len(rel),
            "rel_total": total_rel,
            "p5": (len(rel) / min(K, len(hits))) if hits else 0.0,
            "r5": (len(rel) / total_rel) if total_rel else 0.0,
            "hit5": 1 if rel else 0,
            "mrr": (1.0 / min(ranks)) if ranks else 0.0,
            "attr": (sum(attribution_ok(h) for h in hits) / len(hits)) if hits else None,
        })

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    n_hits = sum(r["returned"] for r in rows)
    n_attr = sum(round(r["attr"] * r["returned"], 10) for r in rows if r["returned"])
    report = {
        "store": "live ~/.ryukai/notes (Mark 5.12 corpus import)",
        "n_queries": len(rows),
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "P@5": round(sum(r["p5"] for r in ans) / len(ans), 4),
        "R@5": round(sum(r["r5"] for r in ans) / len(ans), 4),
        "Hit@5": round(sum(r["hit5"] for r in ans) / len(ans), 4),
        "MRR": round(sum(r["mrr"] for r in ans) / len(ans), 4),
        "answerable_no_result_rate": round(
            sum(1 for r in ans if r["returned"] == 0) / len(ans), 4),
        "unanswerable_fp_rate": round(
            sum(1 for r in unans if r["returned"] > 0) / len(unans), 4),
        "attribution_correctness": round(n_attr / n_hits, 4) if n_hits else None,
        "per_query": rows,
    }
    out = HERE / "eval_results.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for key in ("P@5", "R@5", "Hit@5", "MRR", "answerable_no_result_rate",
                "unanswerable_fp_rate", "attribution_correctness"):
        print(f"{key}: {report[key]}")
    for r in rows:
        print(f"  {r['id']:22} hit5={r['hit5']} mrr={r['mrr']:.2f} "
              f"rel={r['rel_in_top5']}/{r['rel_total']} returned={r['returned']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
