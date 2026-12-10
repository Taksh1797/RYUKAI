"""Mark 5.11 Phase 5 — retrieval eval on the CT601-N syllabus.

Pipeline (identical to the live handler path):
  import_documents -> chunk_document -> NoteStore.upsert_note -> NoteStore.search

Queries come from EVAL_SET.json (manually grounded on the extracted pages).
Metrics (computed only over the top-K search results, k=5):
  P@5        relevant_in_top5 / min(5, returned)     [answerable queries]
  R@5        relevant_in_top5 / relevant_total       [relevant chunk = its
                                                 page is in expected_pages]
  Hit@5      1 if any top-5 hit is relevant
  MRR        1/rank of first relevant hit
  no-result  fraction of answerable queries returning 0 hits
  unans-FP   fraction of unanswerable queries returning >=1 hit
  attribution fraction of top-5 hits carrying a consistent doc block
                 (doc_id present, 1<=page_start<=page_end, filename non-empty)

Extraction quality is NOT scored here: this measures retrieval only.
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from src.chunking import chunk_document  # noqa: E402
from src.document_ingest import import_documents  # noqa: E402
from src.study_assistant import NoteStore  # noqa: E402

K = 5


def build_store(tmp: Path):
    imp = ROOT / "data" / "import" / "CT601-N"
    store_dir = tmp / "docstore"
    r = import_documents(imp, store_dir, subject_code="CT601-N",
                         subject_name="Artificial Intelligence")
    rec = json.loads((store_dir / "docs" / f"{r['files'][0]['doc_id']}.json")
                     .read_text(encoding="utf-8"))
    chunks = chunk_document(rec)
    notes = NoteStore(tmp / "notes")
    for c in chunks:
        notes.upsert_note({
            "id": c["chunk_id"],
            "title": f"[{c['subject_code']}] {c['section'] or c['source_filename']} p{c['page_start']}",
            "content": c["text"],
            "tags": [c["subject_code"]],
            "source": "document",
            "doc": {"doc_id": c["doc_id"], "filename": c["source_filename"],
                    "subject_code": c["subject_code"],
                    "page_start": c["page_start"], "page_end": c["page_end"],
                    "section": c["section"], "sha256": c["sha256"]},
        })
    return notes, chunks


def relevant(hit, q):
    d = hit.get("doc")
    return bool(d) and d.get("page_start") in q.get("expected_pages", [])


def attribution_ok(hit):
    d = hit.get("doc")
    return bool(d) and d.get("doc_id") and 1 <= d.get("page_start", 0) <= d.get("page_end", 0) \
        and bool(d.get("filename"))


def main():
    data = json.loads((HERE / "EVAL_SET.json").read_text(encoding="utf-8"))
    queries = data["queries"]
    with tempfile.TemporaryDirectory() as td:
        store, chunks = build_store(Path(td))
        rows = []
        for q in queries:
            res = store.search(q["q"])
            hits = res[:K]
            rel = [h for h in hits if relevant(h, q)]
            ranks = [i for i, h in enumerate(hits, 1) if relevant(h, q)]
            total_rel = None
            if q["answerable"]:
                # relevant universe: all chunks of the doc on the expected pages
                total_rel = max(
                    sum(1 for c in chunks
                        if c["page_start"] in q.get("expected_pages", [])), 1)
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
    # attribution: over every returned hit, fraction carrying a consistent doc block
    n_hits = sum(r["returned"] for r in rows)
    n_attr = sum(round(r["attr"] * r["returned"], 10) for r in rows if r["returned"])
    report = {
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
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
