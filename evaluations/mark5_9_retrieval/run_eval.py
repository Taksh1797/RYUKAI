"""Mark 5.9 retrieval evaluation runner.

Usage:
    python -m evaluations.mark5_9_retrieval.run_eval            # prints + saves results.json
    python -m evaluations.mark5_9_retrieval.run_eval --baseline  # saves baseline_results.json

Deterministic: creates a fresh temp notes dir, inserts dataset notes in order,
runs each query through NoteStore.search, and checks expectations.
"""

import argparse
import json
import tempfile
from pathlib import Path

from src.study_assistant import NoteStore

HERE = Path(__file__).parent
DATASET = HERE / "eval_dataset.json"


def run():
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        store = NoteStore(Path(tmp))
        for note in data["notes"]:
            store.create(note["title"], note["content"], note["tags"])

        results = []
        correct = 0
        for item in data["queries"]:
            q = item["query"]
            res = store.search(q)
            top = res[0]["title"] if res else None
            ok = True
            if item["expect"] == "hit":
                if not res:
                    ok = False
                elif item.get("expect_top") and top != item["expect_top"]:
                    ok = False
            else:  # "miss"
                if res:
                    ok = False
            correct += int(ok)
            results.append({
                "query": q,
                "category": item["category"],
                "expect": item["expect"],
                "expect_top": item.get("expect_top"),
                "top": top,
                "n_results": len(res),
                "pass": ok,
            })

        total = len(results)
        by_cat = {}
        for r in results:
            c = by_cat.setdefault(r["category"], {"pass": 0, "total": 0})
            c["total"] += 1
            c["pass"] += int(r["pass"])
        return {"total": total, "correct": correct, "results": results, "by_category": by_cat}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    out = run()
    out_name = "baseline_results.json" if args.baseline else "results.json"
    (HERE / out_name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{out['correct']}/{out['total']} correct -> {HERE / out_name}")
    for r in out["results"]:
        mark = "ok " if r["pass"] else "FAIL"
        print(f"  [{mark}] {r['query']!r} ({r['category']}): top={r['top']}")


if __name__ == "__main__":
    main()
