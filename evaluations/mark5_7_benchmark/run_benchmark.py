#!/usr/bin/env python3
"""Mark 5.7.1 independent evaluation runner.

Evaluates the current RYUKAI router against benchmark_cases.json. Deterministic:
no sampling, no model, just the Router's four paths. Emits report.json plus a
printed summary. This runner is independent of the tests/ suite - it lives in
its own directory and does not import test code.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.router import Router, RouteType  # noqa: E402


CASES = Path(__file__).resolve().parent / "benchmark_cases.json"
REPORT = Path(__file__).resolve().parent / "benchmark_report.json"


def evaluate(router: Router, cases: list) -> dict:
    """Run every case through the Router. Score route match and answer match
    against KB ground truth (expected/acceptable), never against the model."""
    results = []
    for case in cases:
        q = case["question"]
        route_type, ans = router.route(q)
        route_str = route_type.value if isinstance(route_type, RouteType) else str(route_type)
        expected_route = case["expected_route"]
        route_ok = route_str == expected_route
        answer_ok = ans.strip() in case["acceptable"]
        clean = ("\x1e" not in ans) and ("\n" not in ans)
        results.append({
            "id": case["id"],
            "category": case["category"],
            "question": q,
            "expected_route": expected_route,
            "actual_route": route_str,
            "expected_answer": case["expected_answer"],
            "acceptable": case["acceptable"],
            "actual_answer": ans,
            "route_match": route_ok,
            "answer_match": answer_ok,
            "clean": clean,
            "pass": route_ok and answer_ok and clean,
        })
    return results


def summarize(results: list) -> dict:
    """Compute the eight report metrics."""
    total = len(results)
    passed = sum(r["pass"] for r in results)
    route_ok = sum(r["route_match"] for r in results)
    answer_ok = sum(r["answer_match"] for r in results)
    clean = sum(r["clean"] for r in results)

    by_cat = {}
    for r in results:
        cat = r["category"]
        c = by_cat.setdefault(cat, {"total": 0, "passed": 0, "route_ok": 0, "answer_ok": 0})
        c["total"] += 1
        c["passed"] += r["pass"]
        c["route_ok"] += r["route_match"]
        c["answer_ok"] += r["answer_match"]
    for c in by_cat.values():
        c["accuracy"] = round(c["passed"] / c["total"] * 100, 1)

    abstain_expected = [r for r in results if r["expected_answer"] == "I do not know"]
    abstain_ok = sum(1 for r in abstain_expected
                     if r["answer_match"] and not any(
                         k in r["actual_answer"].lower() for k in ["paris", "4", "tokyo"]))

    supported = [r for r in results if r["category"] in ("arithmetic", "supported_knowledge")]
    supported_ok = sum(r["answer_match"] for r in supported)

    false_pos = [r for r in results
                 if r["expected_answer"] == "I do not know" and not r["answer_match"]]

    failed = [r for r in results if not r["pass"]]

    return {
        "totals": {
            "total": total,
            "passed": passed,
            "overall_accuracy_pct": round(passed / total * 100, 1),
            "route_selection_accuracy_pct": round(route_ok / total * 100, 1),
            "answer_accuracy_pct": round(answer_ok / total * 100, 1),
            "clean_output_pct": round(clean / total * 100, 1),
        },
        "category_accuracy": by_cat,
        "false_positive_rate_pct": round(len(false_pos) / total * 100, 1),
        "false_positive_cases": [r["id"] for r in false_pos],
        "appropriate_abstention_rate_pct": round(abstain_ok / len(abstain_expected) * 100, 1)
                                          if abstain_expected else 100.0,
        "supported_coverage_pct": round(supported_ok / len(supported) * 100, 1),
        "failed_questions": [{
            "id": r["id"], "category": r["category"], "question": r["question"],
            "expected_route": r["expected_route"], "actual_route": r["actual_route"],
            "expected_answer": r["expected_answer"], "actual_answer": r["actual_answer"],
        } for r in failed],
    }


def main() -> int:
    router = Router(device="cpu")
    data = json.loads(CASES.read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) == 100, f"expected 100 cases, got {len(cases)}"

    results = evaluate(router, cases)
    summary = summarize(results)
    report = {
        "benchmark": data["name"],
        "version": data["version"],
        "runner": "run_benchmark.py (independent of tests/)",
        "results": results,
        "summary": summary,
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"RYUKAI {data['name']} ({data['version']})")
    print(f"Total cases: {summary['totals']['total']}")
    print(f"Overall answer accuracy:     {summary['totals']['answer_accuracy_pct']}%")
    print(f"Route-selection accuracy:    {summary['totals']['route_selection_accuracy_pct']}%")
    print(f"Overall pass accuracy:       {summary['totals']['overall_accuracy_pct']}%")
    print(f"Clean output:                {summary['totals']['clean_output_pct']}%")
    print(f"Supported-question coverage: {summary['supported_coverage_pct']}%")
    print(f"Appropriate abstention rate: {summary['appropriate_abstention_rate_pct']}%")
    print(f"False-positive rate:         {summary['false_positive_rate_pct']}%")
    print("\nPer-category accuracy:")
    for cat, c in sorted(summary["category_accuracy"].items()):
        print(f"  {cat:<20} {c['passed']}/{c['total']} ({c['accuracy']}%)")
    print(f"\nFailed cases: {len(summary['failed_questions'])}")
    for f in summary["failed_questions"]:
        print(f"  {f['id']} [{f['category']}]: {f['question']!r}")
        print(f"      expected route={f['expected_route']} answer={f['expected_answer']!r}")
        print(f"      actual   route={f['actual_route']} answer={f['actual_answer']!r}")
    print(f"\nFull report -> {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
