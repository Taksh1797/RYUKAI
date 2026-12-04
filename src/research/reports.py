"""Mark 3.3: comparative research reports (JSON + Markdown).

Read-only analysis layer on top of selection.recommend_best_candidate.
Writes exactly two new artifacts under <runs_dir>/reports/; never
touches run directories, the manifest, or any execution state. The
ExperimentRegistry is bypassed on purpose (filesystem is source of truth).
"""

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.research.selection import (
    METRIC_REGISTRY,
    recommend_best_candidate,
    validate_metric,
)


def _write_text_atomic(path: Path, text: str) -> None:
    """Atomic text write (same pattern as sweep._write_json_atomic)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False,
        suffix=".tmp", encoding="utf-8")
    try:
        with f:
            f.write(text)
        os.replace(f.name, path)
    except BaseException:
        # an interrupted write must not leave a partial or stray file:
        # the previous report (if any) stays intact
        try:
            f.close()
            os.unlink(f.name)
        except OSError:
            pass
        raise


def _study_status(manifest: Dict[str, Any]) -> str:
    """Manifest status, downgraded to 'incomplete' when any run failed."""
    if manifest.get("status") == "completed":
        counts = (manifest.get("summary") or {}).get("counts") or {}
        if counts.get("failed", 0) > 0:
            return "incomplete"
    return manifest.get("status") or "unknown"


def _candidate_results(manifest: Dict[str, Any],
                       selection: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every candidate in manifest order: status, value, rank, reasons.

    Failed and ineligible candidates stay visible - never silently
    omitted from the report.
    """
    values = {r["candidate_id"]: r["metric_value"]
              for r in selection["ranked_candidates"]}
    ranks = {r["candidate_id"]: i
             for i, r in enumerate(selection["ranked_candidates"], 1)}
    inelig = {c["candidate_id"]: c["reasons"]
              for c in selection["ineligible_candidates"]}
    out = []
    for c in manifest.get("candidates", []):
        cid = c.get("candidate_id")
        out.append({
            "candidate_id": cid,
            "status": c.get("status"),
            "run_id": c.get("run_id"),
            "metric_value": values.get(cid),
            "rank": ranks.get(cid),
            "reasons": inelig.get(cid, []),
        })
    return out


def _experimental_conditions(manifest: Dict[str, Any],
                            selection: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic conditions block: manifest facts, no timestamps."""
    mspec = METRIC_REGISTRY[selection["metric"]]
    return {
        "study_type": manifest.get("type", "sweep"),
        "seed": manifest.get("seed"),
        "selection_strategy": manifest.get("selection_strategy"),
        "metric": selection["metric"],
        "metric_direction": mspec["direction"],
        "tiebreaker": selection.get("tiebreaker"),
        "candidates": [
            {"candidate_id": c.get("candidate_id"),
             "config_hash": c.get("config_hash"),
             "status": c.get("status"),
             "run_id": c.get("run_id"),
             "ablation": c.get("ablation")}
            for c in manifest.get("candidates", [])
        ],
    }


# Explicit units so metric values are never unit-less in Markdown
UNITS = {
    "final_val_loss": "nats/token",
    "perplexity": "words",
    "tokens_per_sec": "tokens/s",
    "samples_per_sec": "samples/s",
}


def _fmt_metric(value: Optional[float], metric: str) -> str:
    if value is None:
        return "N/A"
    unit = UNITS.get(metric, "")
    return f"{value:.6g} {unit}".rstrip()


def _render_markdown(manifest: Dict[str, Any], selection: Dict[str, Any],
                     data: Dict[str, Any]) -> str:
    metric = selection["metric"]
    mspec = METRIC_REGISTRY[metric]
    w: List[str] = []
    a = w.append
    a(f"# Comparative research report: {manifest.get('study_id')}")
    a("")
    a(f"- Study fingerprint: {manifest.get('study_fingerprint')}")
    a(f"- Generated at: {data['generated_at']}")
    a(f"- Study status: {data['study_status']}")
    a("")

    a("## Executive summary")
    a("")
    if data["evidence_status"] == "DESCRIPTIVE_ONLY":
        a(f"Ranked {len(selection['ranked_candidates'])} eligible candidate(s) "
          f"by {metric} ({mspec['direction']}). Recommended "
          f"{selection['recommended_candidate_id']} "
          f"(run {selection['recommended_run_id']}), value "
          f"{_fmt_metric(selection['recommended_metric_value'], metric)}. "
          "Descriptive ranking only; no statistical inference is made.")
    else:
        a(f"No recommendation: {selection['selection_explanation']}")
    a("")

    a("## Experimental conditions")
    a("")
    cond = data["experimental_conditions"]
    a(f"- Study type: {cond['study_type']}")
    a(f"- Seed: {cond['seed']}")
    a(f"- Selection strategy: {cond['selection_strategy']}")
    tb = f"; tiebreaker: {cond['tiebreaker']}" if cond["tiebreaker"] else ""
    a(f"- Metric: {metric} ({mspec['direction']}{tb})")
    for c in cond["candidates"]:
        abl = c["ablation"]
        label = f" (ablation {abl['name']}: {abl['operation']})" if abl else ""
        a(f"- {c['candidate_id']}: config {c['config_hash']}, "
          f"status {c['status']}, run {c['run_id']}{label}")
    a("")

    a("## Candidates")
    a("")
    a("| Candidate | Status | Run | Metric value | Rank | Reasons |")
    a("|---|---|---|---|---|---|")
    for c in data["candidate_results"]:
        a(f"| {c['candidate_id']} | {c['status']} | {c['run_id']} | "
          f"{_fmt_metric(c['metric_value'], metric)} | {c['rank']} | "
          f"{', '.join(c['reasons']) or '-'} |")
    a("")

    a("## Ranking")
    a("")
    if data["ranked_candidates"]:
        for i, r in enumerate(data["ranked_candidates"], 1):
            a(f"{i}. {r['candidate_id']} (run {r['run_id']}) — "
              f"{_fmt_metric(r['metric_value'], metric)}")
        if selection["tie"]["tied"]:
            a(f"Tie among the top candidates resolved by: "
              f"{selection['tie']['resolution']}.")
    else:
        a("No eligible candidates; nothing is ranked.")
    a("")

    a("## Eligibility")
    a("")
    if data["ineligible_candidates"]:
        for c in data["ineligible_candidates"]:
            a(f"- {c['candidate_id']}: {', '.join(c['reasons'])}")
    else:
        a("All candidates eligible.")
    a("")

    a("## Baseline")
    a("")
    b = data["baseline"]
    if b["available"]:
        a(f"Baseline control: {b['candidate_id']} "
          f"({_fmt_metric(b['metric_value'], metric)}).")
        d = b.get("deltas")
        if d is None:
            a("- Deltas: not computed (no recommendation to compare).")
        else:
            absd = d["absolute"]
            reld = d.get("relative")
            a(f"- Absolute delta (recommended - baseline): "
              f"{_fmt_metric(absd, metric) if absd is not None else 'N/A'}")
            a(f"- Relative delta: "
              f"{f'{reld:.2f}%' if reld is not None else 'N/A (undefined)'} "
              f"— {d['note']}")
            a(f"- Interpretation: {d['interpretation']}")
    else:
        a(f"Unavailable: {b['reason']}")
    a("")

    a("## Limitations")
    a("")
    for lim in data["limitations"]:
        a(f"- {lim}")
    a("")

    a("## Recommendation")
    a("")
    if data["evidence_status"] == "DESCRIPTIVE_ONLY":
        a(f"Recommended candidate: {selection['recommended_candidate_id']} "
          f"(run {selection['recommended_run_id']}). "
          "Evidence status: DESCRIPTIVE_ONLY.")
    else:
        a("No recommendation. Evidence status: INCONCLUSIVE.")
    a("")
    a("Safety statement: this report is descriptive only. It claims no "
      "statistical significance; no automatic promotion of any candidate is "
      "implied. Promotion requires explicit human approval through the "
      "version manager.")
    a("")
    return "\n".join(w)


def generate_report(manifest_path: str, metric: str,
                    tiebreaker: Optional[str] = None) -> Dict[str, Any]:
    """Generate the versioned JSON + Markdown report for a study.

    Read-only w.r.t. execution state: creates only
    <runs_dir>/reports/<study_id>_report.{json,md}. JSONDecodeError from a
    corrupt manifest and ValueError for unsupported metrics propagate.
    """
    mspec = validate_metric(metric)
    if tiebreaker is not None:
        validate_metric(tiebreaker)

    with open(manifest_path) as f:
        manifest = json.load(f)

    selection = recommend_best_candidate(manifest_path, metric, tiebreaker)
    study_id = manifest.get("study_id") or "study"
    # filename-safe study id: "..\..\evil" or "a/b" collapse to their
    # basename, so artifacts always stay inside reports/
    safe = Path(study_id).name.replace("/", "_").replace("\\", "_")
    reports_dir = Path(manifest_path).parent.parent / "reports"
    json_path = reports_dir / f"{safe}_report.json"
    md_path = reports_dir / f"{safe}_report.md"

    data: Dict[str, Any] = {
        "schema_version": 1,
        "study_id": study_id,
        "study_fingerprint": manifest.get("study_fingerprint"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "study_status": _study_status(manifest),
        "selection": selection,
        "evidence_status": selection["evidence_status"],
        "experimental_conditions": _experimental_conditions(manifest, selection),
        "baseline": selection["baseline"],
        "candidate_results": _candidate_results(manifest, selection),
        "ranked_candidates": selection["ranked_candidates"],
        "ineligible_candidates": selection["ineligible_candidates"],
        "limitations": selection["limitations"],
    }
    _write_text_atomic(json_path, json.dumps(data, indent=2))
    _write_text_atomic(md_path, _render_markdown(manifest, selection, data))
    return {"report": data, "json_path": json_path, "md_path": md_path}
