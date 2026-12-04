"""Mark 3.3: deterministic candidate selection (pure analysis layer).

Reads a study manifest plus the run directories it links to, validates
metric provenance and comparability, and ranks eligible candidates by a
supported metric. Never writes, never executes, never promotes: the
run artifacts (metadata.json / summary.json) are the source of truth,
and the ExperimentRegistry is bypassed on purpose (its index is stale
for sweep-produced runs).
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Metric registry: only metrics the runner actually persists as single
# values in <run_dir>/summary.json (written in the runner's finally
# block for both COMPLETED and FAILED runs).
# ---------------------------------------------------------------------------

METRIC_REGISTRY: Dict[str, Dict[str, Any]] = {
    "final_val_loss": {
        "id": "final_val_loss",
        "storage": "summary.json",
        "direction": "minimize",
        "derived_from": None,
        "conditions": "evaluation",
        "missing_behavior": "candidate ineligible (METRIC_MISSING); a persisted 0.0 is a valid value",
    },
    "perplexity": {
        "id": "perplexity",
        "storage": "summary.json",
        "direction": "minimize",
        "derived_from": "final_val_loss",
        "conditions": "evaluation",
        "missing_behavior": "candidate ineligible (METRIC_MISSING); derived, not independent evidence",
    },
    "tokens_per_sec": {
        "id": "tokens_per_sec",
        "storage": "summary.json",
        "direction": "maximize",
        "derived_from": None,
        "conditions": "performance",
        "missing_behavior": "candidate ineligible (METRIC_MISSING)",
    },
    "samples_per_sec": {
        "id": "samples_per_sec",
        "storage": "summary.json",
        "direction": "maximize",
        "derived_from": None,
        "conditions": "performance",
        "missing_behavior": "candidate ineligible (METRIC_MISSING)",
    },
}


def validate_metric(metric: str) -> Dict[str, Any]:
    """Return the registry entry for `metric`; ValueError if unsupported."""
    spec = METRIC_REGISTRY.get(metric)
    if spec is None:
        raise ValueError(
            f"Unsupported metric {metric!r}; supported: {sorted(METRIC_REGISTRY)}")
    return spec


def extract_metric(run_dir, metric: str) -> Tuple[Optional[float], Optional[str]]:
    """Extract a persisted metric value from <run_dir>/summary.json.

    Zero-safe (0.0 is a valid value, never truthiness-tested),
    type-strict (bools and wrong types are METRIC_MISSING),
    finite-only (NaN/+inf are METRIC_NON_FINITE).
    """
    spec = validate_metric(metric)
    path = Path(run_dir) / "summary.json"
    if not path.exists():
        return None, "METRIC_MISSING"
    try:
        with open(path) as f:
            summary = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None, "METRIC_MISSING"
    value = summary.get(spec["id"])
    if value is None or isinstance(value, bool):
        return None, "METRIC_MISSING"
    if not isinstance(value, (int, float)):
        return None, "METRIC_MISSING"
    value = float(value)
    if not math.isfinite(value):
        return None, "METRIC_NON_FINITE"
    return value, None


# Single source of truth for comparison fields: name -> source.
# Required fields flag COMPARISON_METADATA_MISSING when absent; the two
# optional fields stay in the signature so present values still group
# runs (the runner omits val_dataset_hash with no validation path;
# vocab_size only exists when a tokenizer was configured).
_SIG_FIELDS: Dict[str, List[Tuple[str, str]]] = {
    "evaluation": [
        ("seed", "meta"), ("train_dataset_hash", "meta"),
        ("val_dataset_hash", "meta"), ("torch_threads", "meta"),
        ("eval_interval", "evaluation"), ("eval_batches", "evaluation"),
        ("vocab_size", "model"),
    ],
    "performance": [
        ("seed", "meta"), ("train_dataset_hash", "meta"),
        ("val_dataset_hash", "meta"), ("torch_threads", "meta"),
        ("eval_interval", "evaluation"), ("eval_batches", "evaluation"),
        ("vocab_size", "model"),
        ("num_threads", "training"), ("batch_size", "training"),
        ("block_size", "model"),
        ("system_info", "meta"), ("git_commit", "meta"),
        ("core_file_hashes", "meta"),
    ],
}
_OPTIONAL_FIELDS = {"val_dataset_hash", "vocab_size"}


def _field_value(candidate: Dict[str, Any], metadata: Dict[str, Any],
                 name: str, source: str) -> Any:
    if source == "meta":
        return metadata.get(name)
    return candidate.get("config", {}).get(source, {}).get(name)


def _missing_required_fields(candidate: Dict[str, Any], metadata: Dict[str, Any],
                             conditions: str) -> List[str]:
    """Required comparison fields that are absent (missing key or null).

    Absence is never treated as matching: a candidate lacking a required
    field cannot be verified comparable, so it is flagged, not grouped.
    """
    fields = _SIG_FIELDS[conditions]
    missing = [n for n, s in fields
               if n not in _OPTIONAL_FIELDS
               and _field_value(candidate, metadata, n, s) is None]
    return missing


def _condition_signature(candidate: Dict[str, Any], metadata: Dict[str, Any],
                         conditions: str) -> str:
    """Comparability signature for one candidate (spec section 5).

    Evaluation metrics: dataset fingerprints, seed, thread settings and
    eval protocol. Performance metrics additionally need matching
    hardware/runtime context and workload shape. Intentional model-config
    differences (n_layer, n_head, n_embd, dropout, bias) are
    deliberately excluded - they are the independent variables under
    study, not a condition violation.
    """
    sig = {name: _field_value(candidate, metadata, name, source)
           for name, source in _SIG_FIELDS[conditions]}
    return json.dumps(sig, sort_keys=True, default=str)


def _resolve_baseline(manifest: Dict[str, Any], results: List[Dict[str, Any]],
                     mspec: Dict[str, Any],
                     recommended: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Identify the ablation baseline by provenance, never by position."""
    if manifest.get("type") != "ablation":
        return {
            "available": False,
            "reason": ("Sweep study has no baseline control candidate; baseline "
                       "deltas are unavailable. Candidates are ranked within the "
                       "study instead."),
        }
    base_hash = manifest.get("baseline_config_hash")
    baseline = None
    for r in results:
        cand = r["candidate"]
        if cand.get("ablation") is None and cand.get("config_hash") == base_hash:
            baseline = r
            break
    if baseline is None:
        return {
            "available": False,
            "reason": ("Ablation study has no verifiable baseline control "
                       "candidate (baseline identity mismatch with the "
                       "manifest)."),
        }
    out: Dict[str, Any] = {
        "available": True,
        "candidate_id": baseline["candidate_id"],
        "metric_value": baseline["metric_value"],
        "deltas": None,
    }
    if recommended is not None and baseline["metric_value"] is not None:
        base_v = baseline["metric_value"]
        rec_v = recommended["metric_value"]
        if base_v == 0:
            rel: Optional[float] = None
            note = ("baseline value is zero; relative delta is undefined "
                    "(division by zero)")
        else:
            rel = (rec_v - base_v) / abs(base_v) * 100.0
            note = "relative delta = (recommended - baseline) / baseline * 100"
        if mspec["direction"] == "minimize":
            interpretation = ("better" if rec_v < base_v
                              else "worse" if rec_v > base_v else "equal")
        else:
            interpretation = ("better" if rec_v > base_v
                              else "worse" if rec_v < base_v else "equal")
        out["deltas"] = {
            "absolute": float(rec_v - base_v),
            "relative": rel,
            "interpretation": interpretation,
            "note": note,
        }
    elif recommended is not None:
        out["deltas"] = {
            "absolute": None, "relative": None, "interpretation": None,
            "note": "baseline metric unavailable; deltas not computed",
        }
    return out


def recommend_best_candidate(manifest_path: str, metric: str,
                             tiebreaker: Optional[str] = None) -> Dict[str, Any]:
    """Rank eligible candidates of a study by `metric` and recommend one.

    Pure read-only analysis: reads the manifest and the run directories
    it links to, writes nothing, never promotes. Deterministic: stable
    manifest order breaks ties; no filesystem iteration, no RNG. The
    authoritative result for a candidate is its current `run_id`
    pointer only - retry attempts are not independent evidence.
    """
    mspec = validate_metric(metric)
    tspec = validate_metric(tiebreaker) if tiebreaker is not None else None

    with open(manifest_path) as f:
        manifest = json.load(f)
    runs_dir = Path(manifest_path).parent.parent

    # Phase 1: per-candidate hard checks in manifest order. A hard
    # failure stops reason accumulation for that candidate.
    results: List[Dict[str, Any]] = []
    for cand in manifest.get("candidates", []):
        run_id = cand.get("run_id")
        reasons: List[str] = []
        metadata: Dict[str, Any] = {}
        value: Optional[float] = None
        if run_id is None:
            reasons.append("RUN_NOT_FOUND")
        else:
            meta_path = runs_dir / run_id / "metadata.json"
            if not meta_path.exists():
                reasons.append("RUN_NOT_FOUND")
            else:
                with open(meta_path) as f:
                    metadata = json.load(f)
                if metadata.get("run_id") != run_id:
                    reasons.append("INVALID_RUN_LINKAGE")
                if metadata.get("config_hash") != cand.get("config_hash"):
                    reasons.append("CANDIDATE_MANIFEST_MISMATCH")
                if (metadata.get("status") != "COMPLETED"
                        or cand.get("status") != "completed"):
                    reasons.append("RUN_NOT_COMPLETED")
        if not reasons:
            value, merr = extract_metric(str(runs_dir / run_id), metric)
            if merr:
                reasons.append(merr)
        results.append({
            "candidate_id": cand.get("candidate_id"),
            "status": cand.get("status"),
            "run_id": run_id,
            "reasons": reasons,
            "metric_value": value,
            "candidate": cand,
            "metadata": metadata,
        })

    # Phase 2: comparability. Absent required comparison metadata is
    # never treated as matching (COMPARISON_METADATA_MISSING); remaining
    # candidates join condition-signature groups. A lone group has no
    # comparable peer: with any peer candidate present it is
    # CONDITION_MISMATCH; in a one-candidate study it is
    # NO_COMPARABLE_PEERS (never assume conditions match).
    complete: List[int] = []
    for i, r in enumerate(results):
        if r["reasons"] or r["metric_value"] is None:
            continue
        if _missing_required_fields(r["candidate"], r["metadata"],
                                    mspec["conditions"]):
            r["reasons"].append("COMPARISON_METADATA_MISSING")
            continue
        complete.append(i)
    groups: Dict[str, List[int]] = {}
    for i in complete:
        r = results[i]
        sig = _condition_signature(r["candidate"], r["metadata"], mspec["conditions"])
        groups.setdefault(sig, []).append(i)
    no_peers = len(groups) == 1 and len(manifest.get("candidates", [])) == 1
    for group in groups.values():
        if len(group) == 1:
            results[group[0]]["reasons"].append(
                "NO_COMPARABLE_PEERS" if no_peers else "CONDITION_MISMATCH")

    ranked = [r for r in results if not r["reasons"]]
    ranked.sort(key=lambda r: r["metric_value"],
                reverse=(mspec["direction"] == "maximize"))

    # Tie handling: stable sort already preserves manifest order on equal
    # values; a requested tiebreaker may break the tie deterministically.
    tie: Dict[str, Any] = {"tied": False, "resolution": None}
    recommended: Optional[Dict[str, Any]] = ranked[0] if ranked else None
    if len(ranked) >= 2 and ranked[0]["metric_value"] == ranked[1]["metric_value"]:
        tie["tied"] = True
        tied_group = [r for r in ranked
                      if r["metric_value"] == ranked[0]["metric_value"]]
        if tspec is not None:
            def tscore(r: Dict[str, Any]) -> float:
                tv, _ = extract_metric(str(runs_dir / r["run_id"]), tspec["id"])
                if tv is None:
                    # a missing tiebreaker value can never win the tie
                    return float("inf") if tspec["direction"] == "minimize" \
                        else float("-inf")
                return tv
            scores = [tscore(r) for r in tied_group]
            if len(set(scores)) > 1:
                if tspec["direction"] == "maximize":
                    recommended = max(tied_group, key=tscore)
                else:
                    recommended = min(tied_group, key=tscore)
                tie["resolution"] = "tiebreaker"
            else:
                tie["resolution"] = "manifest_order"
        else:
            tie["resolution"] = "manifest_order"

    ineligible = [{
        "candidate_id": r["candidate_id"],
        "status": r["status"],
        "reasons": r["reasons"],
    } for r in results if r["reasons"]]

    limitations = ["No statistical significance is claimed; the ranking is "
                   "descriptive only."]
    if mspec.get("derived_from"):
        limitations.append(
            f"{mspec['id']} is derived from {mspec['derived_from']}; it is not "
            "independent evidence and must not be treated as such.")

    if recommended is not None:
        evidence_status = "DESCRIPTIVE_ONLY"
        explanation = (
            f"Ranked {len(ranked)} eligible candidate(s) by {metric} "
            f"({mspec['direction']}); recommended {recommended['candidate_id']} "
            f"(run {recommended['run_id']}). Descriptive ranking only; no "
            "statistical inference is made.")
    else:
        evidence_status = "INCONCLUSIVE"
        why = ("; ".join(f"{r['candidate_id']}: {', '.join(r['reasons'])}"
                         for r in results if r["reasons"])
               or "the study has no candidates")
        explanation = (
            f"No candidate can be recommended: {why}. Comparison remains "
            "descriptive only; no statistical significance is claimed.")

    return {
        "study_id": manifest.get("study_id"),
        "study_fingerprint": manifest.get("study_fingerprint"),
        "metric": metric,
        "tiebreaker": tiebreaker,
        "ranked_candidates": [
            {"candidate_id": r["candidate_id"], "metric_value": r["metric_value"],
             "run_id": r["run_id"]}
            for r in ranked
        ],
        "ineligible_candidates": ineligible,
        "recommended_candidate_id": (recommended["candidate_id"]
                                     if recommended else None),
        "recommended_run_id": (recommended["run_id"] if recommended else None),
        "recommended_metric_value": (recommended["metric_value"]
                                     if recommended else None),
        "evidence_status": evidence_status,
        "baseline": _resolve_baseline(manifest, results, mspec, recommended),
        "tie": tie,
        "limitations": limitations,
        "selection_explanation": explanation,
    }
