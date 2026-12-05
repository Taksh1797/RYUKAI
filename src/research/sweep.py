"""Mark 3.1: study manifest + deterministic sweep executor.

Creates a persistent study manifest under <runs_dir>/studies/<study_id>.json,
generates candidates deterministically, executes them sequentially via
ExperimentRunner, and supports reload/reuse, retry, cancel, stale-record
detection and budgets. No auto-promotion; promotion stays manual.
"""

import hashlib
import itertools
import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.research.config import ExperimentConfig
from src.research.runner import ExperimentRunner

SCHEMA_VERSION = 1

# Metrics copied into the study summary (falsy-zero-safe: explicit `is not None`)
_SUMMARY_METRICS = (
    "final_val_loss", "final_train_loss", "perplexity",
    "tokens_per_sec", "samples_per_sec", "total_time_sec",
)


@dataclass
class SweepParam:
    """One sweep axis. type: 'categorical' (list), 'log_uniform'
    ({'low','high','samples'} in exponent space), or 'integer_range'
    ({'low','high','step'})."""
    name: str
    type: str
    values: Any


@dataclass
class SweepDefinition:
    name: str
    baseline: ExperimentConfig
    params: List[SweepParam]
    seed: Optional[int] = None
    selection_strategy: str = "best_by_val_loss"
    max_candidates: Optional[int] = None
    max_runs: Optional[int] = None
    max_total_time_sec: Optional[float] = None
    max_retries: int = 0
    parent_checkpoint: Optional[str] = None


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

def _param_values(p: SweepParam) -> List[Any]:
    if p.type == "categorical":
        return list(p.values)
    if p.type == "log_uniform":
        low, high = p.values["low"], p.values["high"]
        n = p.values["samples"]
        if n < 1:
            raise ValueError("log_uniform 'samples' must be >= 1")
        if n == 1:
            return [10.0 ** low]
        # uniform in log-space, bounds inclusive on the exponent
        return [10.0 ** (low + (high - low) * i / (n - 1)) for i in range(n)]
    if p.type == "integer_range":
        low, high, step = p.values["low"], p.values["high"], p.values["step"]
        if step < 1:
            raise ValueError("integer_range 'step' must be >= 1")
        return list(range(low, high + 1, step))
    raise ValueError(f"Unknown sweep param type: {p.type}")


def _apply_param(cfg: ExperimentConfig, name: str, value: Any) -> ExperimentConfig:
    """Set a dotted config key (e.g. 'training.learning_rate') on cfg."""
    data = cfg.to_dict()
    top, _, rest = name.partition(".")
    node = data[top]  # KeyError on unknown top-level key, per contract
    if rest:
        node[rest] = value
    else:
        data[top] = value
    return ExperimentConfig.from_dict(data)


def generate_candidates(defn: SweepDefinition) -> List[Dict[str, Any]]:
    """Deterministic lexicographic grid over param declaration order.

    Pre-validates every config (fail fast on the first invalid one),
    deduplicates by config hash (first occurrence kept), and stops at
    max_candidates. Zero params -> single baseline candidate.
    """
    value_lists = [_param_values(p) for p in defn.params]
    cands: List[Dict[str, Any]] = []
    seen: set = set()
    for combo in itertools.product(*value_lists):
        cfg = defn.baseline
        for p, v in zip(defn.params, combo):
            cfg = _apply_param(cfg, p.name, v)
        h = cfg.config_hash()
        if h in seen:
            continue
        seen.add(h)
        cands.append({"config": cfg.to_dict(), "config_hash": h})
        if defn.max_candidates is not None and len(cands) >= defn.max_candidates:
            break
    return cands


def study_fingerprint(defn: SweepDefinition) -> str:
    """SHA-256 of the canonical study definition (deterministic)."""
    payload = {
        "type": "sweep",
        "schema_version": SCHEMA_VERSION,
        "baseline_config_hash": defn.baseline.config_hash(),
        "baseline_fingerprint": defn.baseline.compatibility_fingerprint(),
        "params": [
            {"name": p.name, "type": p.type, "values": p.values}
            for p in defn.params
        ],
        "seed": defn.seed if defn.seed is not None else defn.baseline.seed,
        "sampling_algorithm": "deterministic-grid",
        "budgets": {
            "max_candidates": defn.max_candidates,
            "max_runs": defn.max_runs,
            "max_total_time_sec": defn.max_total_time_sec,
            "max_retries": defn.max_retries,
        },
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Manifest persistence
# ---------------------------------------------------------------------------

def _write_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, suffix=".tmp"
    ) as f:
        json.dump(data, f, indent=2)
        tmp = f.name
    os.replace(tmp, path)


def create_study(defn: SweepDefinition, runs_dir: str) -> Dict[str, Any]:
    """Generate candidates and write a new active study manifest."""
    studies_dir = Path(runs_dir) / "studies"
    study_id = "swp_" + str(uuid.uuid4())[:12]
    cands = generate_candidates(defn)
    manifest: Dict[str, Any] = {
        "study_id": study_id,
        "study_fingerprint": study_fingerprint(defn),
        "type": "sweep",
        "name": defn.name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "baseline_config_hash": defn.baseline.config_hash(),
        "status": "active",
        "selection_strategy": defn.selection_strategy,
        "max_retries": defn.max_retries,
        "max_runs": defn.max_runs,
        "max_total_time_sec": defn.max_total_time_sec,
        "parent_checkpoint": defn.parent_checkpoint,
        "candidates": [
            {
                "candidate_id": f"cand_{i + 1:03d}",
                "config_hash": c["config_hash"],
                "config": c["config"],
                "run_id": None,
                "status": "pending",
                "retry_count": 0,
                "promoted_version": None,
            }
            for i, c in enumerate(cands)
        ],
        "summary": None,
    }
    _write_json_atomic(studies_dir / f"{study_id}.json", manifest)
    return manifest


def load_study(manifest_path: str) -> Dict[str, Any]:
    with open(manifest_path, "r") as f:
        return json.load(f)


def cancel_study(manifest_path: str) -> Dict[str, Any]:
    m = load_study(manifest_path)
    m["status"] = "cancelled"
    _write_json_atomic(Path(manifest_path), m)
    return m


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def _mark_stale_running_records(m: Dict[str, Any], runs_dir: Path) -> None:
    """Mark orphan RUNNING records as interrupted; artifacts preserved."""
    known = {c["run_id"] for c in m["candidates"] if c.get("run_id") is not None}
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir() or d.name == "studies":
            continue
        meta_p = d / "metadata.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        if meta.get("status") == "RUNNING" and meta.get("run_id") not in known:
            meta["status"] = "interrupted"
            meta["error"] = "stale-running-record-detected-on-reload"
            _write_json_atomic(meta_p, meta)


def build_study_summary(m: Dict[str, Any], runs_dir: str) -> Dict[str, Any]:
    """Aggregate completed candidates. Falsy-zero safe (is not None)."""
    runs = Path(runs_dir)
    counts = {"completed": 0, "failed": 0, "interrupted": 0, "pending": 0}
    results = []
    for c in m["candidates"]:
        entry = {
            "candidate_id": c.get("candidate_id"),
            "config_hash": c.get("config_hash"),
            "status": c.get("status"),
            "retry_count": c.get("retry_count", 0),
            "run_id": c.get("run_id"),
            "promoted_version": c.get("promoted_version"),
        }
        if c.get("run_id") is not None and c.get("status") == "completed":
            counts["completed"] += 1
            sp = runs / c["run_id"] / "summary.json"
            if sp.exists():
                s = json.loads(sp.read_text())
                for k in _SUMMARY_METRICS:
                    entry[k] = s.get(k)  # 0.0 preserved: no truthiness filter
        else:
            status = c.get("status")
            counts[status if status in counts else "pending"] += 1
        results.append(entry)

    completed = [r for r in results if r.get("final_val_loss") is not None]
    best = min(completed, key=lambda r: r["final_val_loss"]) if completed else None
    return {
        "selection_strategy": m.get("selection_strategy"),
        "best_candidate_id": best["candidate_id"] if best else None,
        "counts": counts,
        "results": results,
    }


def run_study(manifest_path: str) -> Dict[str, Any]:
    """Execute pending/retry-eligible candidates sequentially.

    Reuses completed candidates, retries failed/interrupted ones in
    declaration order (retry_count increments, old artifacts preserved),
    honors max_runs / max_total_time_sec budgets, and halts on cancel.
    """
    path = Path(manifest_path)
    m = load_study(path)
    if m["status"] == "cancelled":
        raise ValueError(f"Study {m['study_id']} is cancelled; refusing to run")

    runs_dir = path.parent.parent
    _mark_stale_running_records(m, runs_dir)

    max_retries = m.get("max_retries") or 0
    max_runs = m.get("max_runs")
    budget = m.get("max_total_time_sec")
    executed = 0
    start = time.time()

    for cand in m["candidates"]:
        if m["status"] == "cancelled":
            break
        if cand["status"] == "completed" and cand.get("run_id") is not None:
            continue  # reuse, never re-execute
        if cand["status"] == "failed" and cand.get("retry_count", 0) >= max_retries:
            continue  # terminal: retries exhausted
        if max_runs is not None and executed >= max_runs:
            break
        if budget is not None and (time.time() - start) >= budget:
            break

        is_retry = cand["status"] in ("failed", "interrupted")
        if is_retry:
            cand["retry_count"] = cand.get("retry_count", 0) + 1
        cand["status"] = "running"
        _write_json_atomic(path, m)

        try:
            cfg = ExperimentConfig.from_dict(cand["config"])
            result = ExperimentRunner(
                cfg, str(runs_dir),
                parent_checkpoint=m.get("parent_checkpoint")).run()
            cand["run_id"] = result["run_id"]
            cand["status"] = "completed" if result["status"] == "COMPLETED" else "failed"
        except Exception:
            cand["status"] = "failed"
        executed += 1
        _write_json_atomic(path, m)

    if m["status"] == "cancelled":
        pass
    elif any(c["status"] == "pending" for c in m["candidates"]):
        m["status"] = "interrupted"  # budgets left work unfinished
    else:
        m["status"] = "completed"
    m["summary"] = build_study_summary(m, str(runs_dir))
    _write_json_atomic(path, m)
    return m
