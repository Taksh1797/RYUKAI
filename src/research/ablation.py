"""Mark 3.2: controlled ablation framework on the Mark 3.1 study engine.

Explicit ablation definitions with an operation allowlist, a preflight gate
that validates everything (baseline, defs, no-ops, duplicates, shared
conditions) before the manifest is written, and a fresh baseline-control
candidate. Execution, retry, cancellation and summaries reuse
sweep.run_study / build_study_summary unchanged. No auto-promotion;
comparisons stay descriptive.
"""

import copy
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from src.research.config import ExperimentConfig
from src.research.sweep import _write_json_atomic


@dataclass
class AblationDef:
    """One ablation: name, supported operation id, and its explicit params."""
    name: str
    operation: str
    description: str = ""
    params: Dict[str, Any] = field(default_factory=dict)


# Operation allowlist: each op declares its supported param keys (none today)
# and a deterministic transform on the baseline config dict.
def _op_disable_all_dropout(data: Dict[str, Any]) -> None:
    if data["model"]["dropout"] == 0.0:
        raise ValueError("no-op: baseline dropout is already 0.0")
    data["model"]["dropout"] = 0.0


def _op_halve_model_layers(data: Dict[str, Any]) -> None:
    n = data["model"]["n_layer"]
    if n < 2:
        raise ValueError(f"halve_model_layers requires n_layer >= 2, got {n}")
    data["model"]["n_layer"] = n // 2  # resolves to a concrete int; result < n for n >= 2


_OPERATIONS = {
    "disable_all_dropout": {"allowed_params": frozenset(), "transform": _op_disable_all_dropout},
    "halve_model_layers": {"allowed_params": frozenset(), "transform": _op_halve_model_layers},
}


def apply_ablation(base: ExperimentConfig, defn: AblationDef) -> ExperimentConfig:
    """Apply one ablation to a deep copy of base; never mutates base.

    Rejects unknown operations, unsupported param keys, no-ops and invalid
    results (via the ExperimentConfig.from_dict gate) with ValueError.
    """
    op = _OPERATIONS.get(defn.operation)
    if op is None:
        raise ValueError(
            f"Unsupported ablation operation {defn.operation!r}; supported: {sorted(_OPERATIONS)}")
    extra = set(defn.params) - op["allowed_params"]
    if extra:
        raise ValueError(f"Unsupported parameters for {defn.operation!r}: {sorted(extra)}")
    data = copy.deepcopy(base.to_dict())
    op["transform"](data)
    return ExperimentConfig.from_dict(data)


def ablation_fingerprint(base: ExperimentConfig, defs: List[AblationDef]) -> str:
    """SHA-256 of the canonical ablation definition (deterministic, 64 hex)."""
    payload = {
        "type": "ablation",
        "baseline_config_hash": base.config_hash(),
        "baseline_fingerprint": base.compatibility_fingerprint(),
        "seed": base.seed,
        "ablations": [
            {"name": d.name, "operation": d.operation, "params": d.params}
            for d in defs
        ],
        "sampling_algorithm": "explicit",
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _shared_conditions(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Conditions an ablation must not touch: seed, dataset, training, evaluation."""
    d = cfg.to_dict()
    return {k: d[k] for k in ("seed", "dataset", "training", "evaluation")}


def ablation_defs_from_spec(spec: Any) -> List[AblationDef]:
    """Build AblationDef list from a JSON-decoded spec; reject unknown fields."""
    if not isinstance(spec, list):
        raise ValueError("Ablation definitions must be a JSON list")
    defs: List[AblationDef] = []
    for i, item in enumerate(spec):
        if not isinstance(item, dict):
            raise ValueError(f"Ablation definition {i} must be an object")
        for f in ("name", "operation"):
            if not isinstance(item.get(f), str) or not item.get(f):
                raise ValueError(f"Ablation definition {i} field {f!r} must be a non-empty string")
        if "params" in item and not isinstance(item["params"], dict):
            raise ValueError(f"Ablation definition {i} field 'params' must be an object")
        unknown = set(item) - {"name", "description", "operation", "params"}
        if unknown:
            raise ValueError(f"Ablation definition {i} has unsupported fields: {sorted(unknown)}")
        defs.append(AblationDef(**item))
    return defs


def create_ablation_study(base: ExperimentConfig, defs: List[AblationDef],
                          runs_dir: str, max_retries: int = 0) -> Dict[str, Any]:
    """Create an ablation study manifest (type 'ablation', id 'abl_...').

    Preflight runs fully before any filesystem write: re-validate the
    baseline (round-trip gate catches in-memory mutations), reject duplicate
    names, apply and validate every def, reject duplicate candidate configs
    (including a variant equal to the baseline), and verify shared
    conditions. The manifest carries a fresh baseline control candidate
    first, then variants in declaration order with provenance.
    """
    base = ExperimentConfig.from_dict(base.to_dict())
    if not defs:
        raise ValueError("At least one ablation definition is required")
    names = [d.name for d in defs]
    if len(set(names)) != len(names):
        dups = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"Duplicate ablation names: {dups}")
    variants = [apply_ablation(base, d) for d in defs]
    hashes = [base.config_hash(), *[v.config_hash() for v in variants]]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate candidate config: an ablation must change the baseline config")
    cond = _shared_conditions(base)
    for d, v in zip(defs, variants):
        if _shared_conditions(v) != cond:
            raise ValueError(f"Ablation {d.name!r} altered shared experimental conditions")

    study_id = "abl_" + str(uuid.uuid4())[:12]
    manifest: Dict[str, Any] = {
        "study_id": study_id,
        "study_fingerprint": ablation_fingerprint(base, defs),
        "type": "ablation",
        "name": f"ablation-{base.experiment_name}",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "baseline_config_hash": base.config_hash(),
        "status": "active",
        "max_retries": max_retries,
        "max_runs": None,
        "max_total_time_sec": None,
        "candidates": [
            {"candidate_id": "cand_001", "config_hash": base.config_hash(),
             "config": base.to_dict(), "run_id": None, "status": "pending",
             "retry_count": 0, "promoted_version": None, "ablation": None},
            *[{"candidate_id": f"cand_{i + 2:03d}", "config_hash": v.config_hash(),
               "config": v.to_dict(), "run_id": None, "status": "pending",
               "retry_count": 0, "promoted_version": None,
               "ablation": {"name": d.name, "operation": d.operation}}
              for i, (d, v) in enumerate(zip(defs, variants))],
        ],
        "summary": None,
    }
    _write_json_atomic(Path(runs_dir) / "studies" / f"{study_id}.json", manifest)
    return manifest
