"""Mark 4.1: bounded recursive self-improvement (RSI) session engine
with weight-level carry-forward.

Orchestrates existing Mark 3.1 sweep execution and Mark 3.3 selection
into a bounded loop: each iteration runs a sweep study against the
current baseline, selects the best candidate by a registered metric, and
carries the winner's *model weights* forward — iteration i+1's
candidates initialize from the previous winner's checkpoint
(<runs_dir>/<winner_run_id>/checkpoint.pt). An optional session
baseline_checkpoint seeds iteration 1 instead of random init.

Weight carry-forward is strict: a missing, corrupt or
architecture-incompatible parent fails the candidate — no silent random-
init fallback. Each candidate's metadata records 'initialized_from'
(parent path + sha256 of the loaded weights) and winner records carry
the lineage (parent_run_id, parent_checkpoint,
parent_checkpoint_sha256, checkpoint_sha256). The optimizer is NOT
resumed: every candidate is a fresh run from the parent's weights under
its own config (documented choice: new-run-from-weights, not Mark 3.6
resume semantics).

Bounded and safe by construction:
- max_candidates and max_runs are SESSION-WIDE maximums: each
  iteration's study receives only the remaining budget, derived from
  the persisted manifests of every study the session has started, and
  they stay cumulative across recoveries; once a global limit is
  exhausted the session stops cleanly with status
  "stopped_budget_exhausted" without creating another study.
- max_total_time_sec is a BEST-EFFORT, INVOCATION-SCOPED budget: the
  elapsed charge is measured from the start of the current
  run_rsi_session call only, and the sweep's own check is soft
  (pre-candidate). After a crash/recovery the clock restarts and the
  previous invocation's wall time is NOT charged. This is a documented
  limitation, not a bug to paper over: no durable timestamps can
  reliably reconstruct session elapsed time (study created_at is
  second-granularity with no study end-time, per-run total_time_sec
  exists only for completed runs, pending/crashed candidates keep no
  time record, and the session file has no start timestamp), so
  charging invented values would be less honest than this limit.
- No automatic promotion: the engine writes only its own session file
  under <runs_dir>/rsi/. Promotion stays with the Mark 3.4
  promotion-propose / approval workflow.
- Mark 3.6 resume_from_checkpoint is deliberately not the carry-forward
  mechanism: it restores optimizer/step state (resume semantics) and its
  metadata omits the comparison fields Mark 3.3 selection requires.
  4.1 runs each candidate fresh from the parent's weights instead.
- Interrupts are safe: state is persisted atomically after every
  change; re-running run_rsi_session on a crashed session reuses
  completed (winner-holding) iterations and starts fresh studies for
  unwon iterations.
- Checkpoint integrity gates (Mark 4.1 audit): a winner is only
  recorded when its checkpoint exists, passes the real validator
  (load_checkpoint_state) against its own config, and yields a
  non-empty SHA-256 digest; a session about to train iteration i from
  iteration i-1's winner re-verifies that checkpoint against the config
  the new candidates will use AND against the digest recorded when the
  winner was saved. Either gate failing stops the session terminally
  with status "stopped_unverified_checkpoint" (no new study created,
  previous winner and best retained) — an unverified or missing
  checkpoint is never carried forward.
- Bootstrap vs proven improvement: a winner's beats_previous is True
  for the very first winner merely because there was no prior session
  best; that record is additionally flagged is_bootstrap=True, while
  later winners (compared against the running best) are is_bootstrap=
  False.
"""

import hashlib
import json
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.research.config import ExperimentConfig
from src.research.checkpoint import load_checkpoint_state, CheckpointError
from src.research.sweep import (
    SweepDefinition, SweepParam, create_study, run_study, load_study,
)
from src.research.selection import recommend_best_candidate, validate_metric


@dataclass
class RSISpec:
    """Declarative input for a bounded RSI session."""
    name: str
    baseline: ExperimentConfig
    params: List[SweepParam]
    metric: str = "final_val_loss"
    max_iterations: int = 1
    max_candidates: Optional[int] = None
    max_runs: Optional[int] = None
    max_total_time_sec: Optional[float] = None
    tiebreaker: Optional[str] = None
    seed: Optional[int] = None
    baseline_checkpoint: Optional[str] = None


def _write_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False, suffix=".tmp") as f:
        json.dump(data, f, indent=2)
        tmp = f.name
    os.replace(tmp, path)


def create_session(spec: RSISpec, runs_dir: str) -> Dict[str, Any]:
    """Create and persist a new RSI session. No study or run is created."""
    validate_metric(spec.metric)
    if spec.tiebreaker is not None:
        validate_metric(spec.tiebreaker)
    session = {
        "session_id": "rsi_" + uuid.uuid4().hex[:12],
        "status": "active",
        "name": spec.name,
        "metric": spec.metric,
        "max_iterations": spec.max_iterations,
        "max_candidates": spec.max_candidates,
        "max_runs": spec.max_runs,
        "max_total_time_sec": spec.max_total_time_sec,
        "tiebreaker": spec.tiebreaker,
        "seed": spec.seed,
        "baseline_checkpoint": spec.baseline_checkpoint,
        "params": [asdict(p) for p in spec.params],
        "original_baseline_config_hash": spec.baseline.config_hash(),
        "original_baseline_config": spec.baseline.to_dict(),
        "best": None,
        "iterations": [],
    }
    _write_json_atomic(Path(runs_dir) / "rsi" / f'{session["session_id"]}.json',
                       session)
    return session


def _persist(session_path: str, session: Dict[str, Any]) -> None:
    _write_json_atomic(Path(session_path), session)


def _file_sha256(path: Path) -> Optional[str]:
    """SHA-256 of a file's bytes (checkpoint lineage fields); None if the
    file does not exist (e.g. a runner that produced no checkpoint)."""
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _beats(new: float, old: Optional[float], direction: str) -> bool:
    """Strict improvement per metric direction (ties never count)."""
    if old is None:
        return True
    return new > old if direction == "maximize" else new < old


def _current_baseline_config(session: Dict[str, Any]) -> Dict[str, Any]:
    """Last winner's config, else the original baseline (never mutated)."""
    for rec in reversed(session["iterations"]):
        if rec.get("winner"):
            return rec["winner"]["config"]
    return session["original_baseline_config"]


def _session_usage(session: Dict[str, Any], runs_dir: Path) -> tuple:
    """Cumulative session usage derived from the persisted manifests of every
    study this session has started: (candidates_started, run_attempts).

    A candidate counts as started once its status leaves "pending"; a
    run attempt is one execution per started candidate (RSI studies use
    max_retries=0, so attempts = started + retries recorded).
    """
    ids = set(session.get("study_ids", []))
    for rec in session.get("iterations", []):
        if rec.get("study_id"):
            ids.add(rec["study_id"])
    started = attempts = 0
    for sid in sorted(ids):
        p = runs_dir / "studies" / f"{sid}.json"
        if not p.exists():
            continue
        for c in json.loads(p.read_text(encoding="utf-8"))["candidates"]:
            if c["status"] != "pending":
                started += 1
                attempts += c.get("retry_count", 0) + 1
    return started, attempts


def _checkpoint_intact(path: str, expected_model_config,
                       recorded_sha: Optional[str] = None) -> bool:
    """Invariant 2 gate: the checkpoint exists, passes the real validator
    (corrupt/arch-mismatched parents are rejected), has a non-empty
    SHA-256 digest, and — when a digest was already recorded for it — the
    digest still matches the bytes on disk. Never returns True for a
    missing or unverifiable checkpoint."""
    p = Path(path)
    if not p.exists():
        return False
    try:
        load_checkpoint_state(str(p),
                              expected_model_config=expected_model_config)
    except CheckpointError:
        return False
    actual = _file_sha256(p)
    if not actual:
        return False
    if recorded_sha is not None and actual != recorded_sha:
        return False
    return True


def run_rsi_session(session_path: str) -> Dict[str, Any]:
    """Run or resume an RSI session to a terminal status; returns it.

    Iterations that already recorded a winner are reused (their study is
    never recreated); iterations without a winner start a fresh study on
    re-run. The session's max_candidates / max_runs / max_total_time_sec
    are session-wide maximums: each iteration's study receives only the
    remaining budget, computed from the persisted manifests of all
    studies the session has started. Once any global limit is exhausted
    the session stops with status "stopped_budget_exhausted" without
    creating another study. The time limit is best-effort and
    invocation-scoped: elapsed time is measured from this call's start
    only, and on recovery the clock restarts, so the previous
    invocation's wall time is not charged against the cap; candidate and
    run limits remain cumulative across resumes.

    An exception from the study executor leaves the persisted state
    intact (status "interrupted") and the session is resumable. A
    recommended winner whose checkpoint fails the integrity gate, or a
    session about to carry an unverified winner checkpoint forward as
    the next iteration's parent, stops terminally with status
    "stopped_unverified_checkpoint".
    """
    session = json.loads(Path(session_path).read_text(encoding="utf-8"))
    runs_dir = Path(session_path).parent.parent
    metric = session["metric"]
    direction = validate_metric(metric)["direction"]
    iterations = session["iterations"]
    call_start = time.time()

    for i in range(1, session["max_iterations"] + 1):
        # completed iteration: reuse its recorded study, skip execution
        if i <= len(iterations) and iterations[i - 1].get("winner"):
            continue

        # session-wide remainder: no new candidate/run may start once a
        # global limit is exhausted
        used_cands, used_runs = _session_usage(session, runs_dir)
        cap_cands = session.get("max_candidates")
        cap_runs = session.get("max_runs")
        cap_time = session.get("max_total_time_sec")
        rem_cands = None if cap_cands is None else cap_cands - used_cands
        rem_runs = None if cap_runs is None else cap_runs - used_runs
        rem_time = None if cap_time is None else cap_time - (time.time() - call_start)
        if (rem_cands is not None and rem_cands <= 0) \
                or (rem_runs is not None and rem_runs <= 0) \
                or (rem_time is not None and rem_time <= 0):
            session["status"] = "stopped_budget_exhausted"
            _persist(session_path, session)
            return session

        # Mark 4.1 weight carry-forward: iteration i's candidates
        # initialize from iteration i-1's winner checkpoint; iteration 1
        # uses the optional session baseline (None = plain 4.0 behavior).
        # A new study at iteration i is only ever created when iteration
        # i-1 holds a winner, so the parent path below always exists.
        if i >= 2:
            parent = str(runs_dir / iterations[i - 2]["winner"]["run_id"]
                         / "checkpoint.pt")
        else:
            parent = session.get("baseline_checkpoint")

        # Invariant 2 gate (parent side): never designate the next
        # iteration's parent without re-verifying its checkpoint — it must
        # exist, pass the validator against the config the candidates will
        # use, and still match the SHA-256 digest recorded when the winner
        # was saved (legacy winners without a recorded digest pass as long
        # as the checkpoint is intact). An unverified stop is terminal: the
        # previous winner and best are retained, no new study is created.
        if i >= 2:
            winner = iterations[i - 2]["winner"]
            if not _checkpoint_intact(
                    parent,
                    ExperimentConfig.from_dict(
                        _current_baseline_config(session)).model,
                    winner.get("checkpoint_sha256")):
                session["status"] = "stopped_unverified_checkpoint"
                _persist(session_path, session)
                return session

        manifest = create_study(
            SweepDefinition(
                name=session["name"],
                baseline=ExperimentConfig.from_dict(
                    _current_baseline_config(session)),
                params=[SweepParam(**p) for p in session["params"]],
                seed=session.get("seed"),
                max_candidates=rem_cands,
                max_runs=rem_runs,
                max_total_time_sec=rem_time,
                parent_checkpoint=parent,
            ),
            str(runs_dir))
        # persist the study link before executing it so a crash between
        # create and execute still counts this study against the budget
        session.setdefault("study_ids", []).append(manifest["study_id"])
        _persist(session_path, session)
        manifest_path = str(runs_dir / "studies"
                            / f'{manifest["study_id"]}.json')

        try:
            run_study(manifest_path)
        except Exception:
            # Safe interruption: no mutation of this iteration's record,
            # state persists as resumable.
            session["status"] = "interrupted"
            _persist(session_path, session)
            return session

        study = load_study(manifest_path)
        rec = recommend_best_candidate(
            manifest_path, metric, session.get("tiebreaker"))
        winner_id = rec.get("recommended_candidate_id")

        record = {"study_id": study["study_id"], "winner": None}
        winner_ckpt = (runs_dir / rec["recommended_run_id"] / "checkpoint.pt"
                       if winner_id is not None
                       and rec.get("recommended_run_id") else None)
        # Invariant 2 gate (winner side): a winner is only ever recorded
        # — and carried forward as a parent — when its checkpoint exists,
        # passes the validator against its own config, and yields a
        # non-empty SHA-256 digest. A recommended candidate whose run
        # produced no valid checkpoint is treated as unrecordable.
        winner_ok = (winner_ckpt is not None and _checkpoint_intact(
            str(winner_ckpt),
            ExperimentConfig.from_dict(
                next(c for c in study["candidates"]
                     if c["candidate_id"] == winner_id)["config"]).model))
        if winner_ok:
            wcand = next(c for c in study["candidates"]
                         if c["candidate_id"] == winner_id)
            value = rec["recommended_metric_value"]
            old_best = session["best"]
            beats = _beats(value,
                           old_best["metric_value"]
                           if old_best else None,
                           direction)
            record["winner"] = {
                "candidate_id": winner_id,
                "config_hash": wcand["config_hash"],
                "metric_value": value,
                "run_id": rec["recommended_run_id"],
                "beats_previous": beats,
                "is_bootstrap": old_best is None,
                "config": wcand["config"],
                "parent_run_id": (iterations[i - 2]["winner"]["run_id"]
                                  if i >= 2 else None),
                "parent_checkpoint": parent,
                "parent_checkpoint_sha256": _file_sha256(parent)
                if parent else None,
                "checkpoint_sha256": _file_sha256(winner_ckpt),
            }
            if beats:
                session["best"] = {
                    "iteration": i,
                    "study_id": study["study_id"],
                    "candidate_id": winner_id,
                    "run_id": rec["recommended_run_id"],
                    "config_hash": wcand["config_hash"],
                    "metric_value": value,
                    "promoted_version": None,
                    "checkpoint_sha256": record["winner"]["checkpoint_sha256"],
                }

        if i <= len(iterations):
            iterations[i - 1] = record
        else:
            iterations.append(record)

        if record["winner"] is None:
            session["status"] = ("stopped_unverified_checkpoint"
                                 if winner_id is not None
                                 else "stopped_no_recommendation")
            _persist(session_path, session)
            return session
        if not record["winner"]["beats_previous"]:
            session["status"] = "stopped_no_improvement"
            _persist(session_path, session)
            return session

    session["status"] = "completed"
    _persist(session_path, session)
    return session
