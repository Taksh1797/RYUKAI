"""Mark 3.4: durable, approval-gated promotion proposals.

prepare_promotion() turns a verified recommendation into a PENDING_APPROVAL
request. It reads study artifacts only (manifest, run metadata,
checkpoint), never modifies them, and never promotes: creating a proposal
must not create version state. Only the explicit approval operation
(requiring human confirmation of the exact source run and revalidation of
every material input) may promote.
"""

import hashlib
import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.research.selection import (
    recommend_best_candidate, validate_metric,
)
from src.research.version_manager import VersionManager

SCHEMA_VERSION = 1
REQ_DIR = "promotion_requests"

# Version names must stay a single path component inside versions_dir.
_UNSAFE_NAME = re.compile(r"[\\/:*?<>|]")


def _write_json_atomic(path: Path, data: dict) -> None:
    """House pattern (sweep._write_json_atomic): temp + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", dir=path.parent, delete=False, suffix=".tmp") as f:
            json.dump(data, f, indent=2)
            tmp = f.name
        os.replace(tmp, path)
    finally:
        # a failed replace (e.g. simulated crash) must not leave a partial
        # .tmp artifact behind
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)


def _validate_version_name(name: str) -> None:
    """Reject empty/invalid names and anything that could escape
    versions_dir (traversal, slashes, drive-qualified names)."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("version name must be a non-empty string")
    if name in (".", ".."):
        raise ValueError(f"Unsafe version name {name!r}: path component")
    if _UNSAFE_NAME.search(name):
        raise ValueError(f"Unsafe version name {name!r}: must be a single "
                         "path-safe component (no \\/:*?<>| or drives)")


def _validate_checkpoint(run_dir: Path, run_id: str) -> str:
    """Return the checkpoint's SHA-256 after verifying it is loadable with
    the same integrity checks VersionManager.promote() applies.
    Missing or unloadable checkpoints are hard failures."""
    ckpt = run_dir / "checkpoint.pt"
    if not ckpt.exists():
        raise ValueError(f"Checkpoint missing for run {run_id!r}: {ckpt}")
    try:
        import torch
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
    except Exception as e:
        raise ValueError(
            f"Checkpoint for run {run_id!r} is not a loadable checkpoint "
            f"({type(e).__name__}: {e})")
    if (not isinstance(state, dict) or "model_state_dict" not in state
            or ("optimizer" not in state and "optimizer_state_dict" not in state)):
        raise ValueError(
            f"Checkpoint for run {run_id!r} lacks model_state_dict / "
            "optimizer state")
    return hashlib.sha256(ckpt.read_bytes()).hexdigest()


KNOWN_STATES = ("PENDING_APPROVAL", "PROMOTION_IN_PROGRESS", "PROMOTED")


def _validate_approval_id(approval_id: str) -> None:
    """Reject empty, traversal or separator-bearing approval IDs."""
    if not isinstance(approval_id, str) or not approval_id.strip():
        raise ValueError(
            f"Unsafe approval ID {approval_id!r}: must be a single "
            "non-empty path component")
    if approval_id in (".", ".."):
        raise ValueError(
            f"Unsafe approval ID {approval_id!r}: not a single path "
            "component")
    if _UNSAFE_NAME.search(approval_id):
        raise ValueError(
            f"Unsafe approval ID {approval_id!r}: must be a single "
            "path-safe component (no \\/:*?<>| or drive specifiers)")


def request_path(runs_dir, approval_id: str) -> Path:
    _validate_approval_id(approval_id)
    return Path(runs_dir) / REQ_DIR / f"{approval_id}.json"


def load_request(runs_dir, approval_id: str) -> dict:
    """Load a durable request, failing closed on anything malformed or
    incompatible: missing, corrupt JSON, unknown schema version or an
    unknown state are rejected, never treated as pending. Filesystem read
    failures are caught and reported as controlled ValueErrors."""
    p = request_path(runs_dir, approval_id)
    if not p.exists():
        raise ValueError(f"Promotion request {approval_id!r} not found "
                         f"under {p.parent}")
    try:
        data = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"Promotion request {approval_id!r} is corrupt: {e}")
    except OSError as e:
        raise ValueError(
            f"Promotion request {approval_id!r} is unreadable: {e}")
    if not isinstance(data, dict):
        raise ValueError(
            f"Promotion request {approval_id!r} is invalid: its JSON root "
            "is not a dict")
    schema = data.get("schema_version")
    if schema != SCHEMA_VERSION:
        raise ValueError(
            f"Promotion request {approval_id!r} has unknown schema_version "
            f"{schema!r}; refusing to treat it as pending")
    if data.get("approval_id") != approval_id:
        raise ValueError(
            f"Promotion request file {p.name} does not identify itself as "
            f"{approval_id!r}")
    state = data.get("state")
    if state not in KNOWN_STATES:
        raise ValueError(
            f"Promotion request {approval_id!r} has unknown state "
            f"{state!r}; refusing to treat it as pending")
    return data


def inspect_promotion(runs_dir, approval_id: str, versions_dir=None) -> dict:
    """Read-only inspection of a proposal (spec 6).

    Reports the request's recorded facts, whether it has promoted (never:
    only the approval operation promotes), and the precise issues that make
    it stale, corrupt or inconsistent - e.g. the source checkpoint bytes
    changed, or the current recommendation no longer selects the recorded
    candidate. Reads only; writes nothing, creates no version state.
    """
    req = load_request(runs_dir, approval_id)
    issues: list = []
    detail: dict = {}
    runs = Path(runs_dir)

    run_dir = runs / req["run_id"]
    ckpt = run_dir / "checkpoint.pt"
    if not ckpt.exists():
        issues.append("CHECKPOINT_MISSING")
    else:
        sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        if sha != req.get("checkpoint_sha256"):
            issues.append("CHECKPOINT_SHA_MISMATCH")
            detail["CHECKPOINT_SHA_MISMATCH"] = \
                f"recorded {req.get('checkpoint_sha256')}, now {sha}"

    manifest_path = runs / "studies" / f"{req['study_id']}.json"
    if req["state"] == "PENDING_APPROVAL" and not manifest_path.exists():
        issues.append("STUDY_MANIFEST_MISSING")
        detail["STUDY_MANIFEST_MISSING"] = str(manifest_path)
    if manifest_path.exists() and req["state"] == "PENDING_APPROVAL":
        try:
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("study_fingerprint") != \
                    req.get("study_fingerprint"):
                issues.append("STUDY_FINGERPRINT_CHANGED")
                detail["STUDY_FINGERPRINT_CHANGED"] = \
                    f"recorded {req.get('study_fingerprint')}, now " \
                    f"{manifest.get('study_fingerprint')}"
            if manifest.get("status") != "completed":
                issues.append("STUDY_NOT_COMPLETED")
            else:
                sel = recommend_best_candidate(str(manifest_path),
                                                req["metric"])
                if sel["recommended_candidate_id"] != req["candidate_id"]:
                    issues.append("RECOMMENDATION_CHANGED")
                    detail["RECOMMENDATION_CHANGED"] = \
                        f"recorded {req['candidate_id']}, now " \
                        f"{sel['recommended_candidate_id']}"
        except json.JSONDecodeError:
            issues.append("STUDY_MANIFEST_CORRUPT")
        except ValueError as e:
            # e.g. run dir or metadata gone: report, do not promote
            issues.append("REVALIDATION_FAILED")
            detail["REVALIDATION_FAILED"] = str(e)

    return {
        "request": req,
        "state": req["state"],
        "promoted": req["state"] == "PROMOTED",
        "issues": issues,
        "issues_detail": detail,
    }


def _canonical_recommendation(sel):
    """Deterministic snapshot of the recommendation. Approval recomputes
    this and byte-compares its SHA-256 against the stored fingerprint, so
    a material change (metric value, ranking, eligibility) is rejected
    even when the same candidate stays the winner."""
    return {
        "study_id": sel["study_id"],
        "study_fingerprint": sel["study_fingerprint"],
        "metric": sel["metric"],
        "ranked_candidates": sel["ranked_candidates"],
        "ineligible_candidates": sel["ineligible_candidates"],
        "recommended_candidate_id": sel["recommended_candidate_id"],
        "recommended_run_id": sel["recommended_run_id"],
        "recommended_metric_value": sel["recommended_metric_value"],
        "evidence_status": sel["evidence_status"],
        "limitations": sel["limitations"],
    }


def prepare_promotion(runs_dir, study_id: str, candidate_id: str, metric: str,
                      version_name: str, versions_dir=None, tags=None,
                      notes: str = "") -> dict:
    """Create a PENDING_APPROVAL promotion proposal from a verified
    recommendation.

    Fails closed: unknown/incomplete study, candidate not in the study, no
    current recommendation, candidate that is not the current
    recommendation, missing/inconsistent run linkage, missing or invalid
    checkpoint, unsafe or already-registered version name. Never calls
    promote(), never touches the study manifest, run metadata or the
    source checkpoint, and never creates version state.
    """
    runs = Path(runs_dir)
    mspec = validate_metric(metric)
    manifest_path = runs / "studies" / f"{study_id}.json"
    if not manifest_path.exists():
        raise ValueError(
            f"Study {study_id!r} not found under {manifest_path.parent}")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"Study manifest for {study_id!r} is corrupt: {e}")
    status = manifest.get("status")
    if status != "completed":
        raise ValueError(
            f"Study {study_id!r} is {status!r}, not completed; a proposal "
            "requires a completed study")
    cands = manifest.get("candidates", [])
    cand = next((c for c in cands if c.get("candidate_id") == candidate_id),
                None)
    if cand is None:
        raise ValueError(
            f"Candidate {candidate_id!r} is not in study {study_id!r}")

    sel = recommend_best_candidate(str(manifest_path), metric)
    if sel["recommended_candidate_id"] is None:
        why = ("; ".join(f"{c['candidate_id']}: {', '.join(c['reasons'])}"
                         for c in sel["ineligible_candidates"])
               or "the study has no candidates")
        raise ValueError(
            f"No recommendation available for {study_id!r} by {metric!r}: "
            f"{why}")
    if sel["recommended_candidate_id"] != candidate_id:
        raise ValueError(
            f"Candidate {candidate_id!r} is not the current recommendation; "
            f"{metric!r} currently recommends "
            f"{sel['recommended_candidate_id']!r}. Propose that candidate "
            "instead.")

    run_id = cand.get("run_id")
    if run_id is None:
        raise ValueError(
            f"Candidate {candidate_id!r} has no run linkage")
    run_dir = runs / run_id
    if not run_dir.is_dir():
        raise ValueError(
            f"Run directory for {candidate_id!r} is missing: {run_dir}")
    try:
        meta = json.loads((run_dir / "metadata.json").read_text())
    except (json.JSONDecodeError, OSError) as e:
        raise ValueError(f"Run metadata for {run_id!r} unreadable: {e}")
    if meta.get("run_id") != run_id:
        raise ValueError(
            f"Run metadata for {run_id!r} does not identify itself as "
            f"{run_id!r}; refusing to record the proposal")
    if meta.get("config_hash") != cand.get("config_hash"):
        raise ValueError(
            f"Config hash mismatch between manifest candidate "
            f"{candidate_id!r} and run {run_id!r}")
    if meta.get("status") != "COMPLETED" or cand.get("status") != "completed":
        raise ValueError(
            f"Run {run_id!r} / candidate {candidate_id!r} is not completed")

    ckpt_sha = _validate_checkpoint(run_dir, run_id)
    _validate_version_name(version_name)
    if versions_dir is not None:
        idx = Path(versions_dir) / "versions_index.json"
        if idx.exists():
            try:
                vidx = json.loads(idx.read_text())
            except json.JSONDecodeError:
                raise ValueError(
                    f"Versions index {idx} is corrupt; the name-uniqueness "
                    "check cannot be verified. Inspect it manually before "
                    "proposing.")
            if version_name in vidx.get("versions", {}):
                raise ValueError(
                    f"Version name {version_name!r} is already registered "
                    "in the version index")

    snapshot = _canonical_recommendation(sel)
    approval_id = "appr_" + uuid.uuid4().hex
    req_path = runs / REQ_DIR / f"{approval_id}.json"
    while req_path.exists():
        approval_id = "appr_" + uuid.uuid4().hex
        req_path = runs / REQ_DIR / f"{approval_id}.json"

    request = {
        "schema_version": SCHEMA_VERSION,
        "approval_id": approval_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "state": "PENDING_APPROVAL",
        "study_id": study_id,
        "study_fingerprint": sel["study_fingerprint"],
        "candidate_id": candidate_id,
        "run_id": run_id,
        "config_hash": cand.get("config_hash"),
        "metric": metric,
        "metric_direction": mspec["direction"],
        "recommended_metric_value": sel["recommended_metric_value"],
        "evidence_status": sel["evidence_status"],
        "recommendation": snapshot,
        "recommendation_fingerprint": hashlib.sha256(
            json.dumps(snapshot, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "version_name": version_name,
        "tags": list(tags or []),
        "notes": notes,
        "checkpoint_sha256": ckpt_sha,
        "approved_at": None,
        "version_id": None,
        "promotion_result": None,
        "attempts": [],
    }
    _write_json_atomic(req_path, request)
    return request


def approve_promotion(runs_dir, approval_id: str, confirm_run_id: str,
                      versions_dir: str = "experiments/versions") -> dict:
    """Explicitly approve a promotion proposal and promote (spec 7-10).

    The call itself is the authorization: nothing here infers approval from
    a report, recommendation, re-study or evaluation result. A PENDING
    proposal is revalidated against every material input and only then
    promoted with manual origin and full provenance.

    Crash recovery (spec 10): the approval ID is the durable correlation
    key inside the version record. A PROMOTION_IN_PROGRESS request is
    reconciled against the committed version index - an exact match is
    recorded as PROMOTED without re-promoting; an orphaned partial version
    directory is reported, never overwritten; and when nothing was
    committed the fresh promotion path revalidates and retries.

    A failed promotion attempt records an honest entry in `attempts` and
    restores PENDING_APPROVAL; it never leaves a falsely registered
    version behind.
    """
    req = load_request(runs_dir, approval_id)
    rp = request_path(runs_dir, approval_id)
    now = lambda: datetime.now(timezone.utc).isoformat()

    # The confirm run is validated before ANY state handling: an incorrect
    # confirmation must never silently reconcile an in-progress request or
    # re-return a PROMOTED proposal.
    if confirm_run_id != req["run_id"]:
        raise ValueError(
            f"Confirmation run {confirm_run_id!r} does not match the "
            "proposed run; the confirm run ID must equal the proposal's "
            f"run ID ({req['run_id']!r})")

    state = req["state"]

    if state == "PROMOTED":
        # idempotent: approving again never duplicates or re-promotes
        return {
            "state": "PROMOTED",
            "version_id": req["version_id"],
            "approved_at": req["approved_at"],
            "promotion_result": req["promotion_result"],
        }

    if state == "PROMOTION_IN_PROGRESS":
        vm = VersionManager(versions_dir)
        committed = next((v for v in vm.list_versions()
                          if v.approval_id == approval_id), None)
        if committed is not None:
            # Full-field agreement: every material field must match the
            # proposal. A version sharing the approval ID but disagreeing on
            # any material field is an integrity conflict - reject it and
            # leave the request IN_PROGRESS with the version preserved.
            agreed = (
                committed.version_id == req["version_name"]
                and committed.run_id == req["run_id"]
                and committed.study_id == req["study_id"]
                and committed.candidate_id == req["candidate_id"]
                and committed.metric == req["metric"]
                and committed.metric_value == req["recommended_metric_value"]
                and committed.checkpoint_sha256 == req.get("checkpoint_sha256")
                and committed.promoted_by == "manual"
            )
            if not agreed:
                raise ValueError(
                    f"Integrity conflict: committed version "
                    f"{committed.version_id!r} under approval {approval_id!r} "
                    "disagrees with the proposal on a material field; the "
                    "request was left PROMOTION_IN_PROGRESS and the version "
                    "was preserved for manual inspection")
            # exact match: reconcile to PROMOTED, never re-promote
            req["state"] = "PROMOTED"
            req["approved_at"] = req.get("approved_at") or now()
            req["version_id"] = committed.version_id
            req["promotion_result"] = {
                "version_id": committed.version_id,
                "target_path": committed.target_path,
            }
            _write_json_atomic(rp, req)
            return {
                "state": "PROMOTED",
                "version_id": committed.version_id,
                "approved_at": req["approved_at"],
                "promotion_result": req["promotion_result"],
            }
        partial = Path(versions_dir) / req["version_name"]
        if partial.exists():
            raise ValueError(
                f"Orphaned or partial version directory "
                f"{req['version_name']!r} exists without an index entry; "
                "not overwriting it. Inspect it for safe recovery.")
        # nothing was committed: fall through to a fresh promotion

    runs = Path(runs_dir)
    # Ordered revalidation (spec 8); the first material change rejects.
    manifest_path = runs / "studies" / f"{req['study_id']}.json"
    if not manifest_path.exists():
        raise ValueError(
            f"Study manifest for {req['study_id']!r} no longer exists; "
            "create a new proposal")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        raise ValueError(f"Study manifest for {req['study_id']!r} is unreadable: {e}")
    if manifest.get("study_fingerprint") != req["study_fingerprint"]:
        raise ValueError(
            f"Study fingerprint changed after proposal creation; create a "
            "new proposal")
    cand = next((c for c in manifest.get("candidates", [])
                 if c.get("candidate_id") == req["candidate_id"]), None)
    if cand is None:
        raise ValueError(
            f"Candidate {req['candidate_id']!r} is no longer in study "
            f"{req['study_id']!r}; create a new proposal")
    if cand.get("run_id") != req["run_id"]:
        raise ValueError(
            f"Candidate {req['candidate_id']!r} now points to run "
            f"{cand.get('run_id')!r}, not the proposed run "
            f"{req['run_id']!r}; create a new proposal")
    if cand.get("config_hash") != req["config_hash"]:
        raise ValueError(
            f"Config hash for candidate {req['candidate_id']!r} changed "
            "after proposal creation; create a new proposal")
    try:
        meta = json.loads((runs / req["run_id"] / "metadata.json").read_text())
    except (json.JSONDecodeError, OSError) as e:
        raise ValueError(f"Run metadata for {req['run_id']!r} is unreadable: {e}")
    if meta.get("status") != "COMPLETED":
        raise ValueError(
            f"Run {req['run_id']!r} is no longer completed (status "
            f"{meta.get('status')!r}); create a new proposal")
    sel = recommend_best_candidate(str(manifest_path), req["metric"])
    if sel["recommended_candidate_id"] is None:
        raise ValueError(
            f"No recommendation available for {req['metric']!r}; create a "
            "new proposal")
    fp = hashlib.sha256(
        json.dumps(_canonical_recommendation(sel), sort_keys=True)
        .encode("utf-8")).hexdigest()
    if fp != req.get("recommendation_fingerprint"):
        raise ValueError(
            f"Current recommendation changed after proposal creation: "
            f"the recommendation snapshot for {req['metric']!r} no longer "
            f"matches the approved proposal (candidate "
            f"{sel['recommended_candidate_id']!r} vs "
            f"{req['candidate_id']!r}); create a new proposal")
    sha = _validate_checkpoint(runs / req["run_id"], req["run_id"])
    if sha != req.get("checkpoint_sha256"):
        raise ValueError(
            f"Checkpoint SHA-256 changed after proposal creation; create "
            "a new proposal")
    _validate_version_name(req["version_name"])

    # Persist IN_PROGRESS before the promotion (crash point: index commit
    # without the PROMOTED write is recoverable via the approval ID).
    req["state"] = "PROMOTION_IN_PROGRESS"
    _write_json_atomic(rp, req)
    try:
        vm = VersionManager(versions_dir)
        record = vm.promote(
            runs / req["run_id"],
            version_name=req["version_name"],
            promoted_by="manual",
            tags=req["tags"],
            notes=req["notes"],
            approval_id=approval_id,
            study_id=req["study_id"],
            candidate_id=req["candidate_id"],
            metric=req["metric"],
            metric_value=req["recommended_metric_value"],
            checkpoint_sha256=req["checkpoint_sha256"],
        )
    except Exception as e:
        # honest failure record; the request returns to PENDING_APPROVAL
        req["state"] = "PENDING_APPROVAL"
        req["attempts"].append({
            "at": now(),
            "note": f"promotion attempt failed: {type(e).__name__}: {e}",
        })
        _write_json_atomic(rp, req)
        raise

    req["state"] = "PROMOTED"
    req["approved_at"] = now()
    req["version_id"] = record.version_id
    req["promotion_result"] = {
        "version_id": record.version_id,
        "target_path": record.target_path,
    }
    _write_json_atomic(rp, req)
    return {
        "state": "PROMOTED",
        "version_id": record.version_id,
        "approved_at": req["approved_at"],
        "promotion_result": req["promotion_result"],
    }
