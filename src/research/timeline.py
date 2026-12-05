"""Mark 3.5: per-study experiment timeline (read-only reconstruction).

Rebuilds a chronological event history from durable artifacts only:
study manifest, run metadata, generated reports, promotion requests
(and their attempts), and version records. Nothing is invented: an
event exists only if a persisted record supports it, and an event with
an unknown timestamp is reported as unknown rather than guessed.
This module never writes or mutates any record.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

_MAX_TS = datetime.max.replace(tzinfo=timezone.utc)
_TS = Union[int, float, str, None]


def _normalize_ts(value: _TS, known_utc: bool = False,
                  warnings: Optional[List[str]] = None,
                  context: str = "") -> Optional[datetime]:
    """Normalize a persisted timestamp to an aware datetime, or None.

    Known conventions:
    - float/int Unix epoch seconds (run metadata, version records)
    - aware ISO-8601 (promotion requests, reports: datetime.now(utc).isoformat())
    - naive ISO-8601 written via time.gmtime() (study manifest created_at):
      UTC is the known convention, so it is labeled UTC
    A naive timestamp from a source with no known convention is
    ambiguous: it becomes unknown (None) with a warning, never a guess.
    """
    warn = warnings.append if warnings is not None else (lambda _msg: None)
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            warn(f"Invalid timestamp {value!r} in {context}; treated as unknown")
            return None
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value)
        except ValueError:
            warn(f"Unparseable timestamp {value!r} in {context}; treated as unknown")
            return None
        if dt.tzinfo is None:
            if known_utc:
                return dt.replace(tzinfo=timezone.utc)
            warn(f"Ambiguous naive timestamp {value!r} in {context}; "
                 "timezone is not recorded, treated as unknown")
            return None
        return dt
    warn(f"Unexpected timestamp {value!r} in {context}; treated as unknown")
    return None


def _add(events: List[Tuple[Optional[datetime], Dict[str, Any]]],
         warnings: List[str], kind: str, ts: _TS, study_id: str,
         run_id: Optional[str], candidate_id: Optional[str],
         description: str, source: str, known_utc: bool = False,
         context: str = "") -> None:
    """Append one event with its normalized timestamp (None = unknown)."""
    dt = _normalize_ts(ts, known_utc=known_utc, warnings=warnings,
                       context=context)
    events.append((dt, {
        "event": kind,
        "timestamp": dt.isoformat() if dt is not None else None,
        "study_id": study_id,
        "run_id": run_id,
        "candidate_id": candidate_id,
        "description": description,
        "source": source,
    }))


def _load_json(path: Path, warnings: List[str], kind: str) -> Optional[Any]:
    """Parse a JSON artifact; corrupt files warn and are skipped."""
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        warnings.append(f"Corrupt {kind} {path.name}: {e}")
        return None
    if not isinstance(data, dict):
        warnings.append(f"Corrupt {kind} {path.name}: not a JSON object")
        return None
    return data


def build_study_timeline(runs_dir: str, versions_dir: str,
                         study_id: str) -> Dict[str, Any]:
    """Read-only reconstruction of a study's chronological event history.

    Returns {"study_id", "events", "warnings"} where each event carries
    event/timestamp (UTC ISO or None), study_id, run_id, candidate_id,
    description and a source reference. Events sort chronologically
    with a stable tie-break; unknown timestamps sort last.
    """
    sid = study_id[:-5] if study_id.endswith(".json") else study_id
    warnings: List[str] = []
    events: List[Tuple[Optional[datetime], Dict[str, Any]]] = []

    man_path = Path(runs_dir) / "studies" / f"{sid}.json"
    if not man_path.exists():
        raise ValueError(f"Study manifest not found: {man_path}")
    manifest = _load_json(man_path, warnings, "study manifest")
    if manifest is None:
        raise ValueError(f"Study manifest is corrupt: {man_path}")
    if manifest.get("study_id") != sid:
        raise ValueError(f"Study manifest {man_path.name} does not describe "
                         f"study {sid!r}")

    # study_created (manifest created_at is written via time.gmtime() -> UTC)
    _add(events, warnings, "study_created", manifest.get("created_at"),
         sid, None, None, f"study {sid} created",
         f"studies/{man_path.name}", known_utc=True,
         context=f"study manifest {man_path.name} (created_at)")

    # run outcome events: only runs this study's candidates point at, and
    # only when a durable end_time record exists (no invented run events)
    candidates = manifest.get("candidates") or []
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        rid = cand.get("run_id")
        if not rid:
            continue
        mp = Path(runs_dir) / rid / "metadata.json"
        if not mp.exists():
            continue
        meta = _load_json(mp, warnings, "run metadata")
        if meta is None:
            continue
        end_time = meta.get("end_time")
        if not isinstance(end_time, (int, float)) or isinstance(end_time, bool):
            continue  # no durable end record -> no run event
        _add(events, warnings, "run_finished", end_time, sid, rid,
             cand.get("candidate_id"),
             f"run {rid} ended ({meta.get('status', 'UNKNOWN')})",
             f"runs/{rid}/metadata.json")

    # report generated for this study (reports/<safe>_report.json)
    safe = Path(sid).name.replace("/", "_").replace("\\", "_")
    rep_path = Path(runs_dir) / "reports" / f"{safe}_report.json"
    if rep_path.exists():
        rep = _load_json(rep_path, warnings, "study report")
        if rep is not None and rep.get("study_id") in (sid, None):
            _add(events, warnings, "report_generated", rep.get("generated_at"),
                 sid, None, None,
                 f"report {rep_path.name} generated",
                 f"reports/{rep_path.name}",
                 context=f"report {rep_path.name} (generated_at)")

    # promotion requests (and their attempts) for this study
    req_dir = Path(runs_dir) / "promotion_requests"
    if req_dir.is_dir():
        for req_file in sorted(req_dir.glob("*.json")):
            req = _load_json(req_file, warnings, "promotion request")
            if req is None or req.get("study_id") != sid:
                continue
            aid = req.get("approval_id", req_file.stem)
            src = f"promotion_requests/{req_file.name}"
            _add(events, warnings, "promotion_requested",
                 req.get("created_at"), sid, req.get("run_id"),
                 req.get("candidate_id"),
                 f"promotion {aid} requested "
                 f"(version {req.get('version_name')!r})", src,
                 context=f"{src} (created_at)")
            for attempt in req.get("attempts") or []:
                if not isinstance(attempt, dict):
                    continue
                note = attempt.get("note")
                _add(events, warnings, "promotion_attempt",
                     attempt.get("at"), sid, req.get("run_id"),
                     req.get("candidate_id"),
                     f"promotion {aid} attempt"
                     + (f": {note}" if note else ""),
                     src, context=f"{src} (attempts)")
            if req.get("state") == "PROMOTED" and \
                    req.get("approved_at") is not None:
                _add(events, warnings, "promotion_completed",
                     req.get("approved_at"), sid, req.get("run_id"),
                     req.get("candidate_id"),
                     f"promotion {aid} approved "
                     f"(version {req.get('version_id')})",
                     src, context=f"{src} (approved_at)")

    # version records for this study (scan version dirs directly; a
    # version record may exist without a versions_index entry)
    vdir = Path(versions_dir)
    if vdir.is_dir():
        for d in sorted(vdir.iterdir()):
            vp = d / "version.json"
            if not (d.is_dir() and vp.is_file()):
                continue
            rec = _load_json(vp, warnings, "version record")
            if rec is None or rec.get("study_id") != sid:
                continue
            vid = rec.get("version_id", d.name)
            _add(events, warnings, "version_promoted",
                 rec.get("promoted_at"), sid,
                 rec.get("source_run_id"), rec.get("candidate_id"),
                 f"version {vid} promoted", f"versions/{d.name}/version.json")

    # Chronological order with a deterministic tie-break; unknown
    # timestamps (None) sort last.
    events.sort(key=lambda e: (
        _MAX_TS if e[0] is None else e[0], e[1]["event"], e[1]["source"]))
    return {
        "study_id": sid,
        "events": [e for _, e in events],
        "warnings": warnings,
    }
