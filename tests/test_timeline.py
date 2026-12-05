"""Mark 3.5: per-study experiment timeline (read-only reconstruction).

Focus tests: aggregation of every supported source, cross-format
chronological ordering, stable tie-breaking, unknown (never fabricated)
timestamps, malformed-artifact warnings, study isolation, duplicate
preservation, determinism, and read-only behavior.
"""

import json
import os
import sys
import tempfile
import argparse
import hashlib
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from test_promotion_approval import _std_study, _mk_run, _mk_study
from src.research.promotion import prepare_promotion, approve_promotion
from src.research.reports import generate_report


def _set_run_times(runs_dir, run_id, start, end):
    """Augment a fixture run's metadata.json with float-epoch time fields
    (the runner persists start_time/end_time this way; the shared fixture
    omits them)."""
    p = Path(runs_dir) / run_id / "metadata.json"
    meta = json.loads(p.read_text())
    meta["start_time"] = start
    meta["end_time"] = end
    p.write_text(json.dumps(meta))


def _full_study(tmp):
    """study1 with run times, a generated report, a requested + approved
    promotion, and the resulting version record."""
    rd, vd = _std_study(Path(tmp))
    _set_run_times(rd, "runA", 1000.0, 2000.0)
    _set_run_times(rd, "runB", 1500.0, 2500.0)
    generate_report(os.path.join(rd, "studies", "study1.json"),
                    "final_val_loss")
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "tl-vert", versions_dir=vd)
    approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    return rd, vd, req


def _snap(root):
    """{relative path: sha256} of every file under root."""
    out = {}
    for p in Path(root).rglob("*"):
        if p.is_file():
            out[str(p.relative_to(root))] = \
                hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_timeline_aggregates_all_sources():
    """Every backed source yields its event type; nothing invented."""
    from src.research.timeline import build_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd, req = _full_study(Path(tmp))
        tl = build_study_timeline(rd, vd, "study1")
        types = [e["event"] for e in tl["events"]]
        assert types.count("study_created") == 1
        assert types.count("run_finished") == 2
        assert types.count("report_generated") == 1
        assert types.count("promotion_requested") == 1
        assert types.count("promotion_completed") == 1
        assert types.count("version_promoted") == 1
        assert tl["warnings"] == []
        # each event carries the normalized fields
        for e in tl["events"]:
            for k in ("event", "timestamp", "study_id", "run_id",
                     "candidate_id", "description", "source"):
                assert k in e, f"event missing key {k}: {e}"
        # no start event may be invented: the fixture has no durable
        # start record beyond what end_time events already cover, and the
        # runner's start_time field is not an independent event source
        assert "run_started" not in types


def test_timeline_chronological_across_formats():
    """Epoch floats, known-UTC naive ISO and aware ISO interleave correctly."""
    from src.research.timeline import build_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd, req = _full_study(Path(tmp))
        tl = build_study_timeline(rd, vd, "study1")
        order = [e["event"] for e in tl["events"]]
        # run end epochs (1970) < manifest created_at (2026-01-01 UTC)
        # < report/request/approval/version (real now, aware ISO/epoch)
        # version.json (promoted_at) is written by vm.promote() BEFORE the
        # request's approved_at, so the version event precedes the
        # completed event in evidence chronology
        assert order == ["run_finished", "run_finished", "study_created",
                         "report_generated", "promotion_requested",
                         "version_promoted", "promotion_completed"], order
        by_run = {e["run_id"]: e for e in tl["events"]
                  if e["event"] == "run_finished"}
        # epoch 2000.0 normalized to UTC ISO
        assert by_run["runA"]["timestamp"] == "1970-01-01T00:33:20+00:00"
        assert by_run["runB"]["timestamp"] == "1970-01-01T00:41:40+00:00"
        created = [e for e in tl["events"]
                   if e["event"] == "study_created"][0]
        assert created["timestamp"] == "2026-01-01T00:00:00+00:00"
        # run events carry candidate linkage from the manifest
        assert by_run["runA"]["candidate_id"] == "cand_001"
        assert by_run["runB"]["candidate_id"] == "cand_002"


def test_timeline_stable_tie_break_and_deterministic():
    """Identical timestamps order deterministically; repeated builds equal."""
    from src.research.timeline import build_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        _set_run_times(rd, "runA", 1000.0, 5000.0)
        _set_run_times(rd, "runB", 2000.0, 5000.0)
        tl1 = build_study_timeline(rd, vd, "study1")
        tl2 = build_study_timeline(rd, vd, "study1")
        assert tl1 == tl2, "repeated builds must be identical"
        finished = [e for e in tl1["events"] if e["event"] == "run_finished"]
        assert [e["run_id"] for e in finished] == ["runA", "runB"], \
            "equal timestamps must tie-break deterministically by source"


def test_timeline_run_finished_names_every_terminal_outcome():
    """No terminal outcome is misrepresented as successful completion:
    COMPLETED, FAILED and interrupted runs each yield one run_finished
    event whose description carries the actual outcome."""
    from src.research.timeline import build_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        _mk_run(Path(tmp), "runC", ch="chC", status="COMPLETED", vloss=0.5)
        _mk_run(Path(tmp), "runF", ch="chF", status="FAILED", vloss=0.9)
        _mk_run(Path(tmp), "runI", ch="chI", status="interrupted", vloss=0.9)
        _mk_study(Path(tmp), "studyT",
                  (("candA", "runC", "chC", "completed"),
                   ("candB", "runF", "chF", "failed"),
                   ("candC", "runI", "chI", "interrupted")))
        rd = str(Path(tmp) / "runs")
        vd = str(Path(tmp) / "versions")
        _set_run_times(rd, "runC", 1000.0, 2000.0)
        _set_run_times(rd, "runF", 1500.0, 2500.0)
        _set_run_times(rd, "runI", 1800.0, 2800.0)
        tl = build_study_timeline(rd, vd, "studyT")
        assert "run_completed" not in [e["event"] for e in tl["events"]]
        by_run = {e["run_id"]: e for e in tl["events"]
                  if e["event"] == "run_finished"}
        assert len(by_run) == 3
        assert by_run["runC"]["description"] == "run runC ended (COMPLETED)"
        assert by_run["runF"]["description"] == "run runF ended (FAILED)"
        assert by_run["runI"]["description"] == "run runI ended (interrupted)"
        # timestamps still come from the durable end_time records
        assert [by_run[r]["timestamp"] for r in ("runC", "runF", "runI")] == [
            "1970-01-01T00:33:20+00:00", "1970-01-01T00:41:40+00:00",
            "1970-01-01T00:46:40+00:00"]


def test_timeline_missing_timestamp_is_unknown():
    """Absent timestamps yield unknown (None), never a fabricated value;
    no run outcome event without a durable end_time record."""
    from src.research.timeline import build_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        # no run times set at all: no run_* events, no invention
        tl = build_study_timeline(rd, vd, "study1")
        assert [e["event"] for e in tl["events"]] == ["study_created"]
        # manifest without created_at -> event stays, timestamp unknown
        mp = Path(rd) / "studies" / "study1.json"
        man = json.loads(mp.read_text())
        man.pop("created_at")
        mp.write_text(json.dumps(man))
        tl = build_study_timeline(rd, vd, "study1")
        ev = [e for e in tl["events"] if e["event"] == "study_created"][0]
        assert ev["timestamp"] is None
        # unparseable created_at -> unknown + warning, not guessed
        man["created_at"] = "not-a-date"
        mp.write_text(json.dumps(man))
        tl = build_study_timeline(rd, vd, "study1")
        ev = [e for e in tl["events"] if e["event"] == "study_created"][0]
        assert ev["timestamp"] is None
        assert tl["warnings"], "invalid timestamp must warn"
        # unknown-timestamp events sort last, still stable
        unknowns = [e for e in tl["events"] if e["timestamp"] is None]
        tail = tl["events"][len(tl["events"]) - len(unknowns):]
        assert [e["event"] for e in tail] == [e["event"] for e in unknowns]


def test_timeline_ambiguous_naive_report_timestamp_is_unknown():
    """A report whose generated_at lost its offset is ambiguous: unknown,
    with a warning - never silently assumed local or UTC."""
    from src.research.timeline import build_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        rep = Path(rd) / "reports" / "study1_report.json"
        rep.parent.mkdir(parents=True, exist_ok=True)
        rep.write_text(json.dumps(
            {"schema_version": 1, "study_id": "study1",
             "generated_at": "2026-05-01T00:00:00"}))
        tl = build_study_timeline(rd, vd, "study1")
        ev = [e for e in tl["events"] if e["event"] == "report_generated"]
        assert len(ev) == 1 and ev[0]["timestamp"] is None
        assert any("report" in w.lower() for w in tl["warnings"])


def test_timeline_corrupt_artifacts_warn_without_hiding_valid_events():
    """Corrupt report + corrupt request file: warnings surface, the other
    valid events survive unchanged."""
    from src.research.timeline import build_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd, req = _full_study(Path(tmp))
        (Path(rd) / "reports" / "study1_report.json").write_text("{oops")
        (Path(rd) / "promotion_requests" / "appr_corrupt.json").write_text(
            "not json")
        tl = build_study_timeline(rd, vd, "study1")
        types = [e["event"] for e in tl["events"]]
        assert types.count("promotion_completed") == 1
        assert types.count("version_promoted") == 1
        assert "report_generated" not in types
        assert tl["warnings"], "corrupt artifacts must produce warnings"
        # corrupt request must not contribute a promotion_requested event
        assert types.count("promotion_requested") == 1


def test_timeline_study_isolation():
    """Events from other studies' artifacts never leak into this study."""
    from src.research.timeline import build_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd, req = _full_study(Path(tmp))
        # a second study with its own request, report and version records
        _mk_run(Path(tmp), "runZ", ch="chZ", vloss=0.5)
        _mk_study(Path(tmp), "study2", (("cand_001", "runZ", "chZ", "completed"),))
        reqdir = Path(rd) / "promotion_requests"
        reqdir.mkdir(exist_ok=True)
        (reqdir / "appr_other.json").write_text(json.dumps({
            "schema_version": 1, "approval_id": "appr_other",
            "created_at": "2026-06-01T00:00:00+00:00",
            "state": "PENDING_APPROVAL", "study_id": "study2",
            "candidate_id": "cand_001", "run_id": "runZ",
            "version_id": None, "approved_at": None, "attempts": []}))
        repdir = Path(rd) / "reports"
        (repdir / "study2_report.json").write_text(json.dumps(
            {"schema_version": 1, "study_id": "study2",
             "generated_at": "2026-06-02T00:00:00+00:00"}))
        vdir = Path(vd) / "v-other"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "version.json").write_text(json.dumps({
            "version_id": "v-other", "source_run_id": "runZ",
            "promoted_at": 9000.0, "study_id": "study2"}))

        tl = build_study_timeline(rd, vd, "study1")
        assert all(e["study_id"] == "study1" for e in tl["events"])
        assert all(e["run_id"] != "runZ" for e in tl["events"])
        assert all(e["event"] != "version_promoted"
                   or e["description"] != "version v-other promoted"
                   for e in tl["events"])
        # the other study's request produced no requested-event here
        assert sum(1 for e in tl["events"]
                   if e["event"] == "promotion_requested") == 1


def test_timeline_preserves_duplicate_attempts():
    """Every recorded promotion attempt is its own event (legitimate
    repeat), in recorded order."""
    from src.research.timeline import build_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        reqdir = Path(rd) / "promotion_requests"
        reqdir.mkdir(parents=True, exist_ok=True)
        (reqdir / "appr_dup.json").write_text(json.dumps({
            "schema_version": 1, "approval_id": "appr_dup",
            "created_at": "2026-06-01T00:00:00+00:00",
            "state": "PENDING_APPROVAL", "study_id": "study1",
            "candidate_id": "cand_002", "run_id": "runB",
            "version_id": None, "approved_at": None,
            "attempts": [
                {"at": "2026-06-01T01:00:00+00:00", "note": "fail 1"},
                {"at": "2026-06-01T02:00:00+00:00", "note": "fail 2"},
            ]}))
        tl = build_study_timeline(rd, vd, "study1")
        attempts = [e for e in tl["events"] if e["event"] == "promotion_attempt"]
        assert len(attempts) == 2
        assert [a["timestamp"] for a in attempts] == [
            "2026-06-01T01:00:00+00:00", "2026-06-01T02:00:00+00:00"]


def test_timeline_builder_is_read_only():
    """Building a timeline mutates nothing under runs_dir or versions_dir."""
    from src.research.timeline import build_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd, req = _full_study(Path(tmp))
        before_r, before_v = _snap(rd), _snap(vd)
        build_study_timeline(rd, vd, "study1")
        build_study_timeline(rd, vd, "study1")
        assert _snap(rd) == before_r, "runs_dir changed by timeline build"
        assert _snap(vd) == before_v, "versions_dir changed by timeline build"


def test_timeline_cli_happy_and_missing_study():
    """`study timeline <study_id>` through the real parser; unknown study
    exits 1 with no traceback."""
    import sys
    from src.research.cli import main, cmd_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd, req = _full_study(Path(tmp))
        sys.argv = ["ryukai", "--runs-dir", rd, "--versions-dir", vd,
                    "study", "timeline", "study1"]
        assert main() == 0
        # nonexistent study via the cmd function
        args = argparse.Namespace(study="nope", runs_dir=rd, versions_dir=vd)
        assert cmd_study_timeline(args) == 1


def test_timeline_cli_corrupt_manifest_exits_1():
    from src.research.cli import cmd_study_timeline

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        (Path(rd) / "studies" / "study1.json").write_text("{broken")
        args = argparse.Namespace(study="study1", runs_dir=rd, versions_dir=vd)
        assert cmd_study_timeline(args) == 1
