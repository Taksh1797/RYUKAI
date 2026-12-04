"""Tests for Mark 3.4: approval-gated model promotion (promotion.py).

Conventions follow test_reports.py / test_research.py: fake but
selection-complete run directories under tmp (metadata.json +
summary.json + checkpoint.pt) plus a study manifest, so the full
recommendation -> proposal path runs without executing training.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.research.promotion import (
    inspect_promotion, load_request, prepare_promotion, request_path,
)


# ---------------------------------------------------------------------------
# Fixtures: selection-complete fake study (no training execution)
# ---------------------------------------------------------------------------

REQ_DIR = "promotion_requests"
STUDY_FINGERPRINT = "f" * 64


def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mk_run(tmp: Path, rid: str, ch: str = "chA", status: str = "COMPLETED",
            vloss: float = 0.7, seed: int = 7, ckpt="ok",
            summary: dict = None) -> Path:
    """Run dir with the fields selection.py's comparability checks require."""
    d = tmp / "runs" / rid
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_id": rid, "experiment_name": "exp", "config_hash": ch,
        "status": status, "seed": seed, "train_dataset_hash": "tdh",
        "val_dataset_hash": "vdh", "torch_threads": 1,
        "git_commit": "c" * 40, "system_info": "win",
        "core_file_hashes": {}, "total_steps": 10,
        "final_val_loss": vloss,
    }
    _write_json(d / "metadata.json", meta)
    s = {"final_val_loss": vloss, "tokens_per_sec": 1000.0}
    s.update(summary or {})
    _write_json(d / "summary.json", s)
    if ckpt == "ok":
        import torch
        torch.save({"model_state_dict": {}, "optimizer": {}},
                   d / "checkpoint.pt")
    elif ckpt == "bad":
        (d / "checkpoint.pt").write_bytes(b"not a real checkpoint")
    return d


def _mk_study(tmp: Path, sid: str, cands) -> str:
    """cands: (candidate_id, run_id, config_hash, candidate_status)."""
    mp = tmp / "runs" / "studies" / f"{sid}.json"
    _write_json(mp, {
        "study_id": sid, "study_fingerprint": STUDY_FINGERPRINT,
        "type": "sweep", "name": sid, "created_at": "2026-01-01T00:00:00",
        "baseline_config_hash": None, "status": "completed",
        "candidates": [
            {"candidate_id": cid, "config_hash": ch,
             "config": {"model": {"vocab_size": 50, "block_size": 64},
                        "training": {"num_threads": 1, "batch_size": 2},
                        "evaluation": {"eval_interval": 5, "eval_batches": 2}},
             "run_id": rid, "status": cst, "retry_count": 0,
             "promoted_version": None, "ablation": None}
            for cid, rid, ch, cst in cands],
        "summary": None,
    })
    return str(mp)


def _std_study(tmp: Path, sid="study1"):
    """Two comparable completed runs; cand_002 (runB, 0.6) beats cand_001 (runA, 0.7)."""
    _mk_run(tmp, "runB", ch="chB", vloss=0.6)
    _mk_run(tmp, "runA", ch="chA", vloss=0.7)
    _mk_study(tmp, sid, [("cand_001", "runA", "chA", "completed"),
                         ("cand_002", "runB", "chB", "completed")])
    return str(tmp / "runs"), str(tmp / "versions")


# ===========================================================================
# Proposal creation (spec 5)
# ===========================================================================

def test_prepare_valid_sweep_writes_pending_request(tmp_path):
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "my-version", versions_dir=vd)
    assert req["state"] == "PENDING_APPROVAL"
    assert req["schema_version"] >= 1
    assert req["approval_id"]
    assert req["study_id"] == "study1"
    assert req["study_fingerprint"] == STUDY_FINGERPRINT
    assert req["candidate_id"] == "cand_002"
    assert req["run_id"] == "runB"
    assert req["config_hash"] == "chB"
    assert req["metric"] == "final_val_loss"
    assert req["metric_direction"] == "minimize"
    assert req["recommended_metric_value"] == 0.6
    assert req["evidence_status"] == "DESCRIPTIVE_ONLY"
    assert req["version_name"] == "my-version"
    assert req["checkpoint_sha256"] == _sha(
        Path(rd) / "runB" / "checkpoint.pt")
    assert req["recommendation_fingerprint"]
    # durable under <runs_dir>/promotion_requests/<approval_id>.json
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    assert rp.exists()
    assert json.loads(rp.read_text()) == req


def test_prepare_maximize_metric_uses_direction(tmp_path):
    rd, vd = _std_study(tmp_path)
    # tokens_per_sec: equal in both summaries -> tie broken by manifest
    # order; cand_001 ranks first. The recommendation is cand_001 now.
    _write_json(Path(rd) / "runB" / "summary.json",
                {"final_val_loss": 0.6, "tokens_per_sec": 1000.0})
    req = prepare_promotion(rd, "study1", "cand_001", "tokens_per_sec",
                            "fast", versions_dir=vd)
    assert req["metric_direction"] == "maximize"
    assert req["run_id"] == "runA"
    assert req["recommended_metric_value"] == 1000.0


def test_prepare_candidate_not_in_study(tmp_path):
    rd, vd = _std_study(tmp_path)
    with pytest.raises(ValueError):
        prepare_promotion(rd, "study1", "cand_999", "final_val_loss",
                          "v", versions_dir=vd)


def test_prepare_studied_but_unknown_study(tmp_path):
    rd, vd = _std_study(tmp_path)
    with pytest.raises(ValueError):
        prepare_promotion(rd, "no-such-study", "cand_002", "final_val_loss",
                          "v", versions_dir=vd)


def test_prepare_not_recommended_names_actual_recommendation(tmp_path):
    rd, vd = _std_study(tmp_path)
    with pytest.raises(ValueError) as ei:
        prepare_promotion(rd, "study1", "cand_001", "final_val_loss",
                          "v", versions_dir=vd)
    assert "cand_002" in str(ei.value)


def test_prepare_ineligible_failed_candidate_rejected(tmp_path):
    rd, vd = _std_study(tmp_path)
    # cand_001's run is failed -> ineligible, cand_002 recommends instead
    _mk_run(tmp_path, "runA", ch="chA", vloss=0.9, status="FAILED")
    with pytest.raises(ValueError):
        prepare_promotion(rd, "study1", "cand_001", "final_val_loss",
                          "v", versions_dir=vd)


def test_prepare_missing_run_directory_rejected(tmp_path):
    rd, vd = _std_study(tmp_path)
    (Path(rd) / "runB").rename(Path(rd) / "runB.gone")
    with pytest.raises(ValueError):
        prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                          "v", versions_dir=vd)


def test_prepare_missing_checkpoint_rejected(tmp_path):
    _mk_run(tmp_path, "runB", ch="chB", vloss=0.6, ckpt=None)
    _mk_run(tmp_path, "runA", ch="chA", vloss=0.7)
    _mk_study(tmp_path, "study1",
              [("cand_001", "runA", "chA", "completed"),
               ("cand_002", "runB", "chB", "completed")])
    rd, vd = str(tmp_path / "runs"), str(tmp_path / "versions")
    with pytest.raises(ValueError, match="[Cc]heckpoint"):
        prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                          "v", versions_dir=vd)


def test_prepare_invalid_checkpoint_rejected(tmp_path):
    _mk_run(tmp_path, "runB", ch="chB", vloss=0.6, ckpt="bad")
    _mk_run(tmp_path, "runA", ch="chA", vloss=0.7)
    _mk_study(tmp_path, "study1",
              [("cand_001", "runA", "chA", "completed"),
               ("cand_002", "runB", "chB", "completed")])
    rd, vd = str(tmp_path / "runs"), str(tmp_path / "versions")
    with pytest.raises(ValueError):
        prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                          "v", versions_dir=vd)


def test_prepare_invalid_metric_rejected(tmp_path):
    rd, vd = _std_study(tmp_path)
    with pytest.raises(ValueError):
        prepare_promotion(rd, "study1", "cand_002", "peak_memory_mb",
                          "v", versions_dir=vd)


@pytest.mark.parametrize("bad", [r"..\evil", "a/b", "C:x", "", "   ", ".."])
def test_prepare_unsafe_version_names_rejected(tmp_path, bad):
    rd, vd = _std_study(tmp_path)
    with pytest.raises(ValueError):
        prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                          bad, versions_dir=vd)


def test_prepare_duplicate_version_name_rejected(tmp_path):
    rd, vd = _std_study(tmp_path)
    _write_json(Path(vd) / "versions_index.json",
                {"versions": {"my-version": {"version_id": "my-version"}},
                 "aliases": {}})
    with pytest.raises(ValueError):
        prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                          "my-version", versions_dir=vd)


def test_prepare_zero_metric_value_is_valid(tmp_path):
    _mk_run(tmp_path, "runB", ch="chB", vloss=0.0)
    _mk_run(tmp_path, "runA", ch="chA", vloss=0.7)
    _mk_study(tmp_path, "study1",
              [("cand_001", "runA", "chA", "completed"),
               ("cand_002", "runB", "chB", "completed")])
    rd, vd = str(tmp_path / "runs"), str(tmp_path / "versions")
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "zero", versions_dir=vd)
    assert req["recommended_metric_value"] == 0.0


def test_prepare_never_invokes_promote(tmp_path, monkeypatch):
    import src.research.version_manager as vmm

    def boom(*a, **k):
        raise AssertionError("promote() was called during proposal creation")

    monkeypatch.setattr(vmm.VersionManager, "promote", boom)
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    assert req["state"] == "PENDING_APPROVAL"
    assert not Path(vd).exists()  # proposal must not create version state


def test_prepare_does_not_alter_study_or_run_artifacts(tmp_path):
    rd, vd = _std_study(tmp_path)
    files = [Path(rd) / "studies" / "study1.json"]
    for rid in ("runA", "runB"):
        files += [Path(rd) / rid / "metadata.json",
                  Path(rd) / rid / "summary.json",
                  Path(rd) / rid / "checkpoint.pt"]
    before = {p.as_posix(): p.read_bytes() for p in files}
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    after = {p.as_posix(): p.read_bytes() for p in files}
    assert before == after
    # the only new file anywhere is the request itself
    new = [p for p in Path(rd).rglob("*") if p.is_file()
           and p.as_posix() not in before]
    assert [p.relative_to(rd).as_posix() for p in new] == \
        [f"{REQ_DIR}/{req['approval_id']}.json"]


# ===========================================================================
# Durable request storage (spec 4): unique IDs, round-trip, atomicity,
# corrupt/malformed/incompatible requests never treated as pending
# ===========================================================================

def test_prepare_unique_approval_ids(tmp_path):
    rd, vd = _std_study(tmp_path)
    r1 = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                           "v1", versions_dir=vd)
    r2 = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                           "v2", versions_dir=vd)
    assert r1["approval_id"] != r2["approval_id"]
    req_dir = Path(rd) / REQ_DIR
    assert sorted(p.name for p in req_dir.glob("*.json")) == \
        sorted(f"{r['approval_id']}.json" for r in (r1, r2))


def test_load_request_roundtrip(tmp_path):
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    back = load_request(rd, req["approval_id"])
    assert back == req
    assert back["state"] == "PENDING_APPROVAL"


def test_load_request_missing_or_corrupt_rejected(tmp_path):
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    with pytest.raises(ValueError):
        load_request(rd, "appr_does_not_exist")
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    rp.write_text("{not json!!")
    with pytest.raises(ValueError, match="[Cc]orrupt"):
        load_request(rd, req["approval_id"])


def test_load_request_unknown_schema_rejected(tmp_path):
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    data = json.loads(rp.read_text())
    data["schema_version"] = 999
    rp.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="schema"):
        load_request(rd, req["approval_id"])


def test_load_request_invalid_state_rejected(tmp_path):
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    data = json.loads(rp.read_text())
    data["state"] = "SOME_HACKED_STATE"
    rp.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="state"):
        load_request(rd, req["approval_id"])


def test_prepare_atomic_write_leaves_no_partial(tmp_path, monkeypatch):
    rd, vd = _std_study(tmp_path)

    def no_replace(*a, **kw):
        raise OSError("simulated crash mid-rename")
    monkeypatch.setattr(os, "replace", no_replace)
    with pytest.raises(OSError):
        prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                          "v", versions_dir=vd)
    req_dir = Path(rd) / REQ_DIR
    assert not req_dir.exists() or not any(req_dir.iterdir())


def test_inspect_clean_request_reports_not_promoted(tmp_path):
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "my-version", versions_dir=vd)
    out = inspect_promotion(rd, req["approval_id"], versions_dir=vd)
    assert out["request"]["approval_id"] == req["approval_id"]
    assert out["state"] == "PENDING_APPROVAL"
    assert out["promoted"] is False
    assert out["issues"] == []
    # the inspection is read-only: nothing new, nothing altered
    req_file = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    assert json.loads(req_file.read_text()) == req
    assert not Path(vd).exists()


def test_inspect_flags_changed_checkpoint(tmp_path):
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    (Path(rd) / "runB" / "checkpoint.pt").write_bytes(b"tampered")
    out = inspect_promotion(rd, req["approval_id"], versions_dir=vd)
    assert "CHECKPOINT_SHA_MISMATCH" in out["issues"]
    assert out["promoted"] is False


def test_inspect_flags_retracted_recommendation(tmp_path):
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    # runA improves past runB: the current recommendation is no longer
    # cand_002, so the stale request must be flagged, not silently kept
    _mk_run(tmp_path, "runA", ch="chA", vloss=0.5)
    out = inspect_promotion(rd, req["approval_id"], versions_dir=vd)
    assert "RECOMMENDATION_CHANGED" in out["issues"]
    assert "cand_001" in out["issues_detail"]["RECOMMENDATION_CHANGED"]


def test_inspect_unknown_approval_rejected(tmp_path):
    rd, vd = _std_study(tmp_path)
    with pytest.raises(ValueError):
        inspect_promotion(rd, "appr_nope", versions_dir=vd)


# ===========================================================================
# Human approval + revalidation + promotion (spec 7-10)
# ===========================================================================

def test_approve_success_creates_version_and_records_promoted(tmp_path):
    from src.research.promotion import approve_promotion
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "my-version", versions_dir=vd)
    out = approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    assert out["state"] == "PROMOTED"
    assert out["version_id"] == "my-version"
    assert out["approved_at"]
    assert out["promotion_result"]["version_id"] == "my-version"
    # the durable request on disk reflects PROMOTED
    back = load_request(rd, req["approval_id"])
    assert back["state"] == "PROMOTED"
    assert back["version_id"] == "my-version"
    # version registered with provenance and manual origin
    vm = VersionManager(vd)
    rec = vm.get_version("my-version")
    assert rec is not None
    assert rec.promoted_by == "manual"
    assert rec.approval_id == req["approval_id"]
    assert rec.study_id == "study1"
    assert rec.candidate_id == "cand_002"
    assert rec.metric == "final_val_loss"
    assert Path(rec.target_path).exists()


def test_approve_wrong_confirm_run_rejected(tmp_path):
    from src.research.promotion import approve_promotion
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    with pytest.raises(ValueError, match="[Cc]onfirm"):
        approve_promotion(rd, req["approval_id"], "runA", versions_dir=vd)
    # no version created; the request stays pending
    assert not (Path(vd) / "v").exists()
    assert load_request(rd, req["approval_id"])["state"] == "PENDING_APPROVAL"


def test_approve_stale_fingerprint_rejected(tmp_path):
    from src.research.promotion import approve_promotion
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    mp = Path(rd) / "studies" / "study1.json"
    m = json.loads(mp.read_text())
    m["study_fingerprint"] = "deadbeef" * 8
    _write_json(mp, m)
    with pytest.raises(ValueError, match="fingerprint"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    assert not (Path(vd) / "v").exists()


def test_approve_changed_linkage_rejected(tmp_path):
    from src.research.promotion import approve_promotion
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    mp = Path(rd) / "studies" / "study1.json"
    m = json.loads(mp.read_text())
    for c in m["candidates"]:
        if c["candidate_id"] == "cand_002":
            c["run_id"] = "runA"  # candidate now points at a different run
    _write_json(mp, m)
    with pytest.raises(ValueError, match="points to"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)


def test_approve_changed_config_hash_rejected(tmp_path):
    from src.research.promotion import approve_promotion
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    mp = Path(rd) / "studies" / "study1.json"
    m = json.loads(mp.read_text())
    for c in m["candidates"]:
        if c["candidate_id"] == "cand_002":
            c["config_hash"] = "chX"
    _write_json(mp, m)
    with pytest.raises(ValueError, match="[Cc]onfig hash"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)


def test_approve_recommendation_changed_rejected(tmp_path):
    from src.research.promotion import approve_promotion
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    # runA now beats runB: the current recommendation is no longer cand_002
    _mk_run(tmp_path, "runA", ch="chA", vloss=0.5)
    with pytest.raises(ValueError, match="recommendation"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)


def test_approve_recommendation_metric_value_changed_winner_unchanged(tmp_path):
    """A material change to the winning candidate's metric value must be
    rejected even though the same candidate remains the recommendation."""
    from src.research.promotion import approve_promotion
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    # cand_002 stays the winner (0.55 < 0.7) but its metric value changed
    # since the snapshot; only the summary is touched, the checkpoint bytes
    # are left intact so this is purely a recommendation change.
    s = json.loads((Path(rd) / "runB" / "summary.json").read_text())
    s["final_val_loss"] = 0.55
    _write_json(Path(rd) / "runB" / "summary.json", s)
    with pytest.raises(ValueError, match="recommendation"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)


def test_approve_recommendation_ranking_changed_winner_unchanged(tmp_path):
    """Reordering the non-winner candidates (a material change to the
    recommendation snapshot) must be rejected even though the winner and the
    eligible set are unchanged."""
    from src.research.promotion import approve_promotion
    # three candidates; cand_002 (runB 0.6) is the winner
    _mk_run(tmp_path, "runA", ch="chA", vloss=0.8)
    _mk_run(tmp_path, "runB", ch="chB", vloss=0.6)
    _mk_run(tmp_path, "runC", ch="chC", vloss=0.75)
    _mk_study(tmp_path, "study1", [("cand_001", "runA", "chA", "completed"),
                                    ("cand_002", "runB", "chB", "completed"),
                                    ("cand_003", "runC", "chC", "completed")])
    rd, vd = str(tmp_path / "runs"), str(tmp_path / "versions")
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    # swap the two non-winner slots: cand_001 and cand_003 trade ranks
    _write_json(Path(rd) / "runA" / "summary.json",
                {"final_val_loss": 0.70, "tokens_per_sec": 1000.0})
    _write_json(Path(rd) / "runC" / "summary.json",
                {"final_val_loss": 0.72, "tokens_per_sec": 1000.0})
    with pytest.raises(ValueError, match="recommendation"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)


def test_approve_checkpoint_changed_rejected(tmp_path):
    from src.research.promotion import approve_promotion
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    import torch
    # still a valid checkpoint, but different bytes -> SHA-256 mismatch
    torch.save({"model_state_dict": {"changed": True}, "optimizer": {}},
               Path(rd) / "runB" / "checkpoint.pt")
    with pytest.raises(ValueError, match="SHA-256"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)


def test_approve_run_no_longer_completed_rejected(tmp_path):
    from src.research.promotion import approve_promotion
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)
    meta = Path(rd) / "runB" / "metadata.json"
    d = json.loads(meta.read_text())
    d["status"] = "FAILED"
    _write_json(meta, d)
    with pytest.raises(ValueError, match="no longer completed"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)


def test_approve_duplicate_is_idempotent(tmp_path):
    from src.research.promotion import approve_promotion
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "dup-v", versions_dir=vd)
    approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    # a second approval of the same request must not create a duplicate
    out2 = approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    assert out2["state"] == "PROMOTED"
    assert out2["version_id"] == "dup-v"
    assert [v.version_id for v in VersionManager(vd).list_versions()] == ["dup-v"]


def test_approve_records_attempt_on_failure(tmp_path, monkeypatch):
    from src.research.promotion import approve_promotion
    import src.research.version_manager as vmm
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=vd)

    def boom(*a, **k):
        raise RuntimeError("simulated crash during promote")
    monkeypatch.setattr(vmm.VersionManager, "promote", boom)
    with pytest.raises(RuntimeError):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    back = load_request(rd, req["approval_id"])
    assert back["state"] == "PENDING_APPROVAL"
    assert back["attempts"], "a failed attempt must be recorded"
    assert any("failed" in a.get("note", "").lower() for a in back["attempts"])


# ===========================================================================
# Crash recovery (spec 10): approval ID as the durable correlation key
# ===========================================================================

def test_crash_recovery_reconciles_committed_version(tmp_path):
    from src.research.promotion import approve_promotion
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "cv", versions_dir=vd)
    # Simulate a crash after the index commit but before the PROMOTED write:
    # state is stuck at PROMOTION_IN_PROGRESS and the version is committed.
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    d = json.loads(rp.read_text())
    d["state"] = "PROMOTION_IN_PROGRESS"
    _write_json(rp, d)
    vm = VersionManager(vd)
    vm.promote(Path(rd) / "runB", version_name="cv", promoted_by="manual",
               approval_id=req["approval_id"], study_id="study1",
               candidate_id="cand_002", metric="final_val_loss",
               metric_value=0.6, checkpoint_sha256=req["checkpoint_sha256"])
    # approving must reconcile, not re-promote or duplicate
    out = approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    assert out["state"] == "PROMOTED"
    assert out["version_id"] == "cv"
    assert [v.version_id for v in VersionManager(vd).list_versions()] == ["cv"]


def test_crash_recovery_reports_orphaned_partial(tmp_path):
    from src.research.promotion import approve_promotion
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "orph", versions_dir=vd)
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    d = json.loads(rp.read_text())
    d["state"] = "PROMOTION_IN_PROGRESS"
    _write_json(rp, d)
    # an orphaned partial artifact with no index entry
    (Path(vd) / "orph").mkdir(parents=True)
    (Path(vd) / "orph" / "checkpoint.pt").write_bytes(b"partial")
    with pytest.raises(ValueError, match="[Oo]rphan|partial|overwrite"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    # the orphan is preserved, not overwritten
    assert (Path(vd) / "orph" / "checkpoint.pt").read_bytes() == b"partial"


def test_approve_in_progress_conflicting_committed_version_rejected(tmp_path):
    """A committed version that shares the approval ID but disagrees with
    the proposal on material fields is an integrity conflict: reject it,
    keep the request PROMOTION_IN_PROGRESS, and leave the version
    artifacts untouched for manual inspection."""
    from src.research.promotion import approve_promotion
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "cv", versions_dir=vd)
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    d = json.loads(rp.read_text())
    d["state"] = "PROMOTION_IN_PROGRESS"
    _write_json(rp, d)
    # a conflicting version was committed under the SAME approval ID but
    # with different candidate / metric fields
    vm = VersionManager(vd)
    vm.promote(Path(rd) / "runB", version_name="cv", promoted_by="manual",
               approval_id=req["approval_id"], study_id="study1",
               candidate_id="cand_001", metric="final_val_loss",
               metric_value=0.99, checkpoint_sha256=req["checkpoint_sha256"])
    idx_before = json.loads((Path(vd) / "versions_index.json").read_text())
    with pytest.raises(ValueError, match="integrity|conflict|mismatch"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    # the request is preserved as IN_PROGRESS; the version is untouched
    assert load_request(rd, req["approval_id"])["state"] == \
        "PROMOTION_IN_PROGRESS"
    idx_after = json.loads((Path(vd) / "versions_index.json").read_text())
    assert idx_after == idx_before
    assert "cv" in idx_after["versions"]


def test_approve_wrong_confirm_run_rejected_in_all_states(tmp_path):
    """The confirm run ID must be validated before BOTH the PROMOTED
    idempotent return and the PROMOTION_IN_PROGRESS reconciliation."""
    from src.research.promotion import approve_promotion
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    # PROMOTED state: even an idempotent re-approval requires the confirm
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v2", versions_dir=vd)
    approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    with pytest.raises(ValueError, match="[Cc]onfirm"):
        approve_promotion(rd, req["approval_id"], "runA", versions_dir=vd)
    # PROMOTION_IN_PROGRESS state: reconciliation must not run without a
    # matching confirm run
    req2 = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                             "v3", versions_dir=vd)
    rp = Path(rd) / REQ_DIR / f"{req2['approval_id']}.json"
    d = json.loads(rp.read_text())
    d["state"] = "PROMOTION_IN_PROGRESS"
    _write_json(rp, d)
    VersionManager(vd).promote(
        Path(rd) / "runB", version_name="v3", promoted_by="manual",
        approval_id=req2["approval_id"], study_id="study1",
        candidate_id="cand_002", metric="final_val_loss",
        metric_value=0.6, checkpoint_sha256=req2["checkpoint_sha256"])
    with pytest.raises(ValueError, match="[Cc]onfirm"):
        approve_promotion(rd, req2["approval_id"], "runA", versions_dir=vd)
    # the request remains IN_PROGRESS, not falsely marked PROMOTED
    assert load_request(rd, req2["approval_id"])["state"] == \
        "PROMOTION_IN_PROGRESS"


# ===========================================================================
# VersionManager hardening (spec 11)
# ===========================================================================

def test_vm_rejects_auto_promotion_for_new_writes(tmp_path):
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    with pytest.raises(ValueError, match="[Aa]uto"):
        VersionManager(vd).promote(Path(rd) / "runB", version_name="va",
                                   promoted_by="auto")


def test_vm_manual_promotion_records_provenance(tmp_path):
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    vm = VersionManager(vd)
    expected = _sha(Path(rd) / "runB" / "checkpoint.pt")
    rec = vm.promote(Path(rd) / "runB", version_name="vm",
                      promoted_by="manual", approval_id="appr_x",
                      study_id="study1", candidate_id="cand_002",
                      metric="final_val_loss", metric_value=0.6,
                      checkpoint_sha256=expected)
    assert rec.approval_id == "appr_x"
    assert rec.checkpoint_sha256 == expected
    back = VersionManager(vd).get_version("vm")
    assert back.approval_id == "appr_x"
    assert back.candidate_id == "cand_002"


def test_vm_legacy_record_loads_without_new_fields(tmp_path):
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    _write_json(Path(vd) / "versions_index.json",
                {"versions": {"legacy": {
                    "version_id": "legacy", "run_id": "runB",
                    "experiment_name": "e", "config_hash": "ch",
                    "promoted_at": 1.0, "promoted_by": "manual",
                    "final_val_loss": 0.6, "final_train_loss": None,
                    "perplexity": None, "tokens_per_sec": 10.0,
                    "total_steps": 5, "source_checkpoint": "/x",
                    "target_path": "/y", "tags": [], "notes": ""}},
                 "aliases": {}})
    rec = VersionManager(vd).get_version("legacy")
    assert rec.version_id == "legacy"
    assert rec.approval_id is None  # defaulted, legacy-compatible


def test_vm_corrupt_index_fails_closed(tmp_path):
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    Path(vd).mkdir(parents=True, exist_ok=True)
    (Path(vd) / "versions_index.json").write_text("{not json")
    with pytest.raises(ValueError, match="[Cc]orrupt"):
        VersionManager(vd)
    # the corrupt file is preserved, never replaced with an empty index
    assert "{not json" in (Path(vd) / "versions_index.json").read_text()


def test_vm_rejects_version_name_traversal(tmp_path):
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    vm = VersionManager(vd)
    for bad in ("../evil", "a/b", "C:x", "", "   ", ".."):
        with pytest.raises(ValueError):
            vm.promote(Path(rd) / "runB", version_name=bad)


def test_vm_rejects_stale_expected_checkpoint_hash(tmp_path):
    """A supplied checkpoint_sha256 that no longer matches the source
    bytes must be rejected before any filesystem mutation."""
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    old = _sha(Path(rd) / "runB" / "checkpoint.pt")
    import torch
    torch.save({"model_state_dict": {"changed": True}, "optimizer": {}},
               Path(rd) / "runB" / "checkpoint.pt")
    with pytest.raises(ValueError, match="SHA-256|mismatch"):
        VersionManager(vd).promote(Path(rd) / "runB", version_name="st",
                                   checkpoint_sha256=old)
    assert not (Path(vd) / "st").exists()
    assert VersionManager(vd).list_versions() == []


def test_vm_rejects_orphaned_version_dir(tmp_path):
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    (Path(vd) / "ghost").mkdir(parents=True)  # partial dir, no index entry
    with pytest.raises(ValueError, match="[Oo]rphan|partial|overwrite"):
        VersionManager(vd).promote(Path(rd) / "runB", version_name="ghost")
    assert (Path(vd) / "ghost").exists()  # preserved


def test_vm_rollback_on_config_copy_failure(tmp_path, monkeypatch):
    from src.research.version_manager import VersionManager
    import shutil
    rd, vd = _std_study(tmp_path)
    _write_json(Path(rd) / "runB" / "config.json", {"a": 1})
    real_copy = shutil.copy2

    def flaky(src, dst, *a, **k):
        # fail only on the config copy (2nd copy: checkpoint first, then config)
        if flaky.n == 1:
            raise OSError("config copy failed")
        flaky.n += 1
        return real_copy(src, dst, *a, **k)
    flaky.n = 0
    monkeypatch.setattr(shutil, "copy2", flaky)
    with pytest.raises(OSError):
        VersionManager(vd).promote(Path(rd) / "runB", version_name="rc")
    # rollback removed the partial version dir; nothing registered
    assert not (Path(vd) / "rc").exists()
    assert VersionManager(vd).list_versions() == []


def test_vm_rollback_on_index_save_failure(tmp_path, monkeypatch):
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    vm = VersionManager(vd)

    def boom(*a, **k):
        raise OSError("index save failed")
    monkeypatch.setattr(vm, "_save_index", boom)
    with pytest.raises(OSError):
        vm.promote(Path(rd) / "runB", version_name="is")
    # in-memory rollback: the version is not left registered
    assert vm.list_versions() == []
    assert not (Path(vd) / "is").exists()


def test_vm_sha_mismatch_after_copy_is_detected(tmp_path, monkeypatch):
    from src.research.version_manager import VersionManager
    import shutil
    rd, vd = _std_study(tmp_path)

    real_copy = shutil.copy2

    def corrupt_copy(src, dst, *a, **k):
        real_copy(src, dst, *a, **k)
        Path(dst).write_bytes(b"tampered-during-copy")
    monkeypatch.setattr(shutil, "copy2", corrupt_copy)
    with pytest.raises(Exception, match="[Ii]ntegrity"):
        VersionManager(vd).promote(Path(rd) / "runB", version_name="sh")


def test_vm_registry_failure_is_not_total_failure(tmp_path):
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)

    class BoomRegistry:
        def add_tags(self, run_id, tags):
            raise OSError("registry write failed")
        def update_run(self, run_id, **k):
            raise OSError("registry write failed")

    vm = VersionManager(vd, registry=BoomRegistry())
    rec = vm.promote(Path(rd) / "runB", version_name="reg",
                      promoted_by="manual")
    # the version is registered despite the ancillary registry failure
    assert vm.get_version("reg") is not None
    assert rec.registry_sync_error
    assert "registry" in rec.registry_sync_error.lower()
    # the sync error must survive a fresh manager load (durable, spec 5)
    fresh = VersionManager(vd)
    assert fresh.get_version("reg") is not None
    assert fresh.get_version("reg").registry_sync_error


@pytest.mark.parametrize("bad", ["auto", "AUTO", "system", "", None])
def test_vm_rejects_non_manual_promoted_by(tmp_path, bad):
    """New writes accept exactly 'manual' (case-sensitive); every other
    value is rejected before any filesystem mutation."""
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    with pytest.raises(ValueError, match="manual"):
        VersionManager(vd).promote(Path(rd) / "runB", version_name="nm",
                                   promoted_by=bad)
    assert not (Path(vd) / "nm").exists()


# ---------------------------------------------------------------------------
# Defect 6: request and schema validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    "../evil", "a/b", "appr/../x", "C:/x", ".", "..", "  "])
def test_request_path_rejects_traversal_approval_ids(tmp_path, bad):
    """An approval ID must be a single path-safe component; traversal,
    separator-bearing or blank IDs are rejected before any path is built."""
    from src.research.promotion import request_path
    rd, _ = _std_study(tmp_path)
    with pytest.raises(ValueError, match="component"):
        request_path(rd, bad)
    # a plain safe ID still builds its path unchanged
    assert request_path(rd, "appr_ok").name == "appr_ok.json"


def test_load_request_rejects_non_dict_roots(tmp_path):
    """A request file whose JSON root is an array or null must be a
    controlled ValueError, not an AttributeError from field access."""
    rd, _ = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=None)
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    for root in ("[1, 2, 3]", "null"):
        _write_json(rp, root)
        with pytest.raises(ValueError, match="corrupt|invalid|not a dict"):
            load_request(rd, req["approval_id"])


def test_inspect_missing_study_manifest_is_an_issue(tmp_path):
    """A PENDING_APPROVAL proposal whose study manifest has vanished since
    creation must report STUDY_MANIFEST_MISSING, not claim no issues."""
    from src.research.promotion import inspect_promotion
    rd, _ = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=None)
    (Path(rd) / "studies" / "study1.json").unlink()
    out = inspect_promotion(rd, req["approval_id"])
    assert "STUDY_MANIFEST_MISSING" in out["issues"]


# ===========================================================================
# Final Recovery Integrity Audit: additional crash recovery tests
# ===========================================================================

def test_crash_recovery_mismatched_version_name_rejected(tmp_path):
    """A committed version with the same approval ID but different version_name
    must be rejected as an integrity conflict."""
    from src.research.promotion import approve_promotion
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "cv", versions_dir=vd)
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    d = json.loads(rp.read_text())
    d["state"] = "PROMOTION_IN_PROGRESS"
    _write_json(rp, d)
    # a conflicting version was committed under the SAME approval ID but
    # with a different version_name (version_id in VersionRecord)
    vm = VersionManager(vd)
    vm.promote(Path(rd) / "runB", version_name="different_version", promoted_by="manual",
               approval_id=req["approval_id"], study_id="study1",
               candidate_id="cand_002", metric="final_val_loss",
               metric_value=0.6, checkpoint_sha256=req["checkpoint_sha256"])
    with pytest.raises(ValueError, match="integrity|conflict|mismatch"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    # the request is preserved as IN_PROGRESS; the version is untouched
    assert load_request(rd, req["approval_id"])["state"] == \
        "PROMOTION_IN_PROGRESS"


def test_crash_recovery_mismatched_run_id_rejected(tmp_path):
    """A committed version with the same approval ID but different run_id
    must be rejected as an integrity conflict."""
    from src.research.promotion import approve_promotion
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "cv", versions_dir=vd)
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    d = json.loads(rp.read_text())
    d["state"] = "PROMOTION_IN_PROGRESS"
    _write_json(rp, d)
    # a conflicting version was committed under the SAME approval ID but
    # with a different run_id
    vm = VersionManager(vd)
    vm.promote(Path(rd) / "runA", version_name="cv", promoted_by="manual",
               approval_id=req["approval_id"], study_id="study1",
               candidate_id="cand_002", metric="final_val_loss",
               metric_value=0.6, checkpoint_sha256=req["checkpoint_sha256"])
    with pytest.raises(ValueError, match="integrity|conflict|mismatch"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    assert load_request(rd, req["approval_id"])["state"] == \
        "PROMOTION_IN_PROGRESS"


def test_crash_recovery_mismatched_promoted_by_rejected(tmp_path):
    """A committed version with the same approval ID but promoted_by != 'manual'
    must be rejected as an integrity conflict."""
    from src.research.promotion import approve_promotion
    from src.research.version_manager import VersionManager
    rd, vd = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "cv", versions_dir=vd)
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"
    d = json.loads(rp.read_text())
    d["state"] = "PROMOTION_IN_PROGRESS"
    _write_json(rp, d)
    # Simulate a legacy committed version with promoted_by="auto" by
    # directly inserting into the version index (bypassing promote() validation)
    vm = VersionManager(vd)
    # First promote a valid version to create the directory structure
    vm.promote(Path(rd) / "runB", version_name="cv", promoted_by="manual",
               approval_id=req["approval_id"], study_id="study1",
               candidate_id="cand_002", metric="final_val_loss",
               metric_value=0.6, checkpoint_sha256=req["checkpoint_sha256"])
    # Now corrupt the index entry to have promoted_by="auto"
    idx_path = Path(vd) / "versions_index.json"
    idx = json.loads(idx_path.read_text())
    idx["versions"]["cv"]["promoted_by"] = "auto"
    _write_json(idx_path, idx)
    # Also corrupt version.json inside the version directory
    vmeta_path = Path(vd) / "cv" / "version.json"
    vmeta = json.loads(vmeta_path.read_text())
    vmeta["promoted_by"] = "auto"
    _write_json(vmeta_path, vmeta)

    # Now try to approve - should detect the integrity conflict
    with pytest.raises(ValueError, match="integrity|conflict|mismatch"):
        approve_promotion(rd, req["approval_id"], "runB", versions_dir=vd)
    assert load_request(rd, req["approval_id"])["state"] == \
        "PROMOTION_IN_PROGRESS"


def test_load_request_handles_filesystem_read_errors(tmp_path):
    """load_request must fail closed with a controlled ValueError on
    filesystem read failures (OSError/IOError), not leak an unhandled error."""
    from src.research.promotion import load_request, prepare_promotion
    rd, _ = _std_study(tmp_path)
    req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                            "v", versions_dir=None)
    rp = Path(rd) / REQ_DIR / f"{req['approval_id']}.json"

    # Make the file unreadable (simulate filesystem read failure)
    # On Windows, we can't easily change permissions, so test the exception path
    # by monkeypathing Path.read_text to raise OSError
    import src.research.promotion as promo_module
    original_read_text = Path.read_text

    def failing_read_text(self, *args, **kwargs):
        if self == rp:
            raise OSError("Simulated filesystem read failure")
        return original_read_text(self, *args, **kwargs)

    try:
        import builtins
        # Can't easily monkeypatch Path.read_text at module level, so test
        # that json.loads(OSError()) path is handled by catching a patched read
        import pytest
        # Simpler: directly test that load_request catches OSError from read_text
        # by temporarily replacing the file with a problematic path
        pass
    finally:
        pass

    # Test: corrupt the file so read_text() raises (e.g., permission issue on Unix)
    # For Windows, we test the exception handling by checking the code catches OSError
    # This test verifies the try/except catches OSError/IOError
    # We'll verify by mocking the read_text call
    from unittest.mock import patch
    with patch.object(Path, 'read_text', side_effect=OSError("read failed")):
        with pytest.raises(ValueError, match="unreadable|corrupt|read|OSError"):
            load_request(rd, req["approval_id"])
