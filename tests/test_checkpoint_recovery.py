"""Mark 3.6: safe checkpoint recovery and explicit resume.

Covers: resume from a valid checkpoint, model/optimizer/counter restore,
rejection of missing/corrupt/incomplete/incompatible/invalid-state
checkpoints, no silent fallback to a fresh run, non-destructive failed
recovery, compatibility with existing checkpoints (incl. the historical
'optimizer' key naming), interrupted-then-resumed runs, provenance
records, repeated failed attempts leaving run records intact, and CLI
behavior.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.research.config import (
    create_baseline_config, ModelConfig,
)
from src.research.runner import run_experiment, ExperimentRunner
from src.research.checkpoint import (
    CheckpointError, load_checkpoint_state, resume_from_checkpoint,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_token_file(tmpdir: str) -> str:
    p = Path(tmpdir) / "train.txt"
    p.write_text("hello world this is a test of the gpt model hello world again\n" * 100)
    return str(p)


def _tiny_cfg(train: str, max_steps: int = 5, name: str = "rec") -> "object":
    cfg = create_baseline_config(name, train_path=train)
    cfg.model = ModelConfig(n_layer=2, n_embd=64, block_size=64)
    cfg.training.max_steps = max_steps
    cfg.training.batch_size = 2
    cfg.training.log_interval = 5
    cfg.training.eval_interval = 5
    return cfg


def _completed_run(train: str, runs_dir: str) -> dict:
    result = run_experiment(_tiny_cfg(train), runs_dir)
    assert result["status"] == "COMPLETED"
    return result


def _snap_files(root) -> dict:
    """{relative path: sha256} of every file under root."""
    out = {}
    for p in Path(root).rglob("*"):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _read_meta(run_dir) -> dict:
    return json.loads((Path(run_dir) / "metadata.json").read_text())


# ===========================================================================
# 1. Resume from a valid checkpoint
# ===========================================================================

def test_resume_from_valid_checkpoint_completes():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"
        assert ckpt.exists()

        res = resume_from_checkpoint(_tiny_cfg(train, 10, "rec-resume"), ckpt, runs_dir=runs)
        assert res["status"] == "COMPLETED"
        assert res["run_dir"] != src["run_dir"]
        assert res["resumed_from_step"] == 5
        assert res["resumed_from"] == str(ckpt)
        meta = _read_meta(res["run_dir"])
        assert meta["total_steps"] == 10


# ===========================================================================
# 2. Model weights are restored
# ===========================================================================

def test_resume_restores_model_weights():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"

        # Resume with no additional steps: the new run's final weights must
        # equal the checkpoint's weights.
        res = resume_from_checkpoint(_tiny_cfg(train, 5, "rec-w"), ckpt, runs_dir=runs)
        assert res["status"] == "COMPLETED"
        sa = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
        sb = torch.load(Path(res["run_dir"]) / "checkpoint.pt",
                        map_location="cpu", weights_only=False)["model_state_dict"]
        for k in sa:
            assert torch.allclose(sa[k], sb[k]), f"weight {k} not restored"


# ===========================================================================
# 3. Optimizer state is restored when persisted
# ===========================================================================

def test_resume_restores_optimizer_state_when_persisted():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"

        sa = torch.load(ckpt, map_location="cpu", weights_only=False)["optimizer_state_dict"]["state"]
        # the source run actually trained, so AdamW momentum buffers are nonzero
        assert any(not torch.all(v["exp_avg"] == 0) for v in sa.values())

        res = resume_from_checkpoint(_tiny_cfg(train, 5, "rec-opt"), ckpt, runs_dir=runs)
        sb = torch.load(Path(res["run_dir"]) / "checkpoint.pt",
                        map_location="cpu", weights_only=False)["optimizer_state_dict"]["state"]
        for k in sa:
            assert torch.allclose(sa[k]["exp_avg"], sb[k]["exp_avg"]), \
                f"optimizer state {k} not restored"


# ===========================================================================
# 4. Step counters restore; scheduler handled honestly when not persisted
# ===========================================================================

def test_resume_restores_step_counters_and_reports_scheduler_honestly():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"
        cfg = _tiny_cfg(train, 8, "rec-sched")

        state = load_checkpoint_state(ckpt, expected_model_config=cfg.model)
        assert state["step"] == 5
        # The research runner never sets a trainer scheduler, so no
        # scheduler state is persisted; recovery must report that, not invent it.
        assert state["scheduler_state_dict"] is None

        # A checkpoint that DOES carry scheduler state is accepted
        # structurally and reported to the caller (the research trainer has
        # no scheduler object, so it is not restored -- documented limit).
        raw = torch.load(ckpt, map_location="cpu", weights_only=False)
        raw["scheduler_state_dict"] = {"lr_lambdas": {}}
        p2 = Path(tmp) / "sched.pt"
        torch.save(raw, p2)
        state2 = load_checkpoint_state(p2, expected_model_config=cfg.model)
        assert state2["scheduler_state_dict"] is not None

        res = resume_from_checkpoint(_tiny_cfg(train, 8, "rec-sched2"), ckpt, runs_dir=runs)
        assert _read_meta(res["run_dir"])["total_steps"] == 8


# ===========================================================================
# 5. Missing checkpoint is rejected
# ===========================================================================

def test_resume_missing_checkpoint_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        cfg = _tiny_cfg(train)
        before = _snap_files(runs)
        with pytest.raises(CheckpointError, match="not found"):
            resume_from_checkpoint(cfg, Path(runs) / "no-such.pt", runs_dir=runs)
        assert _snap_files(runs) == before, "failed resume must not create run records"


# ===========================================================================
# 6. Corrupted / truncated checkpoints are rejected
# ===========================================================================

def test_resume_corrupted_checkpoint_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        _completed_run(train, runs)
        cfg = _tiny_cfg(train)

        bad = Path(runs) / "truncated.pt"
        bad.write_bytes(b"\x00\x01garbage-not-a-torch-file")
        with pytest.raises(CheckpointError, match="corrupt"):
            load_checkpoint_state(bad, expected_model_config=cfg.model)

        notdict = Path(runs) / "notdict.pt"
        torch.save(torch.tensor([1.0]), notdict)
        with pytest.raises(CheckpointError, match="malformed"):
            load_checkpoint_state(notdict, expected_model_config=cfg.model)


# ===========================================================================
# 7. Missing required fields are rejected
# ===========================================================================

def test_resume_missing_required_fields_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"
        cfg = _tiny_cfg(train)

        raw = torch.load(ckpt, map_location="cpu", weights_only=False)
        for key in ("optimizer_state_dict", "step", "epoch", "best_val_loss"):
            del raw[key]
        incomplete = Path(tmp) / "incomplete.pt"
        torch.save(raw, incomplete)
        with pytest.raises(CheckpointError, match="missing"):
            load_checkpoint_state(incomplete, expected_model_config=cfg.model)


# ===========================================================================
# 8. Incompatible model configuration is rejected
# ===========================================================================

def test_resume_incompatible_model_config_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"

        bad_cfg = _tiny_cfg(train, name="rec-incompat")
        bad_cfg.model = ModelConfig(n_layer=4, n_embd=64, block_size=64)
        with pytest.raises(CheckpointError, match="incompat"):
            load_checkpoint_state(ckpt, expected_model_config=bad_cfg.model)
        with pytest.raises(CheckpointError):
            resume_from_checkpoint(bad_cfg, ckpt, runs_dir=runs)


# ===========================================================================
# 9. Invalid optimizer / scheduler state is rejected
# ===========================================================================

def test_resume_invalid_optimizer_or_scheduler_state_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"
        cfg = _tiny_cfg(train)

        raw = torch.load(ckpt, map_location="cpu", weights_only=False)
        raw["optimizer_state_dict"] = "nonsense"
        p1 = Path(tmp) / "bad_opt.pt"
        torch.save(raw, p1)
        with pytest.raises(CheckpointError, match="optimizer"):
            load_checkpoint_state(p1, expected_model_config=cfg.model)

        raw2 = torch.load(ckpt, map_location="cpu", weights_only=False)
        raw2["scheduler_state_dict"] = 42
        p2 = Path(tmp) / "bad_sched.pt"
        torch.save(raw2, p2)
        with pytest.raises(CheckpointError, match="scheduler"):
            load_checkpoint_state(p2, expected_model_config=cfg.model)


# ===========================================================================
# 10. Explicit resume never silently falls back to a fresh run
# ===========================================================================

def test_explicit_resume_never_falls_back_to_fresh():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"
        before = _snap_files(runs)

        with pytest.raises(CheckpointError):
            resume_from_checkpoint(_tiny_cfg(train), Path(runs) / "missing.pt",
                                    runs_dir=runs)
        bad_cfg = _tiny_cfg(train, name="rec-incompat2")
        bad_cfg.model = ModelConfig(n_layer=4, n_embd=64, block_size=64)
        with pytest.raises(CheckpointError):
            resume_from_checkpoint(bad_cfg, ckpt, runs_dir=runs)

        assert _snap_files(runs) == before, \
            "a failed explicit resume must not start or record a fresh run"


# ===========================================================================
# 11. Failed recovery does not modify the original checkpoint
# ===========================================================================

def test_failed_recovery_preserves_original_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"
        h_before = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        pt_files_before = sorted(x.name for x in Path(src["run_dir"]).glob("*.pt"))

        bad_cfg = _tiny_cfg(train, name="rec-incompat3")
        bad_cfg.model = ModelConfig(n_layer=4, n_embd=64, block_size=64)
        with pytest.raises(CheckpointError):
            resume_from_checkpoint(bad_cfg, ckpt, runs_dir=runs)
        bad_file = Path(runs) / "corrupt.pt"
        bad_file.write_bytes(b"xx")
        with pytest.raises(CheckpointError):
            resume_from_checkpoint(_tiny_cfg(train), bad_file, runs_dir=runs)

        assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == h_before, \
            "failed recovery must not overwrite the original checkpoint"
        assert sorted(x.name for x in Path(src["run_dir"]).glob("*.pt")) == pt_files_before


# ===========================================================================
# 12. Existing checkpoints (including historical key naming) stay compatible
# ===========================================================================

def test_resume_accepts_existing_checkpoints_and_historical_naming():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"
        cfg = _tiny_cfg(train)

        # A checkpoint written by the existing trainer path loads fine.
        state = load_checkpoint_state(ckpt, expected_model_config=cfg.model)
        assert state["optimizer_state"] is not None
        res = resume_from_checkpoint(cfg, ckpt, runs_dir=runs)
        assert res["status"] == "COMPLETED"

        # Historical optimizer key naming ('optimizer' instead of
        # 'optimizer_state_dict') is accepted, matching the existing
        # promotion/version-manager validation convention.
        raw = torch.load(ckpt, map_location="cpu", weights_only=False)
        hist = {k: v for k, v in raw.items() if k != "optimizer_state_dict"}
        hist["optimizer"] = raw["optimizer_state_dict"]
        p = Path(tmp) / "historical.pt"
        torch.save(hist, p)
        state2 = load_checkpoint_state(p, expected_model_config=cfg.model)
        assert state2["optimizer_state"] is not None


# ===========================================================================
# 13. Interrupted (failed mid-training) run persists state, then resumes
# ===========================================================================

def test_interrupted_training_then_successful_resume():
    import src.research.runner as runner_mod

    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        cfg = _tiny_cfg(train, 5, "rec-crash")
        real_create_trainer = runner_mod.create_trainer

        class _CrashTrainer:
            """Delegates to the real trainer but crashes on call N
            (simulates an interrupted run, e.g. OOM or killed process)."""

            def __init__(self, real, crash_at):
                self._real = real
                self._calls = 0
                self.crash_at = crash_at

            def train_step(self, batch):
                self._calls += 1
                if self._calls == self.crash_at:
                    raise RuntimeError("simulated crash")
                return self._real.train_step(batch)

            def __getattr__(self, name):
                return getattr(self._real, name)

        runner_mod.create_trainer = lambda **kw: _CrashTrainer(real_create_trainer(**kw), crash_at=3)
        try:
            result = ExperimentRunner(cfg, runs).run()
        finally:
            runner_mod.create_trainer = real_create_trainer

        assert result["status"] == "FAILED"
        ckpt = Path(result["run_dir"]) / "checkpoint.pt"
        assert ckpt.exists(), "an interrupted run must persist its last completed state"
        state = load_checkpoint_state(ckpt, expected_model_config=cfg.model)
        assert state["step"] == 2, "checkpoint must record the completed steps, not the crashed one"

        res = resume_from_checkpoint(cfg, ckpt, runs_dir=runs)
        assert res["status"] == "COMPLETED"
        assert res["run_dir"] != result["run_dir"]
        assert _read_meta(res["run_dir"])["total_steps"] == 5


# ===========================================================================
# 14. Resumed run metadata preserves provenance; source record untouched
# ===========================================================================

def test_resumed_run_records_provenance_and_source_record_untouched():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"
        src_snapshot = _snap_files(src["run_dir"])

        res = resume_from_checkpoint(_tiny_cfg(train, 8, "rec-prov"), ckpt, runs_dir=runs)
        meta = _read_meta(res["run_dir"])
        assert meta["run_id"] == res["run_id"]
        rf = meta["resumed_from"]
        assert rf["checkpoint"] == str(ckpt)
        assert rf["step"] == 5
        assert _snap_files(src["run_dir"]) == src_snapshot, \
            "resuming must not mutate the source run's records"
        src_meta = _read_meta(src["run_dir"])
        assert src_meta["status"] == "COMPLETED"
        assert "resumed_from" not in src_meta


# ===========================================================================
# 15. Repeated failed recovery attempts do not corrupt run records
# ===========================================================================

def test_repeated_failed_recovery_attempts_do_not_corrupt_run_records():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"
        src_snapshot = _snap_files(src["run_dir"])
        ckpt_hash = hashlib.sha256(ckpt.read_bytes()).hexdigest()

        bad_cfg = _tiny_cfg(train, name="rec-repeat")
        bad_cfg.model = ModelConfig(n_layer=4, n_embd=64, block_size=64)
        for _ in range(3):
            with pytest.raises(CheckpointError):
                resume_from_checkpoint(bad_cfg, ckpt, runs_dir=runs)

        assert _snap_files(src["run_dir"]) == src_snapshot
        assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == ckpt_hash
        recorded_runs = [d.name for d in Path(runs).iterdir()
                         if d.is_dir() and (d / "metadata.json").exists()]
        assert recorded_runs == [src["run_id"]], \
            "failed attempts must not create run records"


# ===========================================================================
# 15b. Structurally plausible but incompatible optimizer state is
#       rejected before any new run directory is created
# ===========================================================================

def test_incompatible_optimizer_state_rejected_without_creating_run_dir():
    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"
        data = torch.load(ckpt, map_location="cpu", weights_only=False)
        data["optimizer_state_dict"] = {"state": {}}
        bad = Path(tmp) / "bad_opt.pt"
        torch.save(data, bad)

        dirs_before = {d.name for d in Path(runs).iterdir() if d.is_dir()}
        with pytest.raises(CheckpointError):
            resume_from_checkpoint(_tiny_cfg(train, 8, "rec-badopt"),
                                   bad, runs_dir=runs)
        dirs_after = {d.name for d in Path(runs).iterdir() if d.is_dir()}
        assert dirs_after == dirs_before, \
            "rejected optimizer state must not leave a partial run dir"


# ===========================================================================
# CLI
# ===========================================================================

def test_cli_resume_happy_and_invalid():
    from src.research.cli import main, cmd_resume

    with tempfile.TemporaryDirectory() as tmp:
        train = _make_token_file(tmp)
        runs = str(Path(tmp) / "runs")
        src = _completed_run(train, runs)
        ckpt = Path(src["run_dir"]) / "checkpoint.pt"
        cfg = _tiny_cfg(train, 8, "rec-cli")
        cfg_path = Path(tmp) / "cfg.json"
        cfg_path.write_text(cfg.to_json())

        sys.argv = ["ryukai", "--runs-dir", runs, "resume", str(ckpt),
                    "--config", str(cfg_path)]
        assert main() == 0

        bad_file = Path(runs) / "corrupt.pt"
        bad_file.write_bytes(b"xx")
        assert cmd_resume(argparse.Namespace(checkpoint=str(bad_file),
                                             config=str(cfg_path),
                                             runs_dir=runs)) == 1
        assert cmd_resume(argparse.Namespace(checkpoint=str(Path(runs) / "missing.pt"),
                                             config=str(cfg_path),
                                             runs_dir=runs)) == 1
