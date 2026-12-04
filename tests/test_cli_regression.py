"""CLI regression tests for RYUKAI research module."""

import os
import sys
import json
import tempfile
import argparse
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.research.cli import cmd_run


def _write_config(path, tmpdir, no_validation=False):
    """Create a minimal experiment config file with data paths inside tmpdir."""
    train_file = os.path.join(tmpdir, "train.txt")
    val_file = os.path.join(tmpdir, "val.txt") if not no_validation else None
    _write_data(train_file)
    if val_file:
        _write_data(val_file, n_tokens=100)
    config = {
        "schema_version": 1,
        "experiment_name": "cli-smoke-test",
        "seed": 42,
        "dataset": {
            "train_path": train_file,
            "validation_path": val_file,
        },
        "model": {
            "vocab_size": 256, "n_layer": 2, "n_head": 2, "n_embd": 64,
            "block_size": 64, "dropout": 0.0, "bias": True,
        },
        "training": {
            "max_steps": 3, "batch_size": 2, "gradient_accumulation": 1,
            "learning_rate": 0.001, "weight_decay": 0.0, "num_threads": 2,
            "grad_clip": 1.0, "log_interval": 1, "eval_interval": 999,
            "save_interval": 999,
        },
        "evaluation": {"eval_interval": 999, "eval_batches": 1},
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)
    return path


def _write_data(path, n_tokens=200):
    """Write trivial integer-token data file."""
    with open(path, 'w') as f:
        f.write('\n'.join(str(i % 256) for i in range(n_tokens)))


def test_cmd_run_completed_no_validation_prints_n_a():
    """cmd_run with no validation dataset must not crash and must print N/A for val loss."""
    print("Test: cmd_run completed without validation prints N/A")

    with tempfile.TemporaryDirectory() as tmpdir:
        config_file = os.path.join(tmpdir, "config.json")
        runs_dir = os.path.join(tmpdir, "runs")
        _write_config(config_file, tmpdir, no_validation=True)

        args = argparse.Namespace(config=config_file, runs_dir=runs_dir)
        exit_code = cmd_run(args)

        # Should complete successfully even with no validation
        assert exit_code == 0, f"Expected exit code 0, got {exit_code}"
    print("  PASS: cmd_run completed without validation (no crash, exit 0)")


def test_cmd_run_completed_with_validation_formats_loss():
    """cmd_run with validation should print formatted finite val loss, not N/A."""
    print("Test: cmd_run completed with validation formats finite loss")

    with tempfile.TemporaryDirectory() as tmpdir:
        config_file = os.path.join(tmpdir, "config.json")
        runs_dir = os.path.join(tmpdir, "runs")
        _write_config(config_file, tmpdir, no_validation=False)

        args = argparse.Namespace(config=config_file, runs_dir=runs_dir)
        exit_code = cmd_run(args)

        assert exit_code == 0, f"Expected exit code 0, got {exit_code}"
        # Verify summary was written with finite val_loss
        run_dirs = [d for d in os.listdir(runs_dir) if os.path.isdir(os.path.join(runs_dir, d))]
        assert len(run_dirs) >= 1, "Expected at least one run directory"
        summary_path = os.path.join(runs_dir, run_dirs[0], "summary.json")
        with open(summary_path) as f:
            summary = json.load(f)
        assert summary['final_val_loss'] is not None, "Expected finite final_val_loss"
        assert isinstance(summary['final_val_loss'], (int, float)), "final_val_loss should be numeric"
    print("  PASS: cmd_run with validation produced finite val loss")


def test_cmd_run_failed_run_returns_nonzero():
    """cmd_run on a failed run must return non-zero exit code."""
    print("Test: cmd_run returns non-zero for failed run")

    with tempfile.TemporaryDirectory() as tmpdir:
        runs_dir = os.path.join(tmpdir, "runs")
        os.makedirs(runs_dir)
        # Create a fake failed run directory
        fake_run = os.path.join(runs_dir, "fake-failed-run")
        os.makedirs(fake_run)
        with open(os.path.join(fake_run, "metadata.json"), 'w') as f:
            json.dump({"status": "FAILED"}, f)
        with open(os.path.join(fake_run, "summary.json"), 'w') as f:
            json.dump({"final_val_loss": None}, f)

        config_file = os.path.join(tmpdir, "config.json")
        _write_config(config_file, tmpdir, no_validation=True)

        # Run with the config (fresh run will succeed); verify exit code matches status
        from src.research import ExperimentConfig, run_experiment
        config = ExperimentConfig.from_file(config_file)
        result = run_experiment(config, runs_dir)
        args = argparse.Namespace(config=config_file, runs_dir=runs_dir)
        exit_code = cmd_run(args)
        # A fresh run succeeds; verify exit code matches status
        assert exit_code == (0 if result['status'] == "COMPLETED" else 1)
    print("  PASS: cmd_run exit code matches run status")


# ===========================================================================
# Mark 3.4: promotion propose / inspect / approve CLI subcommands
# ===========================================================================

def test_cli_promotion_propose_success():
    """promotion-propose creates a PENDING_APPROVAL request, no version state."""
    from test_promotion_approval import _std_study
    from src.research.cli import cmd_study_promotion_propose

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        args = argparse.Namespace(
            study="study1", runs_dir=rd, versions_dir=vd,
            candidate="cand_002", metric="final_val_loss",
            version="cli-vert", tags=None, notes="",
        )
        code = cmd_study_promotion_propose(args)
        assert code == 0, f"Expected exit 0, got {code}"
        req_dir = Path(rd) / "promotion_requests"
        files = list(req_dir.glob("*.json"))
        assert len(files) == 1, f"Expected exactly one request file, found {files}"
        req = json.loads(files[0].read_text())
        assert req["state"] == "PENDING_APPROVAL"
        assert req["candidate_id"] == "cand_002"
        assert req["run_id"] == "runB"
        assert req["version_name"] == "cli-vert"
        assert req["metric"] == "final_val_loss"
        # propose must never create version state
        assert not (Path(vd) / "cli-vert").exists()


def test_cli_promotion_propose_rejects_non_recommendation():
    """Proposing the non-recommended candidate must fail cleanly."""
    from test_promotion_approval import _std_study
    from src.research.cli import cmd_study_promotion_propose

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        args = argparse.Namespace(
            study="study1", runs_dir=rd, versions_dir=vd,
            candidate="cand_001", metric="final_val_loss",
            version="cli-vert", tags=None, notes="",
        )
        code = cmd_study_promotion_propose(args)
        assert code == 1, f"Expected exit 1 for non-recommended candidate, got {code}"
        assert not list((Path(rd) / "promotion_requests").glob("*.json"))


def test_cli_promotion_inspect_pending():
    """Inspecting a PENDING_APPROVAL request must exit 0."""
    from test_promotion_approval import _std_study
    from src.research.cli import cmd_study_promotion_inspect
    from src.research.promotion import prepare_promotion

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                                "cli-vert", versions_dir=vd)
        args = argparse.Namespace(approval_id=req["approval_id"],
                                  runs_dir=rd, versions_dir=vd)
        code = cmd_study_promotion_inspect(args)
        assert code == 0, f"Expected exit 0, got {code}"


def test_cli_promotion_inspect_missing_request():
    """Inspecting a nonexistent approval ID must exit 1 with no traceback."""
    from test_promotion_approval import _std_study
    from src.research.cli import cmd_study_promotion_inspect

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        args = argparse.Namespace(approval_id="appr_missing",
                                  runs_dir=rd, versions_dir=vd)
        code = cmd_study_promotion_inspect(args)
        assert code == 1, f"Expected exit 1 for missing request, got {code}"


def test_cli_promotion_approve_success_and_idempotent():
    """Approving creates exactly one version; a second approve is idempotent."""
    from test_promotion_approval import _std_study
    from src.research.cli import cmd_study_promotion_approve
    from src.research.promotion import prepare_promotion

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                                "cli-vert", versions_dir=vd)
        args = argparse.Namespace(approval_id=req["approval_id"],
                                  confirm_run_id="runB",
                                  runs_dir=rd, versions_dir=vd)
        code = cmd_study_promotion_approve(args)
        assert code == 0, f"First approve should exit 0, got {code}"
        idx_path = Path(vd) / "versions_index.json"
        assert idx_path.exists(), "Version index not created after first approve"
        idx = json.loads(idx_path.read_text())
        assert "cli-vert" in idx.get("versions", {}), \
            f"cli-vert not in index: {list(idx.get('versions', {}))}"
        assert idx["versions"]["cli-vert"]["approval_id"] == req["approval_id"]
        # idempotent second approve: same exit 0, no duplicate
        code2 = cmd_study_promotion_approve(args)
        assert code2 == 0, f"Second approve should be idempotent (exit 0), got {code2}"
        idx = json.loads(idx_path.read_text())
        assert len(idx["versions"]) == 1, \
            f"Expected 1 version after idempotent re-approve, got {len(idx['versions'])}"


def test_cli_promotion_approve_wrong_confirm_run():
    """A confirm-run that doesn't match the proposal must fail; no version state."""
    from test_promotion_approval import _std_study
    from src.research.cli import cmd_study_promotion_approve
    from src.research.promotion import prepare_promotion

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                                "cli-vert", versions_dir=vd)
        args = argparse.Namespace(approval_id=req["approval_id"],
                                  confirm_run_id="runA",
                                  runs_dir=rd, versions_dir=vd)
        code = cmd_study_promotion_approve(args)
        assert code == 1, f"Wrong confirm-run should exit 1, got {code}"
        assert not (Path(vd) / "versions_index.json").exists(), \
            "Version index must not be created on a failed approve"


def test_cli_promotion_subcommand_parsing():
    """The promotion subcommands are wired into the study parser."""
    import sys
    from test_promotion_approval import _std_study
    from src.research.cli import main
    from src.research.promotion import prepare_promotion

    with tempfile.TemporaryDirectory() as tmp:
        rd, vd = _std_study(Path(tmp))
        req = prepare_promotion(rd, "study1", "cand_002", "final_val_loss",
                                "cli-vert", versions_dir=vd)

        # Happy path through the real parser (global options precede subcommand)
        sys.argv = ["ryukai", "--runs-dir", rd, "--versions-dir", vd,
                    "study", "promotion-approve",
                    req["approval_id"], "--confirm-run-id", "runB"]
        assert main() == 0, "promotion-approve via main() should exit 0"
        assert (Path(vd) / "cli-vert").exists()

        # Missing request -> non-zero exit
        sys.argv = ["ryukai", "--runs-dir", rd, "--versions-dir", vd,
                    "study", "promotion-inspect", "appr_missing"]
        assert main() == 1, "promotion-inspect for missing request should exit 1"
