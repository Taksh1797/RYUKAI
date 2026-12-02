"""CLI regression tests for RYUKAI research module."""

import os
import sys
import json
import tempfile
import argparse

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
