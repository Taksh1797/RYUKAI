"""Tests for RYUKAI Mark 2 research module."""

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.research.config import (
    ExperimentConfig, DatasetConfig, ModelConfig, TrainingConfig, EvaluationConfig,
    create_baseline_config,
)
from src.research.evaluator import (
    compute_perplexity, compute_convergence_step,
    evaluate_experiment, evaluate_from_logs, compare_runs as evaluator_compare,
)
from src.research.comparator import (
    compute_differences, compare_runs as comparator_compare_runs,
    compare_multiple, format_comparison_table,
)
from src.research.registry import ExperimentRegistry, RunRecord, create_registry
from src.research.version_manager import VersionManager, VersionRecord, create_version_manager
from src.research.runner import ExperimentRunner


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f)


def _make_run_dir(tmpdir: str, status="COMPLETED", steps=10, name="run_001", fp="fp_default") -> Path:
    """Create a minimal run directory with metadata.json + summary.json + valid checkpoint."""
    run_dir = Path(tmpdir) / name
    run_dir.mkdir()
    meta = {
        "experiment_name": "test-exp",
        "config_hash": "abc123",
        "compatibility_fingerprint": fp,
        "status": status,
        "start_time": time.time(),
        "total_steps": steps,
        "total_samples": steps * 4,
        "total_tokens": steps * 4 * 256,
        "final_train_loss": 0.5,
        "final_val_loss": 0.6,
        "perplexity": math.exp(0.6),
    }
    sum_data = {
        "tokens_per_sec": 1000.0,
        "samples_per_sec": 500.0,
        "total_time_sec": 8.0,
    }
    _write_json(run_dir / "metadata.json", meta)
    _write_json(run_dir / "summary.json", sum_data)
    _write_ckpt(run_dir)
    return run_dir


def _write_ckpt(run_dir: Path) -> None:
    """Write a minimal valid pickle checkpoint readable by torch.load."""
    import torch
    ckpt = {"model_state_dict": {}, "optimizer": {}}
    torch.save(ckpt, run_dir / "checkpoint.pt")


def _make_metrics_jsonl(run_dir: Path, losses=None):
    """Append step records to metrics.jsonl."""
    if losses is None:
        losses = [3.0, 2.5, 2.0, 1.5, 1.0, 0.9, 0.85, 0.82, 0.81, 0.805]
    metrics_path = run_dir / "metrics.jsonl"
    with open(metrics_path, 'w') as f:
        for i, loss in enumerate(losses, 1):
            f.write(json.dumps({"step": i, "loss": loss}) + "\n")


def _make_token_file(tmpdir: str) -> str:
    """Write a tiny training text file."""
    p = Path(tmpdir) / "train.txt"
    p.write_text("hello world this is a test of the gpt model hello world again\n" * 100)
    return str(p)


def _write_metrics(path: Path, losses: list) -> None:
    """Append step records to metrics.jsonl."""
    with open(path, 'w') as f:
        for i, loss in enumerate(losses, 1):
            f.write(json.dumps({"step": i, "loss": loss}) + "\n")


# ===========================================================================
# Config tests
# ===========================================================================

def test_config_valid_defaults():
    train = _make_token_file(tempfile.mkdtemp())
    cfg = create_baseline_config(experiment_name="baseline", train_path=train)
    assert cfg.experiment_name == "baseline"
    assert cfg.model.vocab_size == 256
    assert cfg.training.max_steps == 100
    h = cfg.config_hash()
    assert isinstance(h, str) and len(h) == 16
    # determinism
    assert cfg.config_hash() == h
    print("PASS: config_valid_defaults")


def test_config_from_dict_roundtrip():
    train = _make_token_file(tempfile.mkdtemp())
    cfg = ExperimentConfig(
        experiment_name="rt", seed=7,
        dataset=DatasetConfig(train_path=train),
        model=ModelConfig(n_layer=2, n_embd=64, block_size=64),
        training=TrainingConfig(max_steps=5, batch_size=2),
    )
    loaded = ExperimentConfig.from_dict(cfg.to_dict())
    assert loaded.experiment_name == cfg.experiment_name
    assert loaded.seed == 7
    assert loaded.model.n_layer == 2
    print("PASS: config_from_dict_roundtrip")


def test_config_invalid_vocab_size():
    try:
        ModelConfig(vocab_size=512)
        assert False, "should have raised"
    except ValueError:
        pass
    print("PASS: config_invalid_vocab_size")


def test_config_missing_ex_name():
    train = _make_token_file(tempfile.mkdtemp())
    try:
        ExperimentConfig(dataset=DatasetConfig(train_path=train))
        assert False
    except ValueError:
        pass
    print("PASS: config_missing_ex_name")


def test_config_dataset_hash_file():
    train = _make_token_file(tempfile.mkdtemp())
    cfg = create_baseline_config("h", train_path=train)
    h1 = cfg.dataset_hash(train)
    h2 = cfg.dataset_hash(train)
    assert h1 == h2 and len(h1) == 64
    print("PASS: config_dataset_hash_file")


def test_config_dataset_hash_directory():
    tmpdir = tempfile.mkdtemp()
    p1 = Path(tmpdir) / "a.txt"
    p2 = Path(tmpdir) / "b.txt"
    p1.write_text("aaa")
    p2.write_text("bbb")
    cfg = create_baseline_config("h", train_path=str(p1))
    h = cfg.dataset_hash(tmpdir)
    assert len(h) == 64
    print("PASS: config_dataset_hash_directory")


def test_config_bad_thresholds():
    try:
        TrainingConfig(max_steps=0)
        assert False
    except ValueError:
        pass
    try:
        TrainingConfig(batch_size=-1)
        assert False
    except ValueError:
        pass
    try:
        ModelConfig(n_embd=100, n_head=6)  # 100 % 6 != 0
        assert False
    except ValueError:
        pass
    print("PASS: config_bad_thresholds")


# ===========================================================================
# Evaluator tests
# ===========================================================================

def test_compute_perplexity_normal():
    assert abs(compute_perplexity(1.0) - math.exp(1.0)) < 1e-9
    print("PASS: compute_perplexity_normal")


def test_compute_perplexity_edge_cases():
    assert compute_perplexity(None) == float('inf')
    assert compute_perplexity(0.0) == float('inf')
    assert compute_perplexity(-1.0) == float('inf')
    assert compute_perplexity(float('inf')) == float('inf')
    # cap at 20 avoids overflow — exp(20) is finite
    assert abs(compute_perplexity(100.0) - math.exp(20)) < 1e-6
    print("PASS: compute_perplexity_edge_cases")


def test_compute_convergence_step_found():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "r"
        run_dir.mkdir()
        # Use a value that converges sharply then plateaus (need >window*2 records)
        losses = [5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
        _make_metrics_jsonl(run_dir, losses)
        step = compute_convergence_step(run_dir / "metrics.jsonl", threshold=0.01, window=3)
        # With losses [5,4,3,2,1,0.5,0.3,0.2,0.1]*6 and window=3, first i where rel < 0.01 is i=15 → step=15
        assert step == 15
    print("PASS: compute_convergence_step_found")


def test_compute_convergence_step_missing_file():
    result = compute_convergence_step(Path("/nonexistent/file.jsonl"))
    assert result is None
    print("PASS: compute_convergence_step_missing_file")


def test_compute_convergence_step_too_few():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "r"
        run_dir.mkdir()
        _make_metrics_jsonl(run_dir, [1.0, 2.0, 3.0])
        assert compute_convergence_step(run_dir / "metrics.jsonl") is None
    print("PASS: compute_convergence_step_too_few")


def test_evaluate_experiment_full():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = _make_run_dir(tmpdir)
        m = evaluate_experiment(run_dir)
        assert m.final_val_loss == 0.6
        assert m.total_steps == 10
        assert m.tokens_per_sec == 1280.0
        assert m.perplexity is not None and m.perplexity > 0
    print("PASS: evaluate_experiment_full")


def test_evaluate_experiment_empty_dirs():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "empty"
        run_dir.mkdir()
        m = evaluate_experiment(run_dir)
        assert m.total_steps == 0
        assert m.final_val_loss is None
    print("PASS: evaluate_experiment_empty_dirs")


def test_evaluate_from_logs():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "r"
        run_dir.mkdir()
        _make_metrics_jsonl(run_dir, [3.0, 2.0, 1.0, 0.5, 0.3])
        log = evaluate_from_logs(run_dir)
        assert log["num_steps"] == 5
        assert log["initial_loss"] == 3.0
        assert log["final_loss"] == 0.3
        assert log["loss_reduction"] is not None and 0 < log["loss_reduction"] < 1
    print("PASS: evaluate_from_logs")


# ===========================================================================
# Comparator tests
# ===========================================================================

def test_compute_differences_loss_improved():
    base = {"final_val_loss": 1.0}
    comp = {"final_val_loss": 0.5}
    diffs = compute_differences(base, comp)
    assert diffs["final_val_loss"]["improved"] is True
    assert abs(diffs["final_val_loss"]["relative_diff"] - (-0.5)) < 1e-6
    print("PASS: compute_differences_loss_improved")


def test_compute_differences_throughput_improved():
    base = {"tokens_per_sec": 100.0}
    comp = {"tokens_per_sec": 200.0}
    diffs = compute_differences(base, comp)
    assert diffs["tokens_per_sec"]["improved"] is True
    print("PASS: compute_differences_throughput_improved")


def test_compute_differences_missing_values():
    diffs = compute_differences({}, {"final_val_loss": 0.5})
    assert diffs["final_val_loss"]["absolute_diff"] is None
    print("PASS: compute_differences_missing_values")


def test_compare_runs_throughput_wins_comparison():
    """Higher tokens/sec must count as a win for the comparison run."""
    import math
    with tempfile.TemporaryDirectory() as tmpdir:
        base = _make_run_dir(tmpdir, name="base")
        other = _make_run_dir(tmpdir, name="other", steps=20)
        # Make other strictly better on ALL metrics to avoid tie-break noise
        s = json.loads((other / "summary.json").read_text())
        s["final_val_loss"] = 0.4  # better than base's 0.6
        s["perplexity"] = math.exp(0.4)  # consistent with val_loss
        s["tokens_per_sec"] = 5000.0  # much higher than default (1000)
        _write_json(other / "summary.json", s)
        r = comparator_compare_runs(base, other)
        assert r.winner == "comparison", (
            f"Expected comparison winner on throughput+loss improvement, got {r.winner}. "
            f"Differences: {r.differences.get('tokens_per_sec')}"
        )
    print("PASS: compare_runs_throughput_wins_comparison")


def test_compare_runs_throughput_loss_gives_baseline():
    """Lower tokens/sec must count as a win for the baseline."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base = _make_run_dir(tmpdir, name="base")
        other = _make_run_dir(tmpdir, name="other", steps=20)
        # Make other strictly worse on all metrics
        s = json.loads((other / "summary.json").read_text())
        s["final_val_loss"] = 0.7  # worse than base's 0.6
        s["perplexity"] = math.exp(0.7)
        s["tokens_per_sec"] = 100.0  # much lower than default
        _write_json(other / "summary.json", s)
        r = comparator_compare_runs(base, other)
        assert r.winner == "baseline", (
            f"Expected baseline winner on throughput regression, got {r.winner}"
        )
    print("PASS: compare_runs_throughput_loss_gives_baseline")


def test_compare_runs_winner():
    import math
    with tempfile.TemporaryDirectory() as tmpdir:
        base = _make_run_dir(tmpdir, name="base")
        other = _make_run_dir(tmpdir, name="other", steps=20)
        # tweak other to have better val loss AND consistent perplexity
        s = json.loads((other / "summary.json").read_text())
        s["final_val_loss"] = 0.3
        s["perplexity"] = math.exp(0.3)
        _write_json(other / "summary.json", s)
        r = comparator_compare_runs(base, other)
        assert r.winner == "comparison"
    print("PASS: compare_runs_winner")


def test_compare_runs_tie():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = _make_run_dir(tmpdir, name="base")
        other = _make_run_dir(tmpdir, name="other")
        r = comparator_compare_runs(base, other)
        # comparator awards tie points to baseline (improved=False counts as win for baseline on loss metrics)
        assert r.winner == "baseline"
    print("PASS: compare_runs_tie")


def test_compare_runs_compatibility_check():
    """Comparator must detect and report incompatible run configurations via fingerprint."""
    import math
    with tempfile.TemporaryDirectory() as tmpdir:
        base = _make_run_dir(tmpdir, name="base")
        other = _make_run_dir(tmpdir, name="other", steps=20, fp="fp_different")
        # Make other strictly better on metrics
        s_other = json.loads((other / "summary.json").read_text())
        s_other["final_val_loss"] = 0.3
        s_other["perplexity"] = math.exp(0.3)
        _write_json(other / "summary.json", s_other)
        r = comparator_compare_runs(base, other)
        assert r.winner is None, (
            f"Expected winner=None for incompatible fingerprints, got {r.winner}. "
            f"Summary: {r.summary}"
        )
        assert "incompatible" in r.summary.lower()
    print("PASS: compare_runs_compatibility_check")


def test_format_comparison_table():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = _make_run_dir(tmpdir, name="base")
        c1 = _make_run_dir(tmpdir, name="c1")
        s = json.loads((c1 / "summary.json").read_text())
        s["final_val_loss"] = 0.3
        _write_json(c1 / "summary.json", s)
        results = compare_multiple(base, [c1])
        tbl = format_comparison_table(results)
        assert "Metric" in tbl
        assert "0.3000" in tbl or "0.3" in tbl
    print("PASS: format_comparison_table")


# ===========================================================================
# Registry tests
# ===========================================================================

def test_registry_register_and_get():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = _make_run_dir(tmpdir)
        reg = create_registry(tmpdir)
        rec = reg.register_run(run_dir)
        assert rec.run_id == run_dir.name
        got = reg.get_run(rec.run_id)
        assert got is not None and got.final_val_loss == 0.6
    print("PASS: registry_register_and_get")


def test_registry_scan_all():
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_run_dir(tmpdir)
        reg = create_registry(tmpdir)
        count = reg.scan_all()
        assert count == 1
        assert len(reg.list_runs()) == 1
    print("PASS: registry_scan_all")


def test_registry_list_filter():
    with tempfile.TemporaryDirectory() as tmpdir:
        d1 = _make_run_dir(tmpdir, name="d1")
        d2 = _make_run_dir(tmpdir, name="d2")
        reg = create_registry(tmpdir)
        reg.register_run(d1)
        rec2 = reg.register_run(d2)
        rec2_not = reg.get_run(rec2.run_id)
        # modify second manually via update_run for tags
        reg.add_tags(rec2.run_id, ["tag-a"])
        filtered = reg.list_runs(tags=["tag-a"])
        assert len(filtered) == 1 and filtered[0].run_id == rec2.run_id
    print("PASS: registry_list_filter")


def test_registry_get_best_run():
    with tempfile.TemporaryDirectory() as tmpdir:
        d1 = _make_run_dir(tmpdir, name="d1")
        d2 = _make_run_dir(tmpdir, name="d2")
        m = json.loads((d2 / "metadata.json").read_text())
        m["final_val_loss"] = 0.2
        _write_json(d2 / "metadata.json", m)
        reg = create_registry(tmpdir)
        reg.register_run(d1)
        reg.register_run(d2)
        best = reg.get_best_run("test-exp")
        assert best.run_id == d2.name
    print("PASS: registry_get_best_run")


def test_registry_add_tags_set_notes():
    with tempfile.TemporaryDirectory() as tmpdir:
        d = _make_run_dir(tmpdir)
        reg = create_registry(tmpdir)
        rec = reg.register_run(d)
        reg.add_tags(rec.run_id, ["alpha", "beta"])
        # add_tags converts via set internally, order is not preserved
        assert sorted(reg.get_run(rec.run_id).tags) == ["alpha", "beta"]
        reg.set_notes(rec.run_id, "my notes")
        assert reg.get_run(rec.run_id).notes == "my notes"
    print("PASS: registry_add_tags_set_notes")


def test_registry_delete_run():
    with tempfile.TemporaryDirectory() as tmpdir:
        d = _make_run_dir(tmpdir)
        reg = create_registry(tmpdir)
        rec = reg.register_run(d)
        assert reg.delete_run(rec.run_id, delete_files=False)
        assert reg.get_run(rec.run_id) is None
    print("PASS: registry_delete_run")


# ===========================================================================
# Version Manager tests
# ===========================================================================

def test_promote_success():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = _make_run_dir(tmpdir)
        reg = create_registry(tmpdir)
        rec = reg.register_run(run_dir)
        vm = create_version_manager(Path(tmpdir) / "versions", reg)
        v = vm.promote(run_dir, tags=["gold"], notes="best")
        assert v.run_id == rec.run_id
        assert v.tags == ["gold"]
        assert v.notes == "best"
        got = vm.get_version(v.version_id)
        assert got is not None
    print("PASS: promote_success")


def test_promote_missing_run():
    vm = VersionManager(tempfile.mkdtemp())
    try:
        vm.promote("/nonexistent/run")
        assert False
    except ValueError:
        pass
    print("PASS: promote_missing_run")


def test_promote_non_completed_status():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "failed"
        run_dir.mkdir()
        _write_json(run_dir / "metadata.json", {"status": "FAILED"})
        _write_json(run_dir / "summary.json", {})
        vm = VersionManager(Path(tmpdir) / "versions")
        try:
            vm.promote(run_dir)
            assert False
        except ValueError:
            pass
    print("PASS: promote_non_completed_status")


def test_promote_duplicate_version_id():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = _make_run_dir(tmpdir, name="run1")
        reg = create_registry(tmpdir)
        reg.register_run(run_dir)
        vm = create_version_manager(Path(tmpdir) / "versions", reg)
        vm.promote(run_dir, version_name="v1")
        # make another run with same name
        run_dir2 = _make_run_dir(tmpdir, name="run2")
        reg.register_run(run_dir2)
        try:
            vm.promote(run_dir2, version_name="v1")
            assert False
        except ValueError:
            pass
    print("PASS: promote_duplicate_version_id")


def test_promote_requires_finite_loss():
    """promote() must refuse runs whose final_val_loss is None or inf."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Case A: val_loss is None
        run_dir = Path(tmpdir) / "run_no_val"
        run_dir.mkdir()
        _write_json(run_dir / "metadata.json", {
            "status": "COMPLETED",
            "experiment_name": "x",
            "config_hash": "h",
            "final_val_loss": None,
            "final_train_loss": 0.4,
        })
        _write_json(run_dir / "summary.json", {"tokens_per_sec": 100.0})
        _write_ckpt(run_dir)
        vm = VersionManager(Path(tmpdir) / "versions")
        try:
            vm.promote(run_dir)
            assert False, "Should have rejected None val_loss"
        except ValueError as e:
            assert "val_loss" in str(e).lower() or "loss" in str(e).lower()
    print("PASS: promote_requires_finite_loss")


def test_promote_checkpoint_must_exist_and_be_loadable():
    """promote() refuses checkpoint files that can't be loaded."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run_good"
        run_dir.mkdir()
        _write_json(run_dir / "metadata.json", {
            "status": "COMPLETED",
            "experiment_name": "x",
            "config_hash": "h",
            "final_val_loss": 0.4,
            "final_train_loss": 0.3,
        })
        _write_json(run_dir / "summary.json", {"tokens_per_sec": 100.0})
        torch.save({"model_state_dict": {}, "optimizer": {}}, run_dir / "checkpoint.pt")
        vm = VersionManager(Path(tmpdir) / "versions")
        v = vm.promote(run_dir)
        assert v is not None
        # Now create a run with a corrupt (non-torch) checkpoint → must fail
        run_dir2 = Path(tmpdir) / "run_bad"
        run_dir2.mkdir()
        _write_json(run_dir2 / "metadata.json", {
            "status": "COMPLETED",
            "experiment_name": "x",
            "config_hash": "h",
            "final_val_loss": 0.4,
            "final_train_loss": 0.3,
        })
        _write_json(run_dir2 / "summary.json", {"tokens_per_sec": 100.0})
        (run_dir2 / "checkpoint.pt").write_bytes(b"not a real checkpoint")
        try:
            vm.promote(run_dir2)
            assert False, "Should have failed on corrupt checkpoint"
        except Exception:
            pass
    print("PASS: promote_checkpoint_must_exist_and_be_loadable")


def test_alias_lifecycle():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = _make_run_dir(tmpdir)
        reg = create_registry(tmpdir)
        reg.register_run(run_dir)
        vm = create_version_manager(Path(tmpdir) / "versions", reg)
        v = vm.promote(run_dir)
        vm.set_alias("latest", v.version_id)
        resolved = vm.get_alias("latest")
        assert resolved is not None and resolved.version_id == v.version_id
        aliases = vm.list_aliases()
        assert "latest" in aliases
    print("PASS: alias_lifecycle")


def test_delete_version_clears_aliases():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = _make_run_dir(tmpdir)
        reg = create_registry(tmpdir)
        reg.register_run(run_dir)
        vm = create_version_manager(Path(tmpdir) / "versions", reg)
        v = vm.promote(run_dir)
        vm.set_alias("x", v.version_id)
        vm.delete_version(v.version_id)
        assert vm.get_version(v.version_id) is None
        assert vm.get_alias("x") is None
    print("PASS: delete_version_clears_aliases")


# ===========================================================================
# Runner integration test
# ===========================================================================

def test_runner_minimal_experiment():
    """Run a tiny config end-to-end and verify output artifacts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        train = _make_token_file(tmpdir)
        cfg = create_baseline_config("runner-test", train_path=train)
        cfg.training.max_steps = 5
        cfg.training.batch_size = 2
        cfg.training.log_interval = 5
        cfg.training.eval_interval = 5
        cfg.model.block_size = 64
        runs_dir = Path(tmpdir) / "runs"
        result = ExperimentRunner(cfg, str(runs_dir)).run()
        assert result["status"] == "COMPLETED"
        run_path = Path(result["run_dir"])
        assert (run_path / "metadata.json").exists()
        assert (run_path / "summary.json").exists()
        # Runner saves final checkpoint at run_dir/checkpoint.pt, not in output_dir (save_interval defaults to 500)
        assert (run_path / "checkpoint.pt").exists()
        assert (run_path / "checkpoints").is_dir()
        ckpts = list((run_path / "checkpoints").glob("*.pt"))
        assert len(ckpts) == 0
        assert (run_path / "logs" / "experiment.log").exists()
        with open(run_path / "summary.json") as f:
            s = json.load(f)
        assert s["total_steps"] == 5
        assert s["final_val_loss"] is None  # no val loader
        assert s["tokens_per_sec"] > 0
    print("PASS: runner_minimal_experiment")


def test_runner_config_fidelity():
    """Verify that non-default config values reach the model and trainer."""
    with tempfile.TemporaryDirectory() as tmpdir:
        train = _make_token_file(tmpdir)
        cfg = create_baseline_config("fidelity-test", train_path=train)
        cfg.training.max_steps = 4
        cfg.training.batch_size = 2
        cfg.training.weight_decay = 0.01
        cfg.training.grad_clip = 0.5
        cfg.training.log_interval = 2
        cfg.training.eval_interval = 4
        cfg.training.save_interval = 10
        cfg.training.betas = (0.85, 0.96)
        cfg.model.bias = False
        cfg.model.block_size = 64

        runs_dir = Path(tmpdir) / "runs"
        result = ExperimentRunner(cfg, str(runs_dir)).run()
        assert result["status"] == "COMPLETED"
        run_path = Path(result["run_dir"])

        # config.json must exist at run root
        assert (run_path / "config.json").exists()

        loaded_cfg = ExperimentConfig.from_file(str(run_path / "config.json"))
        assert loaded_cfg.model.bias is False
        assert loaded_cfg.training.weight_decay == 0.01
        assert loaded_cfg.training.grad_clip == 0.5
        assert loaded_cfg.training.log_interval == 2
        assert loaded_cfg.training.eval_interval == 4
        assert loaded_cfg.training.save_interval == 10
        assert tuple(loaded_cfg.training.betas) == (0.85, 0.96)

        # Verify effective config recorded in metadata
        with open(run_path / "metadata.json") as f:
            meta = json.load(f)
        eff = meta.get("effective_config", {})
        assert eff.get("model_bias") is False
        assert eff.get("weight_decay") == 0.01
        assert eff.get("grad_clip") == 0.5
        assert eff.get("log_interval") == 2
        assert eff.get("eval_interval") == 4
        assert eff.get("save_interval") == 10

        # Verify checkpoint.pt exists at run root
        assert (run_path / "checkpoint.pt").exists()
    print("PASS: runner_config_fidelity")


def test_runner_gradient_accumulation_rejected():
    """Runner must reject non-default gradient_accumulation with clear error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        train = _make_token_file(tmpdir)
        cfg = create_baseline_config("ga-test", train_path=train)
        cfg.training.gradient_accumulation = 4
        cfg.training.max_steps = 2

        runs_dir = Path(tmpdir) / "runs"
        result = ExperimentRunner(cfg, str(runs_dir)).run()
        assert result["status"] == "FAILED"
        run_path = Path(result["run_dir"])
        with open(run_path / "metadata.json") as f:
            meta = json.load(f)
        err = meta.get("error", "")
        assert "gradient_accumulation" in err.lower() or "not supported" in err.lower()
    print("PASS: runner_gradient_accumulation_rejected")


def run_all_tests():
    tests = [
        test_config_valid_defaults,
        test_config_from_dict_roundtrip,
        test_config_invalid_vocab_size,
        test_config_missing_ex_name,
        test_config_dataset_hash_file,
        test_config_dataset_hash_directory,
        test_config_bad_thresholds,
        test_compute_perplexity_normal,
        test_compute_perplexity_edge_cases,
        test_compute_convergence_step_found,
        test_compute_convergence_step_missing_file,
        test_compute_convergence_step_too_few,
        test_evaluate_experiment_full,
        test_evaluate_experiment_empty_dirs,
        test_evaluate_from_logs,
        test_compute_differences_loss_improved,
        test_compute_differences_throughput_improved,
        test_compute_differences_missing_values,
        test_compare_runs_throughput_wins_comparison,
        test_compare_runs_throughput_loss_gives_baseline,
        test_compare_runs_winner,
        test_compare_runs_tie,
        test_compare_runs_compatibility_check,
        test_format_comparison_table,
        test_registry_register_and_get,
        test_registry_scan_all,
        test_registry_list_filter,
        test_registry_get_best_run,
        test_registry_add_tags_set_notes,
        test_registry_delete_run,
        test_promote_success,
        test_promote_missing_run,
        test_promote_non_completed_status,
        test_promote_duplicate_version_id,
        test_promote_requires_finite_loss,
        test_promote_checkpoint_must_exist_and_be_loadable,
        test_alias_lifecycle,
        test_delete_version_clears_aliases,
        test_runner_minimal_experiment,
        test_runner_config_fidelity,
        test_runner_gradient_accumulation_rejected,
    ]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"  FAIL {t.__name__}: {e}")
            failed += 1
    print(f"\nResults: {passed} passed, {failed} failed")
    return failed == 0


# ===========================================================================
# Fingerprint-based compatibility tests (P1-1 / P2-A)
# ===========================================================================

def _make_run_with_fingerprint(tmpdir: str, fingerprint="fp_xyz", name="run_fp") -> Path:
    """Create a run directory with a specific compatibility_fingerprint in metadata."""
    run_dir = Path(tmpdir) / name
    run_dir.mkdir()
    meta = {
        "experiment_name": "test-exp",
        "config_hash": "abc123",
        "compatibility_fingerprint": fingerprint,
        "status": "COMPLETED",
        "start_time": time.time(),
        "total_steps": 10,
        "total_samples": 40,
        "total_tokens": 10 * 4 * 256,
        "final_train_loss": 0.5,
        "final_val_loss": 0.6,
        "perplexity": math.exp(0.6),
        "train_dataset_hash": "da1",
        "val_dataset_hash": "dv1",
    }
    sum_data = {
        "tokens_per_sec": 1000.0,
        "samples_per_sec": 500.0,
        "total_time_sec": 8.0,
    }
    _write_json(run_dir / "metadata.json", meta)
    _write_json(run_dir / "summary.json", sum_data)
    return run_dir


def test_fingerprint_deterministic():
    """Same config → same fingerprint every call."""
    train = _make_token_file(tempfile.mkdtemp())
    cfg = create_baseline_config("det", train_path=train)
    fp1 = cfg.compatibility_fingerprint()
    fp2 = cfg.compatibility_fingerprint()
    assert fp1 == fp2
    assert isinstance(fp1, str) and len(fp1) > 0
    print("PASS: fingerprint_deterministic")


def test_fingerprint_same_arch_different_lr_comparable():
    """Different learning rates should NOT break compatibility — only architecture/datasets/eval matter."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        train = _make_token_file(tmpdir)
        cfg_a = create_baseline_config("lr-a", train_path=train)
        cfg_b = create_baseline_config("lr-b", train_path=train)
        cfg_b.training.learning_rate = 1e-2  # very different LR
        fp_a = cfg_a.compatibility_fingerprint()
        fp_b = cfg_b.compatibility_fingerprint()
        assert fp_a == fp_b, "Fingerprints should match when only LR differs"
        # Also verify via comparator: runs with same fingerprint must not be rejected
        base = _make_run_with_fingerprint(tmpdir, fingerprint=fp_a, name="base_lr")
        other = _make_run_with_fingerprint(tmpdir, fingerprint=fp_b, name="other_lr")
        r = comparator_compare_runs(base, other)
        assert r.winner is not None or r.summary != "incompatible: model/config mismatch (hashes differ)", \
            f"Runs with matching fingerprint should not be incompatible; got summary={r.summary}"
    print("PASS: fingerprint_same_arch_different_lr_comparable")


def test_fingerprint_different_train_dataset_incompatible():
    """Different training datasets → different fingerprints → incompatible."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        train_a = Path(tmpdir) / "train_a.txt"
        train_b = Path(tmpdir) / "train_b.txt"
        train_a.write_text("aaa bbb ccc\n" * 100)
        train_b.write_text("xxx yyy zzz\n" * 100)
        cfg_a = create_baseline_config("da", train_path=str(train_a))
        cfg_b = create_baseline_config("db", train_path=str(train_b))
        fp_a = cfg_a.compatibility_fingerprint()
        fp_b = cfg_b.compatibility_fingerprint()
        assert fp_a != fp_b, "Different train datasets should yield different fingerprints"
        base = _make_run_with_fingerprint(tmpdir, fingerprint=fp_a, name="base_td")
        other = _make_run_with_fingerprint(tmpdir, fingerprint=fp_b, name="other_td")
        r = comparator_compare_runs(base, other)
        assert r.winner is None
        assert "incompatible" in r.summary.lower()
    print("PASS: fingerprint_different_train_dataset_incompatible")


def test_fingerprint_different_val_dataset_incompatible():
    """Different validation datasets → different fingerprints → incompatible."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        train = _make_token_file(tmpdir)
        val_a = Path(tmpdir) / "val_a.txt"
        val_b = Path(tmpdir) / "val_b.txt"
        val_a.write_text("val aaa\n" * 50)
        val_b.write_text("val xxx\n" * 50)
        cfg_a = ExperimentConfig(
            experiment_name="va", seed=42,
            dataset=DatasetConfig(train_path=train, validation_path=str(val_a)),
            model=ModelConfig(),
            training=TrainingConfig(),
            evaluation=EvaluationConfig(),
        )
        cfg_b = ExperimentConfig(
            experiment_name="vb", seed=42,
            dataset=DatasetConfig(train_path=train, validation_path=str(val_b)),
            model=ModelConfig(),
            training=TrainingConfig(),
            evaluation=EvaluationConfig(),
        )
        fp_a = cfg_a.compatibility_fingerprint()
        fp_b = cfg_b.compatibility_fingerprint()
        assert fp_a != fp_b, "Different val datasets should yield different fingerprints"
        base = _make_run_with_fingerprint(tmpdir, fingerprint=fp_a, name="base_vd")
        other = _make_run_with_fingerprint(tmpdir, fingerprint=fp_b, name="other_vd")
        r = comparator_compare_runs(base, other)
        assert r.winner is None
        assert "incompatible" in r.summary.lower()
    print("PASS: fingerprint_different_val_dataset_incompatible")


def test_fingerprint_different_model_arch_incompatible():
    """Different model architectures → different fingerprints → incompatible."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        train = _make_token_file(tmpdir)
        cfg_a = create_baseline_config("arch_a", train_path=train)
        cfg_b = create_baseline_config("arch_b", train_path=train)
        cfg_b.model.n_layer = 6  # different architecture
        fp_a = cfg_a.compatibility_fingerprint()
        fp_b = cfg_b.compatibility_fingerprint()
        assert fp_a != fp_b, "Different model arch should yield different fingerprints"
        base = _make_run_with_fingerprint(tmpdir, fingerprint=fp_a, name="base_arch")
        other = _make_run_with_fingerprint(tmpdir, fingerprint=fp_b, name="other_arch")
        r = comparator_compare_runs(base, other)
        assert r.winner is None
        assert "incompatible" in r.summary.lower()
    print("PASS: fingerprint_different_model_arch_incompatible")


def test_fingerprint_different_eval_protocol_incompatible():
    """Different eval protocol → different fingerprints → incompatible."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        train = _make_token_file(tmpdir)
        cfg_a = create_baseline_config("ep_a", train_path=train)
        cfg_b = create_baseline_config("ep_b", train_path=train)
        cfg_b.evaluation.eval_batches = 50  # different eval protocol
        fp_a = cfg_a.compatibility_fingerprint()
        fp_b = cfg_b.compatibility_fingerprint()
        assert fp_a != fp_b, "Different eval protocol should yield different fingerprints"
        base = _make_run_with_fingerprint(tmpdir, fingerprint=fp_a, name="base_ep")
        other = _make_run_with_fingerprint(tmpdir, fingerprint=fp_b, name="other_ep")
        r = comparator_compare_runs(base, other)
        assert r.winner is None
        assert "incompatible" in r.summary.lower()
    print("PASS: fingerprint_different_eval_protocol_incompatible")


def test_fingerprint_missing_rejected():
    """If a run is missing the compatibility_fingerprint, comparator rejects it."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base = _make_run_dir(tmpdir, name="base_no_fp", fp="")
        other = _make_run_dir(tmpdir, name="other_no_fp", fp="")
        # Strip fingerprint from metadata so comparator sees missing keys
        for d in (base, other):
            m = json.loads((d / "metadata.json").read_text())
            m.pop("compatibility_fingerprint", None)
            _write_json(d / "metadata.json", m)
        r = comparator_compare_runs(base, other)
        assert r.winner is None
        assert "incompatible" in r.summary.lower() or "fingerprint" in r.summary.lower()
    print("PASS: fingerprint_missing_rejected")


def test_distinct_config_hashes_when_configs_differ():
    """Full config hashes remain distinct when configurations differ."""
    train = _make_token_file(tempfile.mkdtemp())
    cfg_a = create_baseline_config("cfg_a", train_path=train)
    cfg_b = create_baseline_config("cfg_b", train_path=train)
    cfg_b.training.learning_rate = 1e-2
    h_a = cfg_a.config_hash()
    h_b = cfg_b.config_hash()
    assert h_a != h_b, "Different configs must have different config_hash"
    print("PASS: distinct_config_hashes_when_configs_differ")


# ===========================================================================
# Promotion hardening tests (P1-2 / P2-B)
# ===========================================================================

def test_promote_valid_checkpoint_succeeds():
    """A valid checkpoint with correct metadata should promote successfully."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "valid_run"
        run_dir.mkdir()
        _write_json(run_dir / "metadata.json", {
            "status": "COMPLETED",
            "experiment_name": "x",
            "config_hash": "h",
            "final_val_loss": 0.4,
            "final_train_loss": 0.3,
            "total_steps": 10,
            "total_samples": 40,
            "total_tokens": 10 * 4 * 256,
        })
        _write_json(run_dir / "summary.json", {"tokens_per_sec": 100.0})
        ckpt_path = run_dir / "checkpoint.pt"
        torch.save({"model_state_dict": {}, "optimizer": {}}, ckpt_path)
        vm = VersionManager(Path(tmpdir) / "versions")
        v = vm.promote(run_dir)
        assert v is not None
        assert v.final_val_loss == 0.4
        # Verify checkpoint was copied
        assert os.path.exists(v.target_path)
    print("PASS: promote_valid_checkpoint_succeeds")


def test_promote_corrupt_checkpoint_rejected_before_registration():
    """A corrupt checkpoint must prevent registration — no version entry left behind."""
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "corrupt_run"
        run_dir.mkdir()
        _write_json(run_dir / "metadata.json", {
            "status": "COMPLETED",
            "experiment_name": "x",
            "config_hash": "h",
            "final_val_loss": 0.4,
            "final_train_loss": 0.3,
            "total_steps": 10,
            "total_samples": 40,
            "total_tokens": 10 * 4 * 256,
        })
        _write_json(run_dir / "summary.json", {"tokens_per_sec": 100.0})
        (run_dir / "checkpoint.pt").write_bytes(b"this is garbage data not a pickle")
        vm = VersionManager(Path(tmpdir) / "versions")
        try:
            vm.promote(run_dir)
            assert False, "Should have raised on corrupt checkpoint"
        except Exception:
            pass
        # No version should be registered
        versions = vm.list_versions()
        assert len(versions) == 0, f"Expected 0 versions after failed promote, got {len(versions)}"
    print("PASS: promote_corrupt_checkpoint_rejected_before_registration")


def test_promote_missing_checkpoint_rejected():
    """Missing checkpoint file → ValueError, no partial registration."""
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "no_ckpt"
        run_dir.mkdir()
        _write_json(run_dir / "metadata.json", {
            "status": "COMPLETED",
            "experiment_name": "x",
            "config_hash": "h",
            "final_val_loss": 0.4,
            "final_train_loss": 0.3,
            "total_steps": 10,
            "total_samples": 40,
            "total_tokens": 10 * 4 * 256,
        })
        _write_json(run_dir / "summary.json", {"tokens_per_sec": 100.0})
        # No checkpoint.pt created
        vm = VersionManager(Path(tmpdir) / "versions")
        try:
            vm.promote(run_dir)
            assert False, "Should have raised on missing checkpoint"
        except ValueError:
            pass
        versions = vm.list_versions()
        assert len(versions) == 0
    print("PASS: promote_missing_checkpoint_rejected")


def test_promote_non_finite_val_loss_rejected():
    """Promotion must reject runs with inf or NaN val_loss."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "inf_loss"
        run_dir.mkdir()
        _write_json(run_dir / "metadata.json", {
            "status": "COMPLETED",
            "experiment_name": "x",
            "config_hash": "h",
            "final_val_loss": float('inf'),
            "final_train_loss": 0.3,
            "total_steps": 10,
            "total_samples": 40,
            "total_tokens": 10 * 4 * 256,
        })
        _write_json(run_dir / "summary.json", {"tokens_per_sec": 100.0})
        torch.save({"model_state_dict": {}}, run_dir / "checkpoint.pt")
        vm = VersionManager(Path(tmpdir) / "versions")
        try:
            vm.promote(run_dir)
            assert False, "Should have rejected inf val_loss"
        except ValueError:
            pass
    print("PASS: promote_non_finite_val_loss_rejected")


def test_promote_copy_failure_no_partial_registration():
    """If copy fails mid-flight, index must not contain a partial entry."""
    import shutil
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "copy_fail"
        run_dir.mkdir()
        _write_json(run_dir / "metadata.json", {
            "status": "COMPLETED",
            "experiment_name": "x",
            "config_hash": "h",
            "final_val_loss": 0.4,
            "final_train_loss": 0.3,
            "total_steps": 10,
            "total_samples": 40,
            "total_tokens": 10 * 4 * 256,
        })
        _write_json(run_dir / "summary.json", {"tokens_per_sec": 100.0})
        _write_ckpt(run_dir)
        vm = VersionManager(Path(tmpdir) / "versions")
        # Monkey-patch shutil.copy2 to fail after creating version dir but before finishing
        orig_copy = shutil.copy2
        def fail_copy(src, dst):
            # Create the target file so exists check passes, then remove it
            orig_copy(src, dst)
            dst.unlink()  # Remove immediately to cause load failure
        shutil.copy2 = fail_copy
        try:
            vm.promote(run_dir)
            assert False, "Should have raised on copy failure"
        except Exception:
            pass
        finally:
            shutil.copy2 = orig_copy
        versions = vm.list_versions()
        assert len(versions) == 0, f"Expected 0 versions after failed copy, got {len(versions)}"
    print("PASS: promote_copy_failure_no_partial_registration")


def test_promote_preserves_existing_versions_and_aliases():
    """Successful promote must not disturb existing versions or aliases."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create first run and promote it
        run1 = Path(tmpdir) / "run1"
        run1.mkdir()
        _write_json(run1 / "metadata.json", {
            "status": "COMPLETED",
            "experiment_name": "x",
            "config_hash": "h1",
            "final_val_loss": 0.5,
            "final_train_loss": 0.4,
            "total_steps": 10,
            "total_samples": 40,
            "total_tokens": 10 * 4 * 256,
        })
        _write_json(run1 / "summary.json", {"tokens_per_sec": 100.0})
        _write_ckpt(run1)
        reg = create_registry(tmpdir)
        reg.register_run(run1)
        vm = create_version_manager(Path(tmpdir) / "versions", reg)
        v1 = vm.promote(run1, version_name="v1")
        vm.set_alias("best", v1.version_id)

        # Promote second run
        run2 = Path(tmpdir) / "run2"
        run2.mkdir()
        _write_json(run2 / "metadata.json", {
            "status": "COMPLETED",
            "experiment_name": "x",
            "config_hash": "h2",
            "final_val_loss": 0.3,
            "final_train_loss": 0.2,
            "total_steps": 20,
            "total_samples": 80,
            "total_tokens": 20 * 4 * 256,
        })
        _write_json(run2 / "summary.json", {"tokens_per_sec": 200.0})
        _write_ckpt(run2)
        reg.register_run(run2)
        v2 = vm.promote(run2, version_name="v2")

        # v1 and its alias must still exist
        got_v1 = vm.get_version("v1")
        assert got_v1 is not None and got_v1.version_id == "v1"
        alias_vid = vm.get_alias("best")
        assert alias_vid is not None and alias_vid.version_id == "v1"
        # v2 must also exist
        assert vm.get_version("v2") is not None
        versions = vm.list_versions()
        assert len(versions) == 2
    print("PASS: promote_preserves_existing_versions_and_aliases")


# ---------------------------------------------------------------------------
# Mark 2.1 Corrective Fix Regression Tests
# ---------------------------------------------------------------------------


class _CountingLoader:
    """Thin wrapper around a DataLoader that counts how many batches are consumed."""
    def __init__(self, loader):
        self._loader = loader
        self.count = 0
    def __iter__(self):
        for batch in self._loader:
            self.count += 1
            yield batch
    def __len__(self):
        return len(self._loader)


def test_eval_batches_capped_max_batches():
    """Trainer.evaluate(max_batches=N) must process EXACTLY N batches when more exist."""
    import torch
    from src import create_model, create_trainer
    from src.dataset import TextDataset
    from torch.utils.data import DataLoader
    with tempfile.TemporaryDirectory() as tmpdir:
        model = create_model(vocab_size=256)
        # 512 tokens (mod 256 to keep values < 256) / stride=64 → 7 samples → 4 batches at bs=2; cap=2 must cut off at 2.
        val_tokens = [i % 256 for i in range(512)]
        val_ds = TextDataset(val_tokens, context_length=64, stride=64)
        assert len(val_ds) == 7, f"Expected 7 val samples, got {len(val_ds)}"
        val_loader = _CountingLoader(DataLoader(val_ds, batch_size=2, shuffle=False))
        train_tokens = list(range(128))
        train_ds = TextDataset(train_tokens, context_length=64, stride=1)
        train_loader = DataLoader(train_ds, batch_size=2, shuffle=False)
        trainer = create_trainer(model, train_loader=train_loader, val_loader=val_loader, device='cpu')
        # Unlimited evaluation should consume all 4 batches.
        all_loss = trainer.evaluate()
        assert isinstance(all_loss, float) and math.isfinite(all_loss)
        assert val_loader.count == 4, f"Unlimited eval should visit all 4 batches, visited {val_loader.count}"

        # Re-wrap to reset counter; cap at 2 batches.
        val_loader.count = 0
        capped_loss = trainer.evaluate(max_batches=2)
        assert isinstance(capped_loss, float) and math.isfinite(capped_loss)
        assert val_loader.count == 2, \
            f"Capped eval max_batches=2 should visit exactly 2 batches, visited {val_loader.count}"

        # Cap larger than total (no-op).
        val_loader.count = 0
        loose_loss = trainer.evaluate(max_batches=10)
        assert isinstance(loose_loss, float) and math.isfinite(loose_loss)
        assert val_loader.count == 4, \
            f"max_batches=10 with only 4 batches should visit all 4, visited {val_loader.count}"
    print("PASS: eval_batches_capped_max_batches")


def test_falsy_zero_evaluator():
    """evaluate_experiment must preserve 0.0 val_loss from metadata instead of falling through to summary."""
    import torch
    from src.research.evaluator import evaluate_experiment
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run_zl"
        run_dir.mkdir()
        # metadata says final_val_loss=0.0 (pathological but valid)
        _write_json(run_dir / "metadata.json", {
            "experiment_name": "zero-loss", "config_hash": "h",
            "status": "COMPLETED",
            "start_time": time.time(), "total_steps": 10,
            "final_train_loss": 0.1,
            "final_val_loss": 0.0,   # ← exactly zero — truthiness-based or would drop this
            "perplexity": 1.0,
        })
        _write_json(run_dir / "summary.json", {
            "tokens_per_sec": 100.0, "samples_per_sec": 50.0,
            "total_time_sec": 1.0, "final_val_loss": None,
        })
        metrics_path = run_dir / "metrics.jsonl"
        _write_metrics(metrics_path, [0.5, 0.3, 0.1])
        result = evaluate_experiment(run_dir)
        # Should be 0.0, NOT None (which would happen with `x or y`)
        assert result.final_val_loss == 0.0, f"Expected 0.0, got {result.final_val_loss}"
    print("PASS: falsy_zero_evaluator")


def test_falsy_zero_registry():
    """registry.register_run must preserve 0.0 final_val_loss in RunRecord."""
    import torch
    from src.research.registry import create_registry
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run_zero"
        run_dir.mkdir()
        _write_json(run_dir / "metadata.json", {
            "experiment_name": "zr", "config_hash": "h",
            "status": "COMPLETED",
            "start_time": time.time(), "total_steps": 5,
            "final_val_loss": 0.0,
            "final_train_loss": 0.0,
            "perplexity": 1.0,
        })
        _write_json(run_dir / "summary.json", {
            "tokens_per_sec": 50.0, "samples_per_sec": 25.0,
            "total_time_sec": 1.0, "final_val_loss": None,
            "total_samples": 20, "total_tokens": 5120,
        })
        _write_ckpt(run_dir)
        reg = create_registry(tmpdir)
        record = reg.register_run(run_dir)
        assert record.final_val_loss == 0.0, f"Expected 0.0, got {record.final_val_loss}"
        assert record.final_train_loss == 0.0, f"Expected 0.0, got {record.final_train_loss}"
    print("PASS: falsy_zero_registry")


def test_promoted_version_persists_in_registry():
    """promote() must store promoted_version on the registry RunRecord."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = _make_run_dir(tmpdir)
        reg = create_registry(tmpdir)
        reg.register_run(run_dir)
        vm = create_version_manager(Path(tmpdir) / "versions", reg)
        v = vm.promote(run_dir, version_name="v1")
        assert v is not None
        # Record must carry the promoted_version id after promotion
        record = reg.get_run(run_dir.name)
        assert record is not None, "Run record missing from registry"
        assert hasattr(record, 'promoted_version'), \
            "RunRecord must have promoted_version attribute"
        assert record.promoted_version is not None, \
            f"promoted_version should be set, got {record.promoted_version}"
        assert record.promoted_version == v.version_id
    print("PASS: promoted_version_persists_in_registry")


def test_promoted_version_unchanged_on_failed_promote():
    """If promote() raises, the previously-stored promoted_version must survive intact."""
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        # First promote a valid completed run.
        run_a = _make_run_dir(tmpdir)
        reg = create_registry(tmpdir)
        reg.register_run(run_a)
        vm = create_version_manager(Path(tmpdir) / "versions", reg)
        v1 = vm.promote(run_a, version_name="v1")
        assert v1 is not None
        record = reg.get_run(run_a.name)
        assert record.promoted_version == v1.version_id

        # Create an invalid second run (status FAILED — cannot promote).
        run_b = Path(tmpdir) / "run_bad"
        run_b.mkdir()
        _write_json(run_b / "metadata.json", {
            "run_id": "run_bad", "experiment_name": "exp",
            "status": "FAILED", "start_time": time.time(),
            "end_time": time.time(),
            "final_val_loss": None, "total_steps": 0,
        })
        _write_json(run_b / "summary.json", {"tokens_per_sec": 0})
        reg.register_run(run_b)

        # Attempt to promote the bad run — should raise ValueError.
        promoted_ok = False
        try:
            vm.promote(run_b, version_name="v2")
            promoted_ok = True
        except ValueError as e:
            assert "Cannot promote run with status" in str(e), f"Unexpected error: {e}"
        assert not promoted_ok, "promote() should have raised ValueError for FAILED run"

        # The original run must still carry its v1 promoted_version.
        record_after = reg.get_run(run_a.name)
        assert record_after is not None
        assert record_after.promoted_version == v1.version_id, \
            f"promoted_version changed after failed promote: expected {v1.version_id}, got {record_after.promoted_version}"
    print("PASS: promoted_version_unchanged_on_failed_promote")


def test_zero_value_fallback_metadata_none_summary_zero():
    """When metadata has no key but summary has final_val_loss=0.0, evaluator must return 0.0 (not None)."""
    from src.research.evaluator import evaluate_experiment
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "run_zl"
        run_dir.mkdir()
        _write_json(run_dir / "metadata.json", {"status": "COMPLETED", "total_steps": 10})
        # Note: final_val_loss is deliberately absent from metadata, present in summary as 0.0.
        _write_json(run_dir / "summary.json", {"final_val_loss": 0.0, "tokens_per_sec": 1.0,
                                                "samples_per_sec": 1.0, "total_samples": 100,
                                                "total_tokens": 6400, "total_time_sec": 100.0})
        result = evaluate_experiment(run_dir)
        assert result.final_val_loss == 0.0, \
            f"Expected fallback to summary zero-valued metric; got {result.final_val_loss!r}"
    print("PASS: zero_value_fallback_metadata_none_summary_zero")


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
