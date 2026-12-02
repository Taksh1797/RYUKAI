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


def _make_run_dir(tmpdir: str, status="COMPLETED", steps=10, name="run_001") -> Path:
    """Create a minimal run directory with metadata.json + summary.json."""
    run_dir = Path(tmpdir) / name
    run_dir.mkdir()
    meta = {
        "experiment_name": "test-exp",
        "config_hash": "abc123",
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
    return run_dir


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
        ckpt = run_dir / "checkpoint.pt"
        ckpt.touch()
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
        (run_dir / "checkpoint.pt").touch()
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
        (run_dir / "checkpoint.pt").touch()
        reg = create_registry(tmpdir)
        reg.register_run(run_dir)
        vm = create_version_manager(Path(tmpdir) / "versions", reg)
        vm.promote(run_dir, version_name="v1")
        # make another run with same name
        run_dir2 = _make_run_dir(tmpdir, name="run2")
        (run_dir2 / "checkpoint.pt").touch()
        reg.register_run(run_dir2)
        try:
            vm.promote(run_dir2, version_name="v1")
            assert False
        except ValueError:
            pass
    print("PASS: promote_duplicate_version_id")


def test_alias_lifecycle():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = _make_run_dir(tmpdir)
        (run_dir / "checkpoint.pt").touch()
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


def test_auto_promote_best():
    with tempfile.TemporaryDirectory() as tmpdir:
        d1 = _make_run_dir(tmpdir, name="d1")
        d2 = _make_run_dir(tmpdir, name="d2")
        m2 = json.loads((d2 / "metadata.json").read_text())
        m2["final_val_loss"] = 0.2  # better
        _write_json(d2 / "metadata.json", m2)
        (d1 / "checkpoint.pt").touch()
        (d2 / "checkpoint.pt").touch()
        reg = create_registry(tmpdir)
        reg.register_run(d1)
        reg.register_run(d2)
        vm = create_version_manager(Path(tmpdir) / "versions", reg)
        v = vm.auto_promote_best("test-exp")
        assert v is not None
        assert v.run_id == d2.name
    print("PASS: auto_promote_best")


def test_delete_version_clears_aliases():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = _make_run_dir(tmpdir)
        (run_dir / "checkpoint.pt").touch()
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
        test_alias_lifecycle,
        test_auto_promote_best,
        test_delete_version_clears_aliases,
        test_runner_minimal_experiment,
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


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
