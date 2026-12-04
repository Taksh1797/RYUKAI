"""Tests for Mark 3.1: study manifest + deterministic sweep executor."""

import json
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.research.config import (
    ExperimentConfig, DatasetConfig, ModelConfig, TrainingConfig, EvaluationConfig,
)
from src.research.sweep import (
    SweepParam, SweepDefinition,
    generate_candidates, study_fingerprint,
    create_study, load_study, run_study, cancel_study, build_study_summary,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f)


def _make_text_file(dirpath: Path, name: str, text: str) -> str:
    p = dirpath / name
    p.write_text(text, encoding="utf-8")
    return str(p)


GOOD_TEXT = "hello world this is a test of the gpt model hello world again\n" * 100
BAD_TEXT = "tiny\n" * 3  # far too few tokens for block_size 64


def _tiny_config(tmpdir: Path, with_val: bool = True) -> ExperimentConfig:
    train = _make_text_file(tmpdir, "train.txt", GOOD_TEXT)
    val = _make_text_file(tmpdir, "val.txt", GOOD_TEXT[:400]) if with_val else None
    return ExperimentConfig(
        experiment_name="sweep-test",
        seed=7,
        dataset=DatasetConfig(train_path=train, validation_path=val),
        model=ModelConfig(n_layer=1, n_head=2, n_embd=64, block_size=64, dropout=0.0),
        training=TrainingConfig(max_steps=5, batch_size=2, num_threads=1, eval_interval=5),
        evaluation=EvaluationConfig(eval_interval=5, eval_batches=2),
    )


def _def_with(tmpdir: Path, params, **kw) -> SweepDefinition:
    return SweepDefinition(
        name="test-sweep",
        baseline=_tiny_config(tmpdir),
        params=[SweepParam(**p) for p in params],
        **kw,
    )


def _manifest_path(manifest) -> str:
    # runs_dir/studies/<study_id>.json
    return str(Path(manifest["study_id"]).parent / manifest["study_id"])


def _create(tmpdir: Path, params, **kw) -> tuple:
    d = _def_with(tmpdir, params, **kw)
    m = create_study(d, runs_dir=str(tmpdir / "runs"))
    mp = tmpdir / "runs" / "studies" / f'{m["study_id"]}.json'
    return m, str(mp)


def _isolation_params(tmpdir: Path) -> list:
    """c1 uses a too-short dataset (runtime failure), c2 uses the good one."""
    bad = _make_text_file(tmpdir, "bad.txt", BAD_TEXT)
    good = _make_text_file(tmpdir, "good.txt", GOOD_TEXT)
    return [{"name": "dataset.train_path", "type": "categorical", "values": [bad, good]}]


# ===========================================================================
# Candidate generation
# ===========================================================================

def test_sweep_generates_categorical_grid_lexicographic(tmp_path):
    params = [
        {"name": "model.n_layer", "type": "categorical", "values": [1, 2]},
        {"name": "training.learning_rate", "type": "categorical", "values": [1e-3, 1e-4]},
    ]
    cands = generate_candidates(_def_with(tmp_path, params))
    assert len(cands) == 4
    got = [(c["config"]["model"]["n_layer"], c["config"]["training"]["learning_rate"]) for c in cands]
    assert got == [(1, 1e-3), (1, 1e-4), (2, 1e-3), (2, 1e-4)]


def test_sweep_generates_valid_configs_from_log_uniform(tmp_path):
    params = [{"name": "training.learning_rate", "type": "log_uniform",
               "values": {"low": -4, "high": -2, "samples": 5}}]
    cands = generate_candidates(_def_with(tmp_path, params))
    assert len(cands) == 5
    lrs = [c["config"]["training"]["learning_rate"] for c in cands]
    assert lrs[0] == 1e-4          # bounds inclusive on the exponent
    assert lrs[-1] == 1e-2
    for lr in lrs:
        assert 1e-4 <= lr <= 1e-2
        # every generated config passes the validation gate
        ExperimentConfig.from_dict(cands[0]["config"])


def test_sweep_generates_integer_range_values(tmp_path):
    params = [{"name": "model.n_layer", "type": "integer_range",
               "values": {"low": 1, "high": 4, "step": 2}}]
    cands = generate_candidates(_def_with(tmp_path, params))
    assert [c["config"]["model"]["n_layer"] for c in cands] == [1, 3]


def test_sweep_zero_params_single_candidate(tmp_path):
    cands = generate_candidates(_def_with(tmp_path, []))
    assert len(cands) == 1
    assert cands[0]["config_hash"] == _tiny_config(tmp_path).config_hash()


def test_sweep_stable_candidate_order_regenerated(tmp_path):
    params = [
        {"name": "model.n_layer", "type": "categorical", "values": [1, 2]},
        {"name": "training.learning_rate", "type": "categorical", "values": [1e-3, 1e-4]},
    ]
    d = _def_with(tmp_path, params)
    first = [c["config_hash"] for c in generate_candidates(d)]
    second = [c["config_hash"] for c in generate_candidates(d)]
    assert first == second
    assert len(set(first)) == 4


def test_sweep_fingerprint_deterministic_and_seed_sensitive(tmp_path):
    d1 = _def_with(tmp_path, [], seed=11)
    d2 = _def_with(tmp_path, [], seed=11)
    d3 = _def_with(tmp_path, [], seed=12)
    assert study_fingerprint(d1) == study_fingerprint(d2)
    assert study_fingerprint(d1) != study_fingerprint(d3)
    assert len(study_fingerprint(d1)) == 64


def test_sweep_create_study_unique_ids_shared_fingerprint(tmp_path):
    m1, _ = _create(tmp_path, [])
    m2, _ = _create(tmp_path, [])
    assert m1["study_id"] != m2["study_id"]
    assert m1["study_fingerprint"] == m2["study_fingerprint"]
    assert m1["candidates"][0]["candidate_id"] == "cand_001"
    assert m1["candidates"][0]["config_hash"] == m2["candidates"][0]["config_hash"]


def test_sweep_dedups_duplicate_configs(tmp_path):
    params = [{"name": "model.n_layer", "type": "categorical", "values": [1, 1, 2]}]
    cands = generate_candidates(_def_with(tmp_path, params))
    assert len(cands) == 2  # duplicate n_layer=1 collapsed, first occurrence kept
    assert cands[0]["config"]["model"]["n_layer"] == 1
    assert cands[1]["config"]["model"]["n_layer"] == 2


def test_sweep_max_candidates_cap(tmp_path):
    params = [
        {"name": "model.n_layer", "type": "categorical", "values": [1, 2]},
        {"name": "training.learning_rate", "type": "categorical", "values": [1e-3, 1e-4, 3e-4, 3e-5]},
    ]
    cands = generate_candidates(_def_with(tmp_path, params, max_candidates=5))
    assert len(cands) == 5


def test_sweep_rejects_invalid_config_before_execution(tmp_path):
    params = [{"name": "training.learning_rate", "type": "categorical", "values": [-1.0]}]
    d = _def_with(tmp_path, params)
    try:
        generate_candidates(d)
        raise AssertionError("invalid config accepted")
    except ValueError:
        pass
    # no manifest, no runs created
    assert not (tmp_path / "runs").exists()


# ===========================================================================
# Execution
# ===========================================================================

def test_sweep_executes_all_candidates_sequentially(tmp_path):
    params = [{"name": "model.n_layer", "type": "categorical", "values": [1, 2]}]
    m, mp = _create(tmp_path, params)
    result = run_study(mp)
    assert result["status"] == "completed"
    for c in result["candidates"]:
        assert c["status"] == "completed"
        run_dir = tmp_path / "runs" / c["run_id"]
        assert (run_dir / "summary.json").exists()
        assert c["retry_count"] == 0


def test_sweep_failure_isolation_continues_sweep(tmp_path):
    m, mp = _create(tmp_path, _isolation_params(tmp_path))
    result = run_study(mp)
    c1, c2 = result["candidates"]
    assert c1["status"] == "failed"       # too-short dataset
    assert c2["status"] == "completed"    # sweep continued past the failure
    assert c2["run_id"] is not None


def test_sweep_reload_reuses_completed_candidates(tmp_path):
    params = [{"name": "model.n_layer", "type": "categorical", "values": [1, 2]}]
    m, mp = _create(tmp_path, params)
    first = run_study(mp)
    c1_run = first["candidates"][0]["run_id"]
    # Simulate an interruption before cand_002
    m2 = load_study(mp)
    m2["candidates"][1].update({"status": "interrupted", "run_id": None})
    m2["status"] = "interrupted"
    _write_json(Path(mp), m2)
    result = run_study(mp)
    assert result["candidates"][0]["run_id"] == c1_run   # reused, not re-executed
    assert result["candidates"][1]["run_id"] is not None
    assert result["status"] == "completed"


def test_sweep_retry_increments_count_and_preserves_artifacts(tmp_path):
    params = _isolation_params(tmp_path)
    m, mp = _create(tmp_path, params, max_retries=1)

    r1 = run_study(mp)
    c1 = r1["candidates"][0]
    assert c1["status"] == "failed" and c1["retry_count"] == 0
    attempt1_dir = (tmp_path / "runs" / c1["run_id"])
    assert (attempt1_dir / "metadata.json").exists()

    r2 = run_study(mp)  # retry in declaration order
    c1 = r2["candidates"][0]
    assert c1["status"] == "failed"
    assert c1["retry_count"] == 1
    assert c1["run_id"] != attempt1_dir.name      # new run dir, old artifacts intact
    assert attempt1_dir.exists()

    r3 = run_study(mp)  # retry_count >= max_retries -> terminal, not re-executed
    c1 = r3["candidates"][0]
    assert c1["status"] == "failed"
    assert c1["retry_count"] == 1
    assert r3["candidates"][1]["status"] == "completed"  # untouched winner reused


def test_sweep_stale_running_record_marked_interrupted(tmp_path):
    m, mp = _create(tmp_path, [])
    _write_json(tmp_path / "runs" / "stale123" / "metadata.json",
                {"run_id": "stale123", "status": "RUNNING"})
    result = run_study(mp)
    assert result["status"] == "completed"
    stale = json.loads((tmp_path / "runs" / "stale123" / "metadata.json").read_text())
    assert stale["status"] == "interrupted"
    assert stale["error"] == "stale-running-record-detected-on-reload"


def test_sweep_max_runs_budget_halts_study(tmp_path):
    params = [{"name": "model.n_layer", "type": "categorical", "values": [1, 2]}]
    m, mp = _create(tmp_path, params, max_runs=1)
    result = run_study(mp)
    assert result["candidates"][0]["status"] == "completed"
    assert result["candidates"][1]["status"] == "pending"
    assert result["status"] == "interrupted"


def test_sweep_max_total_time_budget_halts_study(tmp_path, monkeypatch):
    import src.research.sweep as sweep_mod
    params = [{"name": "model.n_layer", "type": "categorical", "values": [1, 2]}]
    m, mp = _create(tmp_path, params, max_total_time_sec=5.0)

    # Scripted clock: start=0.0, cand0 check=2.0 (<5, executes),
    # cand1 check=10.0 (>=5, halt). Only the sweep module sees the fake.
    times = iter([0.0, 2.0, 10.0, 10.0, 10.0])
    monkeypatch.setattr(sweep_mod, "time",
                       types.SimpleNamespace(time=lambda: next(times)))

    result = run_study(mp)
    assert result["candidates"][0]["status"] == "completed"
    assert result["candidates"][0]["run_id"] is not None
    assert result["candidates"][1]["status"] == "pending"
    assert result["candidates"][1]["run_id"] is None
    assert result["status"] == "interrupted"

    # Manifest on disk stays consistent: reload and check summary/counts.
    reloaded = load_study(mp)
    assert reloaded["status"] == "interrupted"
    assert reloaded["candidates"][1]["status"] == "pending"
    s = reloaded["summary"]
    assert s["counts"]["completed"] == 1
    assert s["counts"]["pending"] == 1
    assert s["counts"]["failed"] == 0


def test_sweep_summary_preserves_falsy_zero(tmp_path):
    runs = tmp_path / "runs"
    fake_summary = {"final_val_loss": 0.0, "perplexity": 0.0, "tokens_per_sec": 0.0}
    _write_json(runs / "fake01" / "summary.json", fake_summary)
    manifest = {
        "study_id": "swp_fake",
        "candidates": [
            {"candidate_id": "cand_001", "config_hash": "x", "run_id": "fake01",
             "status": "completed", "retry_count": 0, "promoted_version": None},
        ],
        "status": "completed",
    }
    summary = build_study_summary(manifest, str(runs))
    entry = summary["results"][0]
    assert entry["final_val_loss"] is not None and entry["final_val_loss"] == 0.0
    assert entry["tokens_per_sec"] == 0.0
    assert summary["counts"]["failed"] == 0      # zero serialized, not omitted


def test_sweep_cancel_stops_further_execution(tmp_path):
    m, mp = _create(tmp_path, [])
    cancel_study(mp)
    assert load_study(mp)["status"] == "cancelled"
    try:
        run_study(mp)
        raise AssertionError("ran a cancelled study")
    except ValueError:
        pass


# ===========================================================================
# CLI
# ===========================================================================

def test_sweep_cli_corrupt_manifest_clean_error(tmp_path, monkeypatch):
    import src.research.cli as cli
    runs = tmp_path / "runs"
    (runs / "studies").mkdir(parents=True)
    (runs / "studies" / "corrupt.json").write_text("{not json!!")

    for sub in ("run", "inspect", "cancel"):
        monkeypatch.setattr(sys, "argv", [
            "ryukai", "--runs-dir", str(runs), "study", sub, "corrupt",
        ])
        assert cli.main() == 1, f"study {sub} on corrupt manifest must exit 1, not raise"


def test_sweep_cli_create_run_inspect(tmp_path, monkeypatch, capsys):
    import src.research.cli as cli

    runs = tmp_path / "runs"
    baseline = _tiny_config(tmp_path)
    cfg_path = tmp_path / "baseline.json"
    _write_json(cfg_path, baseline.to_dict())
    sweep_path = tmp_path / "sweep.json"
    _write_json(sweep_path, {
        "name": "cli-sweep", "seed": 5,
        "params": [{"name": "model.n_layer", "type": "categorical", "values": [1]}],
    })

    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(runs), "study", "create",
        "--baseline", str(cfg_path), "--sweep", str(sweep_path),
    ])
    assert cli.main() == 0
    studies = sorted((runs / "studies").iterdir())
    assert len(studies) == 1

    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(runs), "study", "run", studies[0].name,
    ])
    assert cli.main() == 0

    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(runs), "study", "inspect", studies[0].name,
    ])
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "swp_" in out and "completed" in out
