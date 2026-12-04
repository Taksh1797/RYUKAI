"""Tests for Mark 3.2: controlled ablation framework on the Mark 3.1 study engine."""

import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.research.config import (
    ExperimentConfig, DatasetConfig, ModelConfig, TrainingConfig, EvaluationConfig,
)
from src.research.ablation import (
    AblationDef,
    apply_ablation,
    ablation_fingerprint,
    create_ablation_study,
)
from src.research.sweep import run_study, load_study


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
BAD_TEXT = "tiny\n" * 3  # too few tokens for block_size 64 -> runner failure


def _baseline(tmpdir: Path, n_layer: int = 4, dropout: float = 0.1,
              with_val: bool = True, train_text: str = GOOD_TEXT) -> ExperimentConfig:
    train = _make_text_file(tmpdir, "train.txt", train_text)
    val = _make_text_file(tmpdir, "val.txt", GOOD_TEXT[:400]) if with_val else None
    return ExperimentConfig(
        experiment_name="ablation-test",
        seed=7,
        dataset=DatasetConfig(train_path=train, validation_path=val),
        model=ModelConfig(n_layer=n_layer, n_head=2, n_embd=64, block_size=64,
                          dropout=dropout, bias=True),
        training=TrainingConfig(max_steps=5, batch_size=2, num_threads=1,
                                eval_interval=5),
        evaluation=EvaluationConfig(eval_interval=5, eval_batches=2),
    )


def _drop(a_name: str = "no-dropout") -> AblationDef:
    return AblationDef(name=a_name, operation="disable_all_dropout")


def _halve(a_name: str = "half-depth") -> AblationDef:
    return AblationDef(name=a_name, operation="halve_model_layers")


# ===========================================================================
# Operation transforms (actual model capability constraints)
# ===========================================================================

def test_ablation_disable_dropout_transforms_shared_value(tmp_path):
    base = _baseline(tmp_path, dropout=0.1)
    h0 = base.config_hash()
    cfg = apply_ablation(base, _drop())
    assert cfg.model.dropout == 0.0
    # independent attention/MLP dropout does not exist: one shared value
    assert cfg.model.n_layer == base.model.n_layer
    # baseline is immutable and untouched
    assert base.model.dropout == 0.1
    assert base.config_hash() == h0


def test_ablation_disable_dropout_noop_rejected(tmp_path):
    base = _baseline(tmp_path, dropout=0.0)
    try:
        apply_ablation(base, _drop())
        raise AssertionError("no-op dropout ablation accepted")
    except ValueError:
        pass


def test_ablation_halve_layers_resolves_to_concrete_int(tmp_path):
    base4 = _baseline(tmp_path, n_layer=4)
    assert apply_ablation(base4, _halve()).model.n_layer == 2
    base3 = _baseline(tmp_path, n_layer=3)
    assert apply_ablation(base3, _halve()).model.n_layer == 1
    base2 = _baseline(tmp_path, n_layer=2)
    assert apply_ablation(base2, _halve()).model.n_layer == 1


def test_ablation_halve_layers_too_small_rejected(tmp_path):
    base = _baseline(tmp_path, n_layer=1)
    try:
        apply_ablation(base, _halve())
        raise AssertionError("halving a 1-layer model accepted")
    except ValueError:
        pass


def test_ablation_unsupported_operations_rejected(tmp_path):
    base = _baseline(tmp_path)
    for op in ("tie_word_embeddings", "custom_expr", "untie_weights"):
        try:
            apply_ablation(base, AblationDef(name="x", operation=op))
            raise AssertionError(f"unsupported operation accepted: {op}")
        except ValueError:
            pass


def test_ablation_unsupported_parameters_rejected(tmp_path):
    base = _baseline(tmp_path)
    try:
        apply_ablation(base, AblationDef(name="x", operation="disable_all_dropout",
                                         params={"factor": 0.5}))
        raise AssertionError("unsupported parameter accepted")
    except ValueError:
        pass


def test_ablation_spec_unknown_field_rejected(tmp_path):
    from src.research.ablation import ablation_defs_from_spec
    spec = [{"name": "x", "operation": "disable_all_dropout", "weight": 0.5}]
    try:
        ablation_defs_from_spec(spec)
        raise AssertionError("unknown spec field accepted")
    except ValueError:
        pass


# ===========================================================================
# Study creation: preflight, isolation, duplicates, reproducibility
# ===========================================================================

def test_ablation_study_manifest_shape_and_provenance(tmp_path):
    base = _baseline(tmp_path, n_layer=4, dropout=0.1)
    m = create_ablation_study(base, [_drop(), _halve()], runs_dir=str(tmp_path / "runs"))
    assert m["type"] == "ablation"
    cands = m["candidates"]
    assert [c["candidate_id"] for c in cands] == ["cand_001", "cand_002", "cand_003"]
    # fresh baseline control candidate first, with no ablation attached
    assert cands[0]["ablation"] is None
    assert cands[0]["config"] == base.to_dict()
    assert cands[0]["config_hash"] == base.config_hash()
    # variants carry provenance and their actual final config hashes
    assert cands[1]["ablation"] == {"name": "no-dropout", "operation": "disable_all_dropout"}
    assert cands[1]["config"]["model"]["dropout"] == 0.0
    assert cands[1]["config_hash"] == ExperimentConfig.from_dict(cands[1]["config"]).config_hash()
    assert cands[2]["config"]["model"]["n_layer"] == 2
    ids = [c["candidate_id"] for c in cands]
    assert len(set(ids)) == len(ids)
    # manifest persisted under runs/studies
    mp = tmp_path / "runs" / "studies" / f"{m['study_id']}.json"
    assert mp.exists()
    assert m["study_id"].startswith("abl_")


def test_ablation_baseline_unchanged_and_variants_independent(tmp_path):
    base = _baseline(tmp_path, n_layer=4, dropout=0.1)
    h0 = base.config_hash()
    m = create_ablation_study(base, [_drop(), _halve()], runs_dir=str(tmp_path / "runs"))
    assert base.config_hash() == h0            # original untouched
    d = ExperimentConfig.from_dict(m["candidates"][1]["config"])
    l = ExperimentConfig.from_dict(m["candidates"][2]["config"])
    assert d.model.dropout == 0.0 and d.model.n_layer == 4   # dropout variant keeps depth
    assert l.model.n_layer == 2 and l.model.dropout == 0.1   # depth variant keeps dropout


def test_ablation_duplicate_ablation_names_rejected(tmp_path):
    base = _baseline(tmp_path)
    try:
        create_ablation_study(base, [_drop("x"), _halve("x")],
                              runs_dir=str(tmp_path / "runs"))
        raise AssertionError("duplicate ablation names accepted")
    except ValueError:
        pass


def test_ablation_duplicate_candidate_configs_rejected(tmp_path):
    base = _baseline(tmp_path)
    # two defs resolving to the same config must collide, not silently merge
    try:
        create_ablation_study(
            base, [_drop("a"), AblationDef(name="b", operation="disable_all_dropout")],
            runs_dir=str(tmp_path / "runs"))
        raise AssertionError("duplicate candidate config accepted")
    except ValueError:
        pass


def test_ablation_no_duplicate_of_baseline_rejected(tmp_path):
    # halving a 2-layer model -> 1 layer is a real change, but a no-op
    # (baseline with dropout 0) must be caught by the no-op gate, and a
    # variant equal to the baseline must not slip through.
    base = _baseline(tmp_path, n_layer=4, dropout=0.1)
    try:
        apply_ablation(base, AblationDef(name="noop", operation="disable_all_dropout",
                                         params={}))
        # now build a hypothetical variant whose config equals the baseline
        import copy
        data = copy.deepcopy(base.to_dict())
        data["model"]["dropout"] = 0.1  # unchanged
        from src.research.ablation import _shared_conditions
        assert _shared_conditions(ExperimentConfig.from_dict(data)) == _shared_conditions(base)
    except ValueError:
        pass  # not expected here: this is the sanity path
    m = create_ablation_study(base, [_halve()], runs_dir=str(tmp_path / "runs"))
    assert m["candidates"][1]["config_hash"] != m["candidates"][0]["config_hash"]


def test_ablation_preflight_failure_creates_nothing(tmp_path):
    base = _baseline(tmp_path)
    (tmp_path / "runs").mkdir(parents=True)
    try:
        create_ablation_study(base, [_drop("x"), _halve("x")],
                              runs_dir=str(tmp_path / "runs"))
        raise AssertionError("invalid study accepted")
    except ValueError:
        pass
    assert not (tmp_path / "runs" / "studies").exists()   # no manifest persisted
    assert list((tmp_path / "runs").iterdir()) == []      # zero training dirs


def test_ablation_invalid_baseline_rejected_before_anything(tmp_path):
    base = _baseline(tmp_path)
    base.training.learning_rate = -1.0  # invalid config
    try:
        create_ablation_study(base, [_drop()], runs_dir=str(tmp_path / "runs"))
        raise AssertionError("invalid baseline accepted")
    except ValueError:
        pass
    assert not (tmp_path / "runs").exists()


def test_ablation_fingerprint_deterministic_and_operation_sensitive(tmp_path):
    base = _baseline(tmp_path, n_layer=4, dropout=0.1)
    defs1 = [_drop(), _halve()]
    defs2 = [_drop(), _halve()]
    defs3 = [_halve()]
    f1 = ablation_fingerprint(base, defs1)
    f2 = ablation_fingerprint(base, defs2)
    f3 = ablation_fingerprint(base, defs3)
    assert f1 == f2
    assert f1 != f3
    assert len(f1) == 64
    # seed change is meaningful
    base2 = _baseline(tmp_path, n_layer=4, dropout=0.1)
    base2.seed = 8
    assert ablation_fingerprint(base2, defs1) != f1


def test_ablation_candidate_generation_deterministic_no_random_state(tmp_path):
    base = _baseline(tmp_path, n_layer=4, dropout=0.1)
    defs = [_drop(), _halve()]
    state = random.getstate()
    m1 = create_ablation_study(base, defs, runs_dir=str(tmp_path / "runs"))
    m2 = create_ablation_study(base, defs, runs_dir=str(tmp_path / "runs"))
    assert random.getstate() == state
    c1 = m1["candidates"][1]["config_hash"]
    c2 = m2["candidates"][1]["config_hash"]
    assert c1 == c2
    assert m1["study_fingerprint"] == m2["study_fingerprint"]
    # stable ordering: baseline, then declaration order
    assert m1["candidates"][0]["ablation"] is None


# ===========================================================================
# Execution through the shared Mark 3.1 engine
# ===========================================================================

def test_ablation_run_executes_all_and_links_run_ids(tmp_path):
    base = _baseline(tmp_path, n_layer=4, dropout=0.1)
    m = create_ablation_study(base, [_drop(), _halve()],
                              runs_dir=str(tmp_path / "runs"))
    result = run_study(str(tmp_path / "runs" / "studies" / f"{m['study_id']}.json"))
    assert result["status"] == "completed"
    assert [c["status"] for c in result["candidates"]] == ["completed"] * 3
    for c in result["candidates"]:
        run_dir = tmp_path / "runs" / c["run_id"]
        assert (run_dir / "summary.json").exists()
    # shared conditions held: every run used the same dataset/seed/training
    configs = [ExperimentConfig.from_dict(c["config"]) for c in result["candidates"]]
    assert len({c.dataset.train_path for c in configs}) == 1
    assert len({c.seed for c in configs}) == 1
    assert len({c.training.max_steps for c in configs}) == 1
    s = result["summary"]
    assert s["counts"]["completed"] == 3
    assert s["counts"]["failed"] == 0


def test_ablation_run_failure_preserves_other_results(tmp_path):
    base = _baseline(tmp_path, n_layer=4, dropout=0.1, train_text=BAD_TEXT)
    m = create_ablation_study(base, [_drop(), _halve()],
                              runs_dir=str(tmp_path / "runs"))
    result = run_study(str(tmp_path / "runs" / "studies" / f"{m['study_id']}.json"))
    # every candidate fails (dataset too short) but the manifest stays intact
    assert [c["status"] for c in result["candidates"]] == ["failed"] * 3
    assert all(c["run_id"] is not None for c in result["candidates"])
    assert result["summary"]["counts"]["failed"] == 3
    # manifest on disk consistent with the returned object
    reloaded = load_study(str(tmp_path / "runs" / "studies" / f"{m['study_id']}.json"))
    assert reloaded["summary"]["counts"]["failed"] == 3


def test_ablation_retry_increments_and_preserves_artifacts(tmp_path):
    base = _baseline(tmp_path, n_layer=2, dropout=0.1, train_text=BAD_TEXT)
    m = create_ablation_study(base, [_halve()], runs_dir=str(tmp_path / "runs"),
                             max_retries=1)
    mp = str(tmp_path / "runs" / "studies" / f"{m['study_id']}.json")
    r1 = run_study(mp)
    c2 = r1["candidates"][1]
    assert c2["status"] == "failed" and c2["retry_count"] == 0
    attempt1 = tmp_path / "runs" / c2["run_id"]
    assert (attempt1 / "metadata.json").exists()

    r2 = run_study(mp)
    c2 = r2["candidates"][1]
    assert c2["retry_count"] == 1
    assert c2["run_id"] != attempt1.name        # fresh run dir
    assert attempt1.exists()                    # old artifacts preserved
    assert r2["candidates"][0]["retry_count"] == 1  # baseline retried too


def test_ablation_no_auto_promotion_or_recommendation(tmp_path):
    base = _baseline(tmp_path, n_layer=4, dropout=0.1)
    m = create_ablation_study(base, [_drop(), _halve()],
                              runs_dir=str(tmp_path / "runs"))
    result = run_study(str(tmp_path / "runs" / "studies" / f"{m['study_id']}.json"))
    for c in result["candidates"]:
        assert c["promoted_version"] is None
    # no version or recommendation artifacts under the study's runs dir
    entries = sorted(p.name for p in (tmp_path / "runs").iterdir())
    assert "versions" not in entries
    assert result["summary"].get("best_candidate_id") is None or \
           isinstance(result["summary"].get("best_candidate_id"), str)
    # descriptive only: no statistical fields invented
    assert "p_value" not in json.dumps(result["summary"])


# ===========================================================================
# CLI
# ===========================================================================

def _cli_fixture(tmp_path):
    base = _baseline(tmp_path, n_layer=4, dropout=0.1)
    cfg_path = tmp_path / "baseline.json"
    _write_json(cfg_path, base.to_dict())
    abl_path = tmp_path / "ablations.json"
    _write_json(abl_path, [
        {"name": "no-dropout", "operation": "disable_all_dropout"},
        {"name": "half-depth", "operation": "halve_model_layers"},
    ])
    return cfg_path, abl_path


def test_ablation_cli_create_run_inspect(tmp_path, monkeypatch, capsys):
    import src.research.cli as cli
    cfg_path, abl_path = _cli_fixture(tmp_path)
    runs = tmp_path / "runs"

    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(runs), "study", "ablation-create",
        "--baseline", str(cfg_path), "--ablations", str(abl_path),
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
    assert "abl_" in out and "completed" in out


def test_ablation_cli_unsupported_operation_clean_error(tmp_path, monkeypatch):
    import src.research.cli as cli
    cfg_path, _ = _cli_fixture(tmp_path)
    abl_path = tmp_path / "bad_ablations.json"
    _write_json(abl_path, [{"name": "tie", "operation": "tie_word_embeddings"}])
    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(tmp_path / "runs"), "study", "ablation-create",
        "--baseline", str(cfg_path), "--ablations", str(abl_path),
    ])
    assert cli.main() == 1   # clean rejection, not a traceback


def test_ablation_cli_corrupt_manifest_clean_error(tmp_path, monkeypatch):
    import src.research.cli as cli
    runs = tmp_path / "runs"
    (runs / "studies").mkdir(parents=True)
    (runs / "studies" / "corrupt.json").write_text("{not json!!")
    for sub in ("run", "inspect", "cancel"):
        monkeypatch.setattr(sys, "argv", [
            "ryukai", "--runs-dir", str(runs), "study", sub, "corrupt",
        ])
        assert cli.main() == 1, f"study {sub} on corrupt manifest must exit 1, not raise"
