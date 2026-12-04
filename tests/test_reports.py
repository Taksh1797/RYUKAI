"""Tests for Mark 3.3: comparative research reports (JSON + Markdown)."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.research.config import (
    ExperimentConfig, DatasetConfig, ModelConfig, TrainingConfig, EvaluationConfig,
)
from src.research.sweep import SweepDefinition, SweepParam, create_study, run_study
from src.research.ablation import AblationDef, create_ablation_study
from src.research.reports import generate_report


# ---------------------------------------------------------------------------
# Helpers (same conventions as test_candidate_selection.py)
# ---------------------------------------------------------------------------

GOOD_TEXT = "hello world this is a test of the gpt model hello world again\n" * 100
BAD_TEXT = "tiny\n" * 3
LAYER_PARAMS = [{"name": "model.n_layer", "type": "categorical", "values": [1, 2]}]


def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)


def _text_file(dirpath: Path, name: str, text: str) -> str:
    p = dirpath / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def _cfg(tmp_path: Path, n_layer: int = 1, dropout: float = 0.0) -> ExperimentConfig:
    train = _text_file(tmp_path, "train.txt", GOOD_TEXT)
    val = _text_file(tmp_path, "val.txt", GOOD_TEXT[:400])
    return ExperimentConfig(
        experiment_name="rep-test",
        seed=7,
        dataset=DatasetConfig(train_path=train, validation_path=val),
        model=ModelConfig(n_layer=n_layer, n_head=2, n_embd=64, block_size=64,
                          dropout=dropout, bias=True),
        training=TrainingConfig(max_steps=5, batch_size=2, num_threads=1,
                                eval_interval=5),
        evaluation=EvaluationConfig(eval_interval=5, eval_batches=2),
    )


def _sweep(tmp_path: Path, params, execute: bool = True):
    d = SweepDefinition(name="rep-test", baseline=_cfg(tmp_path),
                        params=[SweepParam(**p) for p in params], seed=7)
    rd = str(tmp_path / "runs")
    m = create_study(d, runs_dir=rd)
    mp = str(Path(rd) / "studies" / f"{m['study_id']}.json")
    if execute:
        run_study(mp)
    return m, mp, rd


def _ablation(tmp_path: Path, execute: bool = True):
    base = _cfg(tmp_path, n_layer=4, dropout=0.1)
    defs = [AblationDef("no-dropout", "disable_all_dropout"),
            AblationDef("half-depth", "halve_model_layers")]
    rd = str(tmp_path / "runs")
    m = create_ablation_study(base, defs, runs_dir=rd)
    mp = str(Path(rd) / "studies" / f"{m['study_id']}.json")
    if execute:
        run_study(mp)
    return m, mp, rd


def _isolation_params(tmp_path: Path):
    bad = _text_file(tmp_path, "bad.txt", BAD_TEXT)
    good = _text_file(tmp_path, "good.txt", GOOD_TEXT)
    return [{"name": "dataset.train_path", "type": "categorical",
             "values": [bad, good]}]


REPORT_KEYS = {"schema_version", "study_id", "study_fingerprint", "generated_at",
               "study_status", "selection", "evidence_status",
               "experimental_conditions", "baseline", "candidate_results",
               "ranked_candidates", "ineligible_candidates", "limitations"}


# ===========================================================================
# Artifact creation and JSON schema
# ===========================================================================

def test_report_creates_versioned_json_and_markdown(tmp_path):
    m, mp, rd = _sweep(tmp_path, LAYER_PARAMS)
    out = generate_report(mp, "final_val_loss")
    jp, mdp = out["json_path"], out["md_path"]
    assert jp.exists() and mdp.exists()
    assert jp.parent.name == "reports"
    assert jp.parent == Path(rd) / "reports"
    assert jp.name == f"{m['study_id']}_report.json"
    assert mdp.name == f"{m['study_id']}_report.md"
    data = json.loads(jp.read_text())
    assert set(data) == REPORT_KEYS
    assert data["schema_version"] == 1
    assert data["study_id"] == m["study_id"]
    assert data["study_fingerprint"] == m["study_fingerprint"]
    assert data["study_status"] == "completed"
    assert data["evidence_status"] == "DESCRIPTIVE_ONLY"
    assert len(data["ranked_candidates"]) == 2
    assert data["ineligible_candidates"] == []
    assert data["baseline"]["available"] is False
    md = mdp.read_text()
    for section in ("Executive summary", "Experimental conditions", "Candidates",
                    "Ranking", "Eligibility", "Baseline", "Limitations",
                    "Recommendation"):
        assert section in md, f"missing markdown section: {section}"


def test_report_markdown_safety_statement(tmp_path):
    _, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    md = generate_report(mp, "final_val_loss")["md_path"].read_text()
    low = md.lower()
    assert "descriptive" in low
    assert "no automatic promotion" in low
    assert "human" in low
    # no positive scientific claims, ever
    assert "statistically superior" not in low
    assert "proven" not in low


# ===========================================================================
# Determinism and read-only behavior
# ===========================================================================

def test_report_deterministic_ordering_and_stable_regeneration(tmp_path):
    m, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    d1 = generate_report(mp, "final_val_loss")["report"]
    d2 = generate_report(mp, "final_val_loss")["report"]
    for key in ("candidate_results", "ranked_candidates",
                "ineligible_candidates", "selection", "baseline",
                "experimental_conditions"):
        assert d1[key] == d2[key], f"non-deterministic report field: {key}"
    # candidate_results follow manifest order, never filesystem order
    assert [c["candidate_id"] for c in d1["candidate_results"]] == \
           [c["candidate_id"] for c in m["candidates"]]


def test_report_generation_is_read_only(tmp_path):
    m, mp, rd = _sweep(tmp_path, LAYER_PARAMS)

    def tree(root: str):
        # files only, posix separators: the check is "no new files anywhere
        # except the two report artifacts"; the reports/ directory itself is
        # expected
        return {p.relative_to(root).as_posix()
                for p in Path(root).rglob("*") if p.is_file()}

    before = tree(rd)
    manifest_before = Path(mp).read_bytes()
    generate_report(mp, "final_val_loss")
    new = tree(rd) - before
    # exactly the two report artifacts, nothing under runs/ or studies/
    assert new == {f"reports/{m['study_id']}_report.json",
                   f"reports/{m['study_id']}_report.md"}
    assert Path(mp).read_bytes() == manifest_before


# ===========================================================================
# Degraded cases: incomplete, failed, no-eligible, missing baseline
# ===========================================================================

def test_report_incomplete_study_keeps_failed_candidates_visible(tmp_path):
    _, mp, _ = _sweep(tmp_path, _isolation_params(tmp_path))
    out = generate_report(mp, "final_val_loss")
    d = out["report"]
    # a study whose manifest says "completed" but has failed runs is
    # reported as incomplete, never as a fully successful study
    assert d["study_status"] == "incomplete"
    assert d["evidence_status"] == "INCONCLUSIVE"
    assert d["selection"]["recommended_candidate_id"] is None
    statuses = {c["status"] for c in d["candidate_results"]}
    assert statuses == {"failed", "completed"}
    inel = d["ineligible_candidates"]
    assert len(inel) == 2
    assert any("RUN_NOT_COMPLETED" in c["reasons"] for c in inel)
    assert any("CONDITION_MISMATCH" in c["reasons"] for c in inel)
    md = out["md_path"].read_text()
    for c in d["candidate_results"]:
        assert c["candidate_id"] in md, f"candidate {c['candidate_id']} hidden from report"


def test_report_no_eligible_candidates_explains_every_one(tmp_path):
    _, mp, _ = _sweep(tmp_path, [], execute=False)
    out = generate_report(mp, "final_val_loss")
    d = out["report"]
    assert d["ranked_candidates"] == []
    assert d["ineligible_candidates"]
    assert all("RUN_NOT_FOUND" in c["reasons"] for c in d["ineligible_candidates"])
    md = out["md_path"].read_text()
    assert "no recommendation" in md.lower()


def test_report_sweep_study_marks_baseline_unavailable(tmp_path):
    _, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    b = generate_report(mp, "final_val_loss")["report"]["baseline"]
    assert b["available"] is False
    assert "no baseline control" in b["reason"].lower()


def test_report_ablation_study_reports_baseline_deltas(tmp_path):
    out = generate_report(_ablation(tmp_path)[1], "final_val_loss")
    b = out["report"]["baseline"]
    assert b["available"] is True
    assert b["candidate_id"] == "cand_001"
    for k in ("absolute", "relative", "interpretation", "note"):
        assert k in b["deltas"], f"missing delta field: {k}"


# ===========================================================================
# Input validation and path safety
# ===========================================================================

def test_report_rejects_corrupt_manifest_and_bad_metrics(tmp_path):
    p = tmp_path / "corrupt.json"
    p.write_text("{not json!!")
    try:
        generate_report(str(p), "final_val_loss")
        raise AssertionError("corrupt manifest accepted")
    except json.JSONDecodeError:
        pass
    _, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    for bad in ("peak_memory_mb", "accuracy"):
        try:
            generate_report(mp, bad)
            raise AssertionError(f"unsupported metric accepted: {bad}")
        except ValueError:
            pass


def test_report_sanitizes_hostile_study_id(tmp_path):
    # a malicious manifest study_id must not escape the reports/ directory
    m, mp, rd = _sweep(tmp_path, [])
    manifest = json.loads(Path(mp).read_text())
    manifest["study_id"] = "..\\..\\evil"
    _write_json(Path(mp), manifest)
    out = generate_report(mp, "final_val_loss")
    reports_dir = Path(rd) / "reports"
    assert out["json_path"].parent == reports_dir
    assert out["md_path"].parent == reports_dir
    assert out["json_path"].name.endswith("_report.json")


# ===========================================================================
# Adversarial vectors (spec section 16): interrupted writes, huge studies
# ===========================================================================

def test_report_interrupted_write_keeps_previous_report(tmp_path, monkeypatch):
    m, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    out = generate_report(mp, "final_val_loss")
    old = out["json_path"].read_bytes()

    def no_replace(*a, **kw):
        raise OSError("simulated crash mid-rename")
    monkeypatch.setattr(os, "replace", no_replace)
    with pytest.raises(OSError):
        generate_report(mp, "final_val_loss")
    # the previous report must survive an interrupted regeneration intact,
    # and no partial .tmp artifact may be left behind
    assert out["json_path"].read_bytes() == old
    assert out["md_path"].exists()
    assert list((Path(mp).parent.parent / "reports").glob("*.tmp")) == []


def test_report_large_study_is_complete_and_linear(tmp_path):
    # 500 candidates: no memory blowup, every candidate stays visible
    runs_dir = tmp_path / "runs"
    cands = [{
        "candidate_id": f"cand_{i:04d}", "config_hash": f"ch_{i}",
        "config": {}, "run_id": f"missing_run_{i}", "status": "completed",
        "retry_count": 0, "promoted_version": None, "ablation": None,
    } for i in range(500)]
    manifest = {
        "study_id": "huge_sweep", "study_fingerprint": "f" * 64,
        "type": "sweep", "name": "huge", "created_at": "2026-01-01T00:00:00",
        "baseline_config_hash": None, "status": "completed",
        "candidates": cands, "summary": None,
    }
    mp = runs_dir / "studies" / "huge_sweep.json"
    _write_json(mp, manifest)
    out = generate_report(str(mp), "final_val_loss")
    d = out["report"]
    assert len(d["candidate_results"]) == 500
    assert all("RUN_NOT_FOUND" in c["reasons"] for c in d["candidate_results"])
    json.loads(out["json_path"].read_text())  # artifact parses


# ===========================================================================
# CLI
# ===========================================================================

def test_cli_report_happy_path(tmp_path, monkeypatch, capsys):
    import src.research.cli as cli
    m, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(tmp_path / "runs"),
        "study", "report", Path(mp).name, "--metric", "final_val_loss",
    ])
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert f"{m['study_id']}_report.json" in out
    assert f"{m['study_id']}_report.md" in out


def test_cli_report_errors_clean(tmp_path, monkeypatch, capsys):
    import src.research.cli as cli
    m, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    for args in (
        ["study", "report", Path(mp).name, "--metric", "peak_memory_mb"],
        ["study", "report", "nope", "--metric", "final_val_loss"],
    ):
        monkeypatch.setattr(sys, "argv",
                            ["ryukai", "--runs-dir", str(tmp_path / "runs")] + args)
        assert cli.main() == 1, f"invalid input must exit 1: {args}"
        out = capsys.readouterr().out
        assert "Unsupported metric" in out or "not found" in out
    runs = tmp_path / "runs"
    (runs / "studies" / "corrupt.json").write_text("{not json!!")
    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(runs), "study", "report", "corrupt",
        "--metric", "final_val_loss",
    ])
    assert cli.main() == 1
    assert "corrupt" in capsys.readouterr().out
