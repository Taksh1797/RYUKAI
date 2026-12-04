"""Tests for Mark 3.3: deterministic candidate selection (pure analysis layer)."""

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.research.config import (
    ExperimentConfig, DatasetConfig, ModelConfig, TrainingConfig, EvaluationConfig,
)
from src.research.sweep import SweepDefinition, SweepParam, create_study, run_study
from src.research.ablation import AblationDef, create_ablation_study
from src.research.selection import (
    METRIC_REGISTRY,
    validate_metric,
    extract_metric,
    recommend_best_candidate,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

GOOD_TEXT = "hello world this is a test of the gpt model hello world again\n" * 100
BAD_TEXT = "tiny\n" * 3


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
        experiment_name="sel-test",
        seed=7,
        dataset=DatasetConfig(train_path=train, validation_path=val),
        model=ModelConfig(n_layer=n_layer, n_head=2, n_embd=64, block_size=64,
                          dropout=dropout, bias=True),
        training=TrainingConfig(max_steps=5, batch_size=2, num_threads=1,
                                eval_interval=5),
        evaluation=EvaluationConfig(eval_interval=5, eval_batches=2),
    )


def _sweep(tmp_path: Path, params, execute: bool = True, train_text: str = GOOD_TEXT):
    """Create (and optionally execute) a sweep study; returns (manifest, manifest_path, runs_dir)."""
    d = SweepDefinition(name="sel-test", baseline=_cfg(tmp_path),
                        params=[SweepParam(**p) for p in params], seed=7)
    rd = str(tmp_path / "runs")
    m = create_study(d, runs_dir=rd)
    mp = str(Path(rd) / "studies" / f"{m['study_id']}.json")
    if execute:
        run_study(mp)
    return m, mp, rd


def _ablation(tmp_path: Path, execute: bool = True, train_text: str = GOOD_TEXT):
    """Create (and optionally execute) an ablation study; returns (manifest, manifest_path, runs_dir)."""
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
    return [{"name": "dataset.train_path", "type": "categorical", "values": [bad, good]}]


LAYER_PARAMS = [{"name": "model.n_layer", "type": "categorical", "values": [1, 2]}]


# --- fabricated (hand-crafted) fixtures: fast, exact metric values ---

def _cfg_dict(n_layer: int, dropout: float) -> dict:
    return {
        "experiment_name": "fab-test", "seed": 7,
        "dataset": {"train_path": "train.txt", "validation_path": "val.txt"},
        "model": {"n_layer": n_layer, "n_head": 2, "n_embd": 64, "block_size": 64,
                   "dropout": dropout, "bias": True},
        "training": {"max_steps": 5, "batch_size": 2, "num_threads": 1,
                     "eval_interval": 5, "learning_rate": 0.001},
        "evaluation": {"eval_interval": 5, "eval_batches": 2},
    }


def _fake_run(runs_dir: str, run_id: str, config_hash: str, status: str = "COMPLETED",
              metrics=None, link_run_id=None, link_config_hash=None,
              meta_overrides=None, omit=()) -> Path:
    d = Path(runs_dir) / run_id
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_id": link_run_id or run_id,
        "status": status,
        "config_hash": link_config_hash or config_hash,
        "seed": 7,
        "train_dataset_hash": "hash-train",
        "val_dataset_hash": "hash-val",
        "torch_threads": 1,
        "system_info": {"platform": "windows", "python_version": "3.11",
                        "pytorch_version": "2.0", "processor": "test-cpu", "cpu_count": 4},
        "git_commit": "abc123",
        "core_file_hashes": {"model.py": "h1"},
    }
    if meta_overrides:
        meta.update(meta_overrides)
    for k in omit:
        meta.pop(k, None)
    summary = {"run_id": run_id, "status": "COMPLETED" if status == "COMPLETED" else "FAILED",
               "config_hash": config_hash}
    if metrics:
        summary.update(metrics)
    with open(d / "metadata.json", "w") as f:
        json.dump(meta, f)
    with open(d / "summary.json", "w") as f:
        json.dump(summary, f)
    return d


_STD_METRICS = {"final_val_loss": 2.0, "perplexity": 7.39,
                "tokens_per_sec": 100.0, "samples_per_sec": 10.0}


def _fabricated_ablation(tmp_path: Path, study_id: str = "abl_fab",
                        variant_first: bool = False,
                        baseline_metrics=None, variant_metrics=None,
                        status: str = "completed") -> str:
    runs_dir = tmp_path / "runs"
    bm = dict(_STD_METRICS)
    vm = dict(_STD_METRICS)
    if baseline_metrics:
        bm.update(baseline_metrics)
    if variant_metrics:
        vm.update(variant_metrics)
    _fake_run(str(runs_dir), "run_base", "ch_base", metrics=bm)
    _fake_run(str(runs_dir), "run_var", "ch_var", metrics=vm)
    cands = [
        {"candidate_id": "cand_001", "config_hash": "ch_base", "config": _cfg_dict(4, 0.1),
         "run_id": "run_base", "status": status, "retry_count": 0,
         "promoted_version": None, "ablation": None},
        {"candidate_id": "cand_002", "config_hash": "ch_var", "config": _cfg_dict(2, 0.1),
         "run_id": "run_var", "status": status, "retry_count": 0,
         "promoted_version": None,
         "ablation": {"name": "half-depth", "operation": "halve_model_layers"}},
    ]
    if variant_first:
        cands.reverse()
    manifest = {
        "study_id": study_id, "study_fingerprint": "f" * 64, "type": "ablation",
        "name": "fab-test", "created_at": "2026-01-01T00:00:00",
        "baseline_config_hash": "ch_base", "status": status,
        "max_retries": 0, "max_runs": None, "max_total_time_sec": None,
        "candidates": cands, "summary": None,
    }
    mp = runs_dir / "studies" / f"{study_id}.json"
    _write_json(mp, manifest)
    return str(mp)


# ===========================================================================
# Metric registry
# ===========================================================================

def test_metric_registry_exposes_only_persisted_metrics():
    assert set(METRIC_REGISTRY) == {"final_val_loss", "perplexity",
                                    "tokens_per_sec", "samples_per_sec"}
    assert METRIC_REGISTRY["final_val_loss"]["direction"] == "minimize"
    assert METRIC_REGISTRY["perplexity"]["direction"] == "minimize"
    assert METRIC_REGISTRY["tokens_per_sec"]["direction"] == "maximize"
    assert METRIC_REGISTRY["samples_per_sec"]["direction"] == "maximize"
    # perplexity is derived from val loss: not independent evidence
    assert METRIC_REGISTRY["perplexity"]["derived_from"] == "final_val_loss"
    # peak memory is NOT a single persisted value -> not in the registry
    assert "peak_memory_mb" not in METRIC_REGISTRY


def test_metric_validation_rejects_unsupported_metrics():
    for m in ("peak_memory_mb", "accuracy", "", "model.n_layer"):
        try:
            validate_metric(m)
            raise AssertionError(f"unsupported metric accepted: {m}")
        except ValueError:
            pass


def test_validate_metric_returns_registry_entry():
    assert validate_metric("final_val_loss") is METRIC_REGISTRY["final_val_loss"]


# ===========================================================================
# Metric extraction (zero-safe, type-strict, finite)
# ===========================================================================

def test_extract_metrics_from_real_completed_run(tmp_path):
    _, mp, rd = _sweep(tmp_path, LAYER_PARAMS)
    manifest = json.loads(Path(mp).read_text())
    run_dir = f"{rd}/{manifest['candidates'][0]['run_id']}"
    v, err = extract_metric(run_dir, "final_val_loss")
    assert err is None and math.isfinite(v) and v > 0
    for m in ("perplexity", "tokens_per_sec", "samples_per_sec"):
        vv, ee = extract_metric(run_dir, m)
        assert ee is None and vv > 0, (m, vv, ee)


def test_extraction_preserves_valid_zero_values(tmp_path):
    rd = str(tmp_path / "runs")
    _fake_run(rd, "r0", "ch", metrics={
        "final_val_loss": 0.0, "perplexity": 0.0,
        "tokens_per_sec": 0.0, "samples_per_sec": 0.0})
    for m in ("final_val_loss", "perplexity", "tokens_per_sec", "samples_per_sec"):
        v, err = extract_metric(f"{rd}/r0", m)
        assert v == 0.0 and err is None, (m, v, err)


def test_extraction_missing_distinct_from_invalid(tmp_path):
    rd = str(tmp_path / "runs")
    _fake_run(rd, "r1", "ch")  # no metric keys at all
    assert extract_metric(f"{rd}/r1", "final_val_loss") == (None, "METRIC_MISSING")
    _fake_run(rd, "r2", "ch", metrics={
        "final_val_loss": True,            # bool: not a valid number
        "perplexity": "abc",              # wrong type
        "tokens_per_sec": float("nan"),   # non-finite
        "samples_per_sec": float("inf"),   # non-finite
    })
    assert extract_metric(f"{rd}/r2", "final_val_loss") == (None, "METRIC_MISSING")
    assert extract_metric(f"{rd}/r2", "perplexity") == (None, "METRIC_MISSING")
    assert extract_metric(f"{rd}/r2", "tokens_per_sec") == (None, "METRIC_NON_FINITE")
    assert extract_metric(f"{rd}/r2", "samples_per_sec") == (None, "METRIC_NON_FINITE")


# ===========================================================================
# Ranking and recommendation
# ===========================================================================

def test_recommend_ranks_minimize_direction(tmp_path):
    _, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    r = recommend_best_candidate(mp, "final_val_loss")
    vals = [c["metric_value"] for c in r["ranked_candidates"]]
    assert len(vals) == 2 and vals == sorted(vals)
    assert r["recommended_metric_value"] == vals[0]
    assert r["recommended_run_id"] is not None
    assert r["evidence_status"] == "DESCRIPTIVE_ONLY"
    assert r["ineligible_candidates"] == []


def test_recommend_ranks_maximize_direction(tmp_path):
    _, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    r = recommend_best_candidate(mp, "tokens_per_sec")
    vals = [c["metric_value"] for c in r["ranked_candidates"]]
    assert vals == sorted(vals, reverse=True)
    assert r["recommended_metric_value"] == max(vals)


def test_intentional_model_config_difference_stays_comparable(tmp_path):
    # differing n_layer is the independent variable under study, not a
    # condition violation: no candidate may be dropped with CONDITION_MISMATCH
    _, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    r = recommend_best_candidate(mp, "final_val_loss")
    assert len(r["ranked_candidates"]) == 2
    assert not any("CONDITION_MISMATCH" in c["reasons"]
                   for c in r["ineligible_candidates"])


def test_failed_candidate_is_ineligible_not_ranked(tmp_path):
    _, mp, _ = _sweep(tmp_path, _isolation_params(tmp_path))
    r = recommend_best_candidate(mp, "final_val_loss")
    failed = [c for c in r["ineligible_candidates"] if c["status"] == "failed"]
    assert failed and "RUN_NOT_COMPLETED" in failed[0]["reasons"]
    assert r["ranked_candidates"] == []   # completed cand is alone in its condition group


def test_dataset_mismatch_yields_inconclusive_no_recommendation(tmp_path):
    _, mp, _ = _sweep(tmp_path, _isolation_params(tmp_path))
    r = recommend_best_candidate(mp, "final_val_loss")
    good = [c for c in r["ineligible_candidates"] if c["status"] == "completed"]
    assert good and "CONDITION_MISMATCH" in good[0]["reasons"]
    assert r["recommended_candidate_id"] is None
    assert r["recommended_run_id"] is None
    assert r["evidence_status"] == "INCONCLUSIVE"
    assert r["selection_explanation"]


def test_single_candidate_study_is_inconclusive(tmp_path):
    # no peer to compare against: ranking is meaningless, no n>=3 rule either
    _, mp, _ = _sweep(tmp_path, [])
    r = recommend_best_candidate(mp, "final_val_loss")
    assert r["ranked_candidates"] == []
    assert r["evidence_status"] == "INCONCLUSIVE"
    assert r["recommended_candidate_id"] is None


def test_single_candidate_reason_is_insufficient_evidence_not_mismatch(tmp_path):
    # Case 3: the only candidate forms the ONLY signature group; it is not a
    # condition mismatch against any peer - the correct reason is that there
    # is no comparative evidence at all
    _, mp, _ = _sweep(tmp_path, [])
    r = recommend_best_candidate(mp, "final_val_loss")
    inel = r["ineligible_candidates"]
    assert len(inel) == 1
    assert "NO_COMPARABLE_PEERS" in inel[0]["reasons"]
    assert "CONDITION_MISMATCH" not in inel[0]["reasons"]


def test_mixed_study_lone_group_flags_mismatch_peer_group_survives(tmp_path):
    # Case 2: two candidates share a signature (comparable pair); a third
    # differs (tokenizer + eval protocol). The pair is ranked; the lone
    # third candidate is CONDITION_MISMATCH and must not enter their ranking
    rd = str(tmp_path / "runs")
    runs = [_fake_run(rd, "run_a", "ch_a", metrics={"final_val_loss": 1.5}),
            _fake_run(rd, "run_b", "ch_b", metrics={"final_val_loss": 2.5}),
            _fake_run(rd, "run_c", "ch_c", metrics={"final_val_loss": 0.5},
                      meta_overrides={"torch_threads": 2})]
    cands = [
        {"candidate_id": "cand_a", "config_hash": "ch_a", "config": _cfg_dict(4, 0.1),
         "run_id": "run_a", "status": "completed", "retry_count": 0,
         "promoted_version": None, "ablation": None},
        {"candidate_id": "cand_b", "config_hash": "ch_b", "config": _cfg_dict(2, 0.1),
         "run_id": "run_b", "status": "completed", "retry_count": 0,
         "promoted_version": None, "ablation": None},
        {"candidate_id": "cand_c", "config_hash": "ch_c", "config": _cfg_dict(3, 0.1),
         "run_id": "run_c", "status": "completed", "retry_count": 0,
         "promoted_version": None, "ablation": None},
    ]
    manifest = {
        "study_id": "mixed_groups", "study_fingerprint": "f" * 64, "type": "sweep",
        "name": "fab-test", "created_at": "2026-01-01T00:00:00",
        "baseline_config_hash": None, "status": "completed",
        "candidates": cands, "summary": None,
    }
    mp = Path(rd) / "studies" / "mixed_groups.json"
    _write_json(mp, manifest)
    r = recommend_best_candidate(str(mp), "final_val_loss")
    # the matching pair (different n_layer) stays ranked in manifest order
    assert [c["candidate_id"] for c in r["ranked_candidates"]] == ["cand_a", "cand_b"]
    assert r["recommended_candidate_id"] == "cand_a"
    # the lone mismatched candidate is flagged, never silently ranked
    inel = {c["candidate_id"]: c["reasons"] for c in r["ineligible_candidates"]}
    assert inel == {"cand_c": ["CONDITION_MISMATCH"]}


def test_missing_comparison_metadata_never_treated_as_matching(tmp_path):
    # Case 4: two candidates both lacking a required comparison field must
    # not silently group as "matching"
    rd = str(tmp_path / "runs")
    for run_id in ("run_x", "run_y"):
        _fake_run(rd, run_id, "ch",
                  metrics={"final_val_loss": 1.0},
                  omit=("train_dataset_hash",))
    manifest = {
        "study_id": "missing_meta", "study_fingerprint": "f" * 64, "type": "sweep",
        "name": "fab-test", "created_at": "2026-01-01T00:00:00",
        "baseline_config_hash": None, "status": "completed",
        "candidates": [
            {"candidate_id": "cand_x", "config_hash": "ch", "config": _cfg_dict(4, 0.1),
             "run_id": "run_x", "status": "completed", "retry_count": 0,
             "promoted_version": None, "ablation": None},
            {"candidate_id": "cand_y", "config_hash": "ch", "config": _cfg_dict(2, 0.1),
             "run_id": "run_y", "status": "completed", "retry_count": 0,
             "promoted_version": None, "ablation": None},
        ],
        "summary": None,
    }
    mp = Path(rd) / "studies" / "missing_meta.json"
    _write_json(mp, manifest)
    r = recommend_best_candidate(str(mp), "final_val_loss")
    assert r["ranked_candidates"] == []
    assert r["evidence_status"] == "INCONCLUSIVE"
    inel = {c["candidate_id"]: c["reasons"] for c in r["ineligible_candidates"]}
    for cid in ("cand_x", "cand_y"):
        assert "COMPARISON_METADATA_MISSING" in inel[cid], inel
        assert "CONDITION_MISMATCH" not in inel[cid], inel


def test_invalid_tiebreaker_rejected(tmp_path):
    mp = _fabricated_ablation(tmp_path)
    for bad in ("peak_memory_mb", "bogus"):
        try:
            recommend_best_candidate(mp, "final_val_loss", tiebreaker=bad)
            raise AssertionError(f"invalid tiebreaker accepted: {bad}")
        except ValueError:
            pass


def test_tiebreaker_breaks_primary_tie(tmp_path):
    mp = _fabricated_ablation(tmp_path, variant_metrics={"tokens_per_sec": 999.0})
    r = recommend_best_candidate(mp, "final_val_loss", tiebreaker="tokens_per_sec")
    assert r["tiebreaker"] == "tokens_per_sec"
    assert r["recommended_candidate_id"] == "cand_002"   # higher tokens/s wins
    assert r["tie"]["tied"] is True


def test_unresolved_tie_falls_back_to_manifest_order(tmp_path):
    mp = _fabricated_ablation(tmp_path)   # all values equal
    r = recommend_best_candidate(mp, "final_val_loss", tiebreaker="tokens_per_sec")
    assert r["recommended_candidate_id"] == "cand_001"
    assert r["tie"]["tied"] is True
    assert r["tie"]["resolution"] == "manifest_order"
    # determinism: same input -> same result
    r2 = recommend_best_candidate(mp, "final_val_loss", tiebreaker="tokens_per_sec")
    assert r2["recommended_candidate_id"] == r["recommended_candidate_id"]


def test_perplexity_flagged_as_derived_evidence(tmp_path):
    mp = _fabricated_ablation(tmp_path)
    r = recommend_best_candidate(mp, "perplexity")
    assert r["metric"] == "perplexity"
    assert any("derived" in lim.lower() for lim in r["limitations"])


def test_no_eligible_candidates_means_no_recommendation(tmp_path):
    m, mp, _ = _ablation(tmp_path, execute=False)  # all pending
    r = recommend_best_candidate(mp, "final_val_loss")
    assert r["ranked_candidates"] == []
    assert r["recommended_candidate_id"] is None
    assert r["evidence_status"] == "INCONCLUSIVE"
    assert all("RUN_NOT_FOUND" in c["reasons"] for c in r["ineligible_candidates"])


def test_all_failed_study_still_explains_every_candidate(tmp_path):
    _, mp, _ = _ablation(tmp_path, execute=False)
    # simulate total failure: statuses failed, runs never created
    manifest = json.loads(Path(mp).read_text())
    for c in manifest["candidates"]:
        c["status"] = "failed"
    _write_json(Path(mp), manifest)
    r = recommend_best_candidate(mp, "final_val_loss")
    assert r["ranked_candidates"] == []
    assert len(r["ineligible_candidates"]) == 3
    assert all(c["reasons"] for c in r["ineligible_candidates"])
    assert r["evidence_status"] == "INCONCLUSIVE"


# ===========================================================================
# Baseline handling
# ===========================================================================

def test_baseline_identified_by_provenance_not_position(tmp_path):
    mp = _fabricated_ablation(tmp_path, variant_first=True)
    r = recommend_best_candidate(mp, "final_val_loss")
    assert r["baseline"]["available"] is True
    assert r["baseline"]["candidate_id"] == "cand_001"   # provenance baseline, now 2nd in manifest


def test_real_ablation_study_reports_baseline_deltas(tmp_path):
    _, mp, _ = _ablation(tmp_path)
    r = recommend_best_candidate(mp, "final_val_loss")
    b = r["baseline"]
    assert b["available"] is True
    assert b["candidate_id"] == "cand_001"
    assert b["metric_value"] is not None
    d = r["baseline"]["deltas"]
    assert isinstance(d["absolute"], float)
    # interpretation follows the canonical direction
    assert d["interpretation"] in ("better", "worse", "equal")


def test_sweep_study_has_no_baseline_deltas(tmp_path):
    _, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    r = recommend_best_candidate(mp, "final_val_loss")
    assert r["baseline"]["available"] is False
    assert "no baseline control" in r["baseline"]["reason"].lower()


def test_zero_baseline_gives_null_relative_delta(tmp_path):
    mp = _fabricated_ablation(
        tmp_path,
        baseline_metrics={"tokens_per_sec": 0.0},
        variant_metrics={"tokens_per_sec": 12.5})
    r = recommend_best_candidate(mp, "tokens_per_sec")
    assert r["recommended_candidate_id"] == "cand_002"
    d = r["baseline"]["deltas"]
    assert d["absolute"] == 12.5
    assert d["relative"] is None
    assert "zero" in d["note"].lower()


# ===========================================================================
# Retries: single observation via the authoritative run pointer
# ===========================================================================

def test_retry_attempts_are_not_independent_evidence(tmp_path):
    runs_dir = tmp_path / "runs"
    _fake_run(str(runs_dir), "run_base", "ch_base", metrics=dict(_STD_METRICS))
    _fake_run(str(runs_dir), "run_old", "ch_var",
              metrics=dict(_STD_METRICS, final_val_loss=1.0))   # old attempt: better loss
    _fake_run(str(runs_dir), "run_now", "ch_var",
              metrics=dict(_STD_METRICS, final_val_loss=5.0))   # authoritative pointer
    cands = [
        {"candidate_id": "cand_001", "config_hash": "ch_base", "config": _cfg_dict(4, 0.1),
         "run_id": "run_base", "status": "completed", "retry_count": 0,
         "promoted_version": None, "ablation": None},
        {"candidate_id": "cand_002", "config_hash": "ch_var", "config": _cfg_dict(2, 0.1),
         "run_id": "run_now", "status": "completed", "retry_count": 1,
         "promoted_version": None,
         "ablation": {"name": "half-depth", "operation": "halve_model_layers"}},
    ]
    manifest = {
        "study_id": "abl_retry", "study_fingerprint": "f" * 64, "type": "ablation",
        "name": "fab-test", "created_at": "2026-01-01T00:00:00",
        "baseline_config_hash": "ch_base", "status": "completed",
        "max_retries": 1, "max_runs": None, "max_total_time_sec": None,
        "candidates": cands, "summary": None,
    }
    mp = runs_dir / "studies" / "abl_retry.json"
    _write_json(mp, manifest)
    r = recommend_best_candidate(str(mp), "final_val_loss")
    c2 = [c for c in r["ranked_candidates"] if c["candidate_id"] == "cand_002"][0]
    # the stale better attempt (1.0) must not be cherry-picked
    assert c2["metric_value"] == 5.0
    assert c2["run_id"] == "run_now"


# ===========================================================================
# Safety invariants: pure read-only analysis
# ===========================================================================

def test_failed_run_linkage_invalid_or_mismatched_rejected(tmp_path):
    rd = str(tmp_path / "runs")
    # run whose metadata declares a different run_id (stale pointer)
    _fake_run(rd, "r_bad_link", "ch", link_run_id="other_run", metrics=dict(_STD_METRICS))
    # run whose metadata config_hash disagrees with the manifest candidate
    _fake_run(rd, "r_bad_hash", "ch", link_config_hash="other_hash",
              metrics=dict(_STD_METRICS))
    manifest = {
        "study_id": "fab_link", "study_fingerprint": "f" * 64, "type": "sweep",
        "name": "fab-test", "created_at": "2026-01-01T00:00:00",
        "status": "completed", "candidates": [
            {"candidate_id": "cand_001", "config_hash": "ch", "config": _cfg_dict(4, 0.1),
             "run_id": "r_bad_link", "status": "completed", "retry_count": 0,
             "promoted_version": None, "ablation": None},
            {"candidate_id": "cand_002", "config_hash": "ch", "config": _cfg_dict(4, 0.1),
             "run_id": "r_bad_hash", "status": "completed", "retry_count": 0,
             "promoted_version": None, "ablation": None},
        ],
        "summary": None,
    }
    mp = tmp_path / "runs" / "studies" / "fab_link.json"
    _write_json(mp, manifest)
    r = recommend_best_candidate(str(mp), "final_val_loss")
    assert r["evidence_status"] == "INCONCLUSIVE"
    assert r["recommended_candidate_id"] is None
    inel = {c["candidate_id"]: c["reasons"] for c in r["ineligible_candidates"]}
    assert "INVALID_RUN_LINKAGE" in inel["cand_001"]
    assert "CANDIDATE_MANIFEST_MISMATCH" in inel["cand_002"]
    assert r["ranked_candidates"] == []


def test_recommend_is_read_only(tmp_path):
    _, mp, rd = _sweep(tmp_path, LAYER_PARAMS)

    def tree(root: str):
        return {str(p.relative_to(root)) for p in Path(root).rglob("*")}

    before = tree(rd)
    manifest_before = Path(mp).read_bytes()
    r = recommend_best_candidate(mp, "final_val_loss")
    assert r["recommended_candidate_id"] is not None
    assert tree(rd) == before                      # no new files anywhere
    assert Path(mp).read_bytes() == manifest_before  # manifest untouched


# ===========================================================================
# CLI
# ===========================================================================

def test_cli_recommend_happy_path(tmp_path, monkeypatch, capsys):
    import src.research.cli as cli
    _, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(tmp_path / "runs"),
        "study", "recommend", Path(mp).name, "--metric", "final_val_loss",
    ])
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert Path(mp).stem in out
    assert "DESCRIPTIVE_ONLY" in out
    assert "Recommended" in out


def test_cli_recommend_inconclusive_prints_explanation(tmp_path, monkeypatch, capsys):
    import src.research.cli as cli
    _, mp, _ = _sweep(tmp_path, [])
    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(tmp_path / "runs"),
        "study", "recommend", Path(mp).name, "--metric", "final_val_loss",
    ])
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "INCONCLUSIVE" in out


def test_cli_recommend_invalid_metric_and_tiebreaker(tmp_path, monkeypatch, capsys):
    import src.research.cli as cli
    _, mp, _ = _sweep(tmp_path, LAYER_PARAMS)
    for args in (
        ["study", "recommend", Path(mp).name, "--metric", "peak_memory_mb"],
        ["study", "recommend", Path(mp).name, "--metric", "final_val_loss",
         "--tiebreaker", "bogus"],
    ):
        monkeypatch.setattr(sys, "argv",
                            ["ryukai", "--runs-dir", str(tmp_path / "runs")] + args)
        assert cli.main() == 1
        out = capsys.readouterr().out
        assert "Unsupported metric" in out


def test_cli_recommend_missing_and_corrupt_study(tmp_path, monkeypatch, capsys):
    import src.research.cli as cli
    runs = tmp_path / "runs"
    (runs / "studies").mkdir(parents=True)
    (runs / "studies" / "corrupt.json").write_text("{not json!!")
    for name in ("nope", "corrupt"):
        monkeypatch.setattr(sys, "argv", [
            "ryukai", "--runs-dir", str(runs), "study", "recommend", name,
            "--metric", "final_val_loss",
        ])
        assert cli.main() == 1, f"study {name} must exit 1"
        out = capsys.readouterr().out
        assert "not found" in out or "corrupt" in out
