"""Tests for Mark 4.1: bounded RSI engine with weight-level carry-forward.

The RSI loop reuses Mark 3.1 sweep execution and Mark 3.3 selection;
real run execution is replaced by a fake ExperimentRunner that writes
minimal metadata/summary files, so no training ever runs. One real
tiny-CPU integration test uses the unfaked runner to prove a later
iteration starts from the previous winner's actual weights.
"""

import json
import os
import sys
import uuid
import hashlib
import traceback
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.research.config import (
    ExperimentConfig, DatasetConfig, ModelConfig, TrainingConfig, EvaluationConfig,
)
from src.research.sweep import SweepParam, create_study, load_study
from src.research.checkpoint import load_checkpoint_state, CheckpointError
from src.research.rsi import RSISpec, create_session, run_rsi_session
import src.research.rsi as rsi_mod
import src.research.sweep as sweep_mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f)


GOOD_TEXT = "hello world this is a test of the gpt model hello world again\n" * 100


def _tiny_config(tmpdir: Path) -> ExperimentConfig:
    train = tmpdir / "train.txt"
    train.write_text(GOOD_TEXT, encoding="utf-8")
    val = tmpdir / "val.txt"
    val.write_text(GOOD_TEXT[:400], encoding="utf-8")
    return ExperimentConfig(
        experiment_name="rsi-test",
        seed=7,
        dataset=DatasetConfig(train_path=str(train), validation_path=str(val)),
        model=ModelConfig(n_layer=1, n_head=2, n_embd=64, block_size=64, dropout=0.0),
        training=TrainingConfig(max_steps=5, batch_size=2, num_threads=1, eval_interval=5),
        evaluation=EvaluationConfig(eval_interval=5, eval_batches=2),
    )


def _spec(tmpdir, params, **kw) -> RSISpec:
    base = {"name": "rsi-test", "baseline": _tiny_config(tmpdir),
            "params": [SweepParam(**p) for p in params]}
    base.update(kw)
    return RSISpec(**base)


def _params(tmpdir) -> list:
    return [{"name": "model.n_layer", "type": "categorical", "values": [1, 2]}]


def _install_fake(monkeypatch, loss_fn, fail=None, save_ckpt=True):
    """Replace sweep's ExperimentRunner with a fake that writes minimal
    run artifacts and scripted loss values. `fail`: set of config_hashes
    that raise (simulated candidate failure); `save_ckpt`: when False the
    fake writes no checkpoint.pt (simulating a runner that produced none)."""
    class FakeRunner:
        def __init__(self, cfg, runs_dir, parent_checkpoint=None):
            self.cfg, self.runs_dir = cfg, Path(runs_dir)
            self.run_id = "fk" + uuid.uuid4().hex[:6]

        def run(self):
            h = self.cfg.config_hash()
            if fail and h in fail:
                raise RuntimeError("simulated candidate failure")
            rd = self.runs_dir / self.run_id
            rd.mkdir(parents=True)
            cfg = self.cfg
            val = cfg.dataset.validation_path
            _write_json(rd / "metadata.json", {
                "run_id": self.run_id,
                "experiment_name": cfg.experiment_name,
                "status": "COMPLETED",
                "seed": cfg.seed,
                "config_hash": h,
                "config": cfg.to_dict(),
                "train_dataset_hash": cfg.dataset_hash(cfg.dataset.train_path),
                "val_dataset_hash": cfg.dataset_hash(val) if val else None,
                "torch_threads": 1,
            })
            _write_json(rd / "summary.json", {
                "run_id": self.run_id,
                "status": "COMPLETED",
                "final_val_loss": loss_fn(cfg),
            })
            if save_ckpt:
                torch.save(_ckpt_payload(cfg, 7.0), rd / "checkpoint.pt")
            return {"run_id": self.run_id, "status": "COMPLETED",
                    "run_dir": str(rd)}

    monkeypatch.setattr(sweep_mod, "ExperimentRunner", FakeRunner)


def _session_path(runs, session) -> str:
    return str(Path(runs) / "rsi" / f'{session["session_id"]}.json')


def _loss_by_nlayer(map_):
    return lambda cfg: map_[cfg.model.n_layer]


# ===========================================================================
# Session creation
# ===========================================================================

def test_rsi_session_created_persisted_no_runs(tmp_path):
    s = create_session(_spec(tmp_path, _params(tmp_path)),
                       runs_dir=str(tmp_path / "runs"))
    p = _session_path(tmp_path / "runs", s)
    assert Path(p).exists()
    reloaded = json.loads(Path(p).read_text())
    assert reloaded["status"] == "active"
    assert reloaded["best"] is None
    assert reloaded["iterations"] == []
    assert not (tmp_path / "runs" / "studies").exists()


# ===========================================================================
# Core loop: single iteration
# ===========================================================================

def test_rsi_single_iteration_records_winner_and_best(tmp_path, monkeypatch):
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=1),
                       runs_dir=str(tmp_path / "runs"))
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    assert result["status"] == "completed"
    it = result["iterations"][0]
    assert it["winner"]["candidate_id"] == "cand_002"      # lower loss wins
    assert it["winner"]["metric_value"] == 2.0
    assert it["winner"]["is_bootstrap"] is True
    assert result["best"]["metric_value"] == 2.0
    assert result["best"]["iteration"] == 1


def test_rsi_budgets_forwarded_to_study(tmp_path, monkeypatch):
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    s = create_session(_spec(tmp_path, _params(tmp_path),
                             max_iterations=1, max_candidates=1,
                             max_total_time_sec=999.0),
                       runs_dir=str(tmp_path / "runs"))
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    study = load_study(str(Path(tmp_path / "runs" / "studies"
                                / f'{result["iterations"][0]["study_id"]}.json')))
    assert len(study["candidates"]) == 1          # max_candidates capped
    # session-wide remainder forwarded, not a full copy: at iteration 1
    # the remainder is ~999.0 minus a few ms of call-internal elapsed time
    assert 998.0 < study["max_total_time_sec"] <= 999.0


def _session_usage(runs) -> tuple:
    """Cumulative session usage derived from the persisted study manifests
    (the same accounting the engine is audited to respect):
    (candidates_started, run_attempts)."""
    started = attempts = 0
    d = Path(runs) / "studies"
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        m = json.loads(p.read_text())
        for c in m["candidates"]:
            if c["status"] != "pending":
                started += 1
                attempts += c.get("retry_count", 0) + 1
    return started, attempts


# ===========================================================================
# Session-wide budgets (Mark 4.0 audit)
# ===========================================================================

def test_rsi_candidate_budget_is_cumulative_across_iterations(tmp_path, monkeypatch):
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0, 3: 1.5}))
    params = [{"name": "model.n_layer", "type": "categorical", "values": [1, 2, 3]}]
    s = create_session(_spec(tmp_path, params, max_iterations=3,
                             max_candidates=2),
                       runs_dir=str(tmp_path / "runs"))
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    # session cap is 2 candidates total: iteration 1 uses them, no
    # candidate may start on iteration 2
    assert result["status"] == "stopped_budget_exhausted"
    started, _ = _session_usage(tmp_path / "runs")
    assert started == 2
    assert len(result["iterations"]) == 1
    assert len(list((tmp_path / "runs" / "studies").glob("*.json"))) == 1


def test_rsi_run_budget_is_cumulative_across_iterations(tmp_path, monkeypatch):
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=3,
                             max_runs=2),
                       runs_dir=str(tmp_path / "runs"))
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    # session cap is 2 run attempts total: iteration 1 starts both
    # candidates, so no attempt may start on iteration 2
    assert result["status"] == "stopped_budget_exhausted"
    _, attempts = _session_usage(tmp_path / "runs")
    assert attempts == 2
    assert len(result["iterations"]) == 1
    assert len(list((tmp_path / "runs" / "studies").glob("*.json"))) == 1


def test_rsi_zero_time_budget_starts_nothing(tmp_path, monkeypatch):
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=2,
                             max_total_time_sec=0.0),
                       runs_dir=str(tmp_path / "runs"))
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    # the global time budget is exhausted before any iteration: no study,
    # no candidate, no run
    assert result["status"] == "stopped_budget_exhausted"
    assert result["iterations"] == []
    assert result["best"] is None
    assert not (tmp_path / "runs" / "studies").exists()


def test_rsi_budget_accounting_survives_resume(tmp_path, monkeypatch):
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=3,
                             max_candidates=4),
                       runs_dir=str(tmp_path / "runs"))
    spath = _session_path(tmp_path / "runs", s)
    runs = tmp_path / "runs"

    real_run_study = rsi_mod.run_study
    flaky = {"n": 0}

    def flaky_run_study(path):
        flaky["n"] += 1
        res = real_run_study(path)
        if flaky["n"] == 2:
            # study 2 has already started both of its candidates; the crash
            # after execution leaves iteration 2 unwon but the budget spent
            raise RuntimeError("crash after study completion")
        return res

    monkeypatch.setattr(rsi_mod, "run_study", flaky_run_study)
    r1 = run_rsi_session(spath)
    assert r1["status"] == "interrupted"
    assert len(r1["iterations"]) == 1

    monkeypatch.setattr(rsi_mod, "run_study", real_run_study)
    result = run_rsi_session(spath)
    # call 1 consumed the whole candidate budget: iteration 1 started 2
    # candidates and the crashed iteration-2 study started 2 more, so the
    # resumed call must stop without creating a third study
    assert result["status"] == "stopped_budget_exhausted"
    assert len(result["iterations"]) == 1
    studies = list((runs / "studies").glob("*.json"))
    assert len(studies) == 2
    total = sum(len(json.loads(p.read_text())["candidates"]) for p in studies)
    assert total == 4


# ===========================================================================
# Multi-iteration lineage
# ===========================================================================

def test_rsi_time_budget_restarts_on_resumed_call(tmp_path, monkeypatch):
    """Time budget is invocation-scoped: after crash+resume the remainder
    is measured from the new call's clock, not the previous call's elapsed
    (documented best-effort). Within a call it still accumulates.

    A deterministic advancing fake clock (no sleeps): each time() call
    advances 1000s, so a second call's baseline is 3000s of fake wall
    time after the first call's baseline.
    """
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=2,
                             max_total_time_sec=5000.0),
                       runs_dir=str(tmp_path / "runs"))
    spath = _session_path(tmp_path / "runs", s)
    runs = tmp_path / "runs"

    class FakeClock:
        now = 1_000_000.0
        def time(self):
            FakeClock.now += 1000.0
            return FakeClock.now

    real_run_study = rsi_mod.run_study
    flaky = {"n": 0}

    def flaky_run_study(path):
        flaky["n"] += 1
        res = real_run_study(path)
        if flaky["n"] == 1:
            # crash after study 1 executes: iteration 1 has no winner record
            raise RuntimeError("crash after study 1")
        return res

    monkeypatch.setattr(rsi_mod, "run_study", flaky_run_study)
    monkeypatch.setattr(rsi_mod, "time", FakeClock())
    r1 = run_rsi_session(spath)
    assert r1["status"] == "interrupted"

    monkeypatch.setattr(rsi_mod, "run_study", real_run_study)
    result = run_rsi_session(spath)
    assert result["status"] == "stopped_no_improvement"

    def rem(sid):
        m = json.loads((runs / "studies" / f"{sid}.json").read_text())
        return m["max_total_time_sec"]

    s1, s2, s3 = result["study_ids"]
    # call 1: study 1 gets cap minus one 1000s step of its own elapsed
    assert rem(s1) == 4000.0
    # call 2 (resume): fresh baseline -> study 2 also 4000.0 (NOT 3000.0
    # that carry-over accounting would give after 3000s of fake wall time)
    assert rem(s2) == 4000.0
    # within call 2 the clock still accumulates: study 3 is 5000 - 2000
    assert rem(s3) == 3000.0


# ===========================================================================
# Multi-iteration lineage
# ===========================================================================

def test_rsi_carry_forward_uses_winner_config(tmp_path, monkeypatch):
    losses = {
        1: _loss_by_nlayer({1: 2.5, 2: 2.0}),
        2: (lambda cfg: 1.8 if cfg.model.n_layer == 2 else 1.9),
    }
    _install_fake(monkeypatch, losses[1])
    spec = _spec(tmp_path, _params(tmp_path), max_iterations=2,
                 metric="final_val_loss")
    s = create_session(spec, runs_dir=str(tmp_path / "runs"))
    spath = _session_path(tmp_path / "runs", s)

    # complete iteration 1 only (crash the second study), then swap the
    # loss schedule and resume
    real_run_study = rsi_mod.run_study
    flaky = {"n": 0}

    def flaky_run_study(path):
        flaky["n"] += 1
        if flaky["n"] == 2:
            raise RuntimeError("stop after iteration 1")
        return real_run_study(path)

    monkeypatch.setattr(rsi_mod, "run_study", flaky_run_study)
    r1 = run_rsi_session(spath)
    assert r1["status"] == "interrupted"

    monkeypatch.setattr(rsi_mod, "run_study", real_run_study)
    _install_fake(monkeypatch, losses[2])
    result = run_rsi_session(spath)
    assert result["status"] == "completed"
    it1, it2 = result["iterations"]
    study2 = load_study(str(Path(tmp_path / "runs" / "studies"
                                  / f'{it2["study_id"]}.json')))
    # iteration 2's baseline is iteration 1's winner config
    assert study2["baseline_config_hash"] == it1["winner"]["config_hash"]
    # the baseline candidate equals the winner config carried forward
    base_cands = [c for c in study2["candidates"]
                  if c["config_hash"] == study2["baseline_config_hash"]]
    assert base_cands and base_cands[0]["config"]["model"]["n_layer"] == 2
    assert result["best"]["metric_value"] == 1.8
    assert it2["winner"]["beats_previous"] is True


def test_rsi_stops_on_no_improvement(tmp_path, monkeypatch):
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.0, 2: 2.5}))
    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=3),
                       runs_dir=str(tmp_path / "runs"))
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    assert result["status"] == "stopped_no_improvement"
    # iteration 1 establishes the best (2.0); iteration 2's winners
    # (2.0, 2.5) beat nothing strictly -> stop after iteration 1...
    # (grid here: n_layer=1 -> 2.0 ties, n_layer=2 -> 2.5 worse, so
    # iteration 2 stops.)
    assert len(result["iterations"]) == 2
    assert result["best"]["metric_value"] == 2.0


# ===========================================================================
# Failures and clean stops
# ===========================================================================

def test_rsi_stops_when_no_candidate_recommended(tmp_path, monkeypatch):
    losses = _loss_by_nlayer({1: 2.0, 2: 2.0})
    fail = None
    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=2),
                       runs_dir=str(tmp_path / "runs"))
    spath = _session_path(tmp_path / "runs", s)

    # iteration 1 fails entirely
    fail_hashes = None
    captured = {}

    def losing(cfg):
        captured["h"] = cfg.config_hash()
        return 2.0

    def _install_fail():
        nonlocal fail
        import src.research.rsi as r
        # mark every candidate of the first study failed via runner raise
        def fake_factory():
            class F:
                def __init__(self, cfg, runs_dir, parent_checkpoint=None):
                    self.cfg, self.runs_dir = cfg, Path(runs_dir)
                    self.run_id = "fx" + uuid.uuid4().hex[:6]
                def run(self):
                    raise RuntimeError("boom")
            return F
        monkeypatch.setattr(sweep_mod, "ExperimentRunner", fake_factory())
    _install_fail()
    r1 = run_rsi_session(spath)
    assert r1["status"] == "stopped_no_recommendation"
    assert r1["best"] is None

    # healthy again: resume establishes a best
    _install_fake(monkeypatch, losses)
    r2 = run_rsi_session(spath)
    assert r2["best"] is not None


def test_rsi_interrupted_study_failure_is_safe_and_resumable(tmp_path, monkeypatch):
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=2),
                       runs_dir=str(tmp_path / "runs"))
    spath = _session_path(tmp_path / "runs", s)

    real_run_study = rsi_mod.run_study
    flaky = {"n": 0}

    def flaky_run_study(path):
        flaky["n"] += 1
        if flaky["n"] == 2:
            raise RuntimeError("simulated crash mid-session")
        return real_run_study(path)

    monkeypatch.setattr(rsi_mod, "run_study", flaky_run_study)
    r1 = run_rsi_session(spath)
    assert r1["status"] == "interrupted"
    assert len(r1["iterations"]) == 1
    first_study = r1["iterations"][0]["study_id"]

    monkeypatch.setattr(rsi_mod, "run_study", real_run_study)
    # iteration 1 is reused; iteration 2 gets a strictly better loss
    # schedule so its winner beats iteration 1's best (2.0) instead of
    # tying the carried-forward baseline under the same constant schedule
    _install_fake(monkeypatch, (lambda cfg: 1.8 if cfg.model.n_layer == 2
                                else 1.9))
    r2 = run_rsi_session(spath)
    assert r2["status"] == "completed"
    assert len(r2["iterations"]) == 2
    # iteration 1 reused, not recreated
    assert r2["iterations"][0]["study_id"] == first_study


# ===========================================================================
# Boundaries
# ===========================================================================

def test_rsi_never_promotes_automatically(tmp_path, monkeypatch):
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    s = create_session(_spec(tmp_path, _params(tmp_path)),
                       runs_dir=str(tmp_path / "runs"))
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    assert result["status"] == "completed"
    runs = tmp_path / "runs"
    assert not (runs / "promotion_requests").exists()
    assert not (tmp_path / "versions").exists()
    assert result["best"].get("promoted_version") is None


def test_rsi_baseline_config_never_mutated(tmp_path, monkeypatch):
    original = _tiny_config(tmp_path)
    original_hash = original.config_hash()
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    s = create_session(_spec(tmp_path, _params(tmp_path)),
                       runs_dir=str(tmp_path / "runs"))
    run_rsi_session(_session_path(tmp_path / "runs", s))
    assert original.config_hash() == original_hash
    # session kept the original baseline untouched
    on_disk = json.loads(Path(_session_path(tmp_path / "runs", s)).read_text())
    assert on_disk["original_baseline_config_hash"] == original_hash


def test_rsi_deterministic_proposals_across_sessions(tmp_path, monkeypatch):
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    s1 = create_session(_spec(tmp_path, _params(tmp_path)),
                        runs_dir=str(tmp_path / "a"))
    s2 = create_session(_spec(tmp_path, _params(tmp_path)),
                        runs_dir=str(tmp_path / "b"))
    r1 = run_rsi_session(_session_path(tmp_path / "a", s1))
    r2 = run_rsi_session(_session_path(tmp_path / "b", s2))
    st1 = load_study(str(tmp_path / "a" / "studies"
                         / f'{r1["iterations"][0]["study_id"]}.json'))
    st2 = load_study(str(tmp_path / "b" / "studies"
                         / f'{r2["iterations"][0]["study_id"]}.json'))
    h1 = [c["config_hash"] for c in st1["candidates"]]
    h2 = [c["config_hash"] for c in st2["candidates"]]
    assert h1 == h2
    assert st1["study_id"] != st2["study_id"]


def test_rsi_metric_direction_maximize(tmp_path, monkeypatch):
    # tokens_per_sec: higher wins
    _install_fake(monkeypatch,
                  (lambda cfg: None))  # placeholder, overridden below

    class MaxFake:
        def __init__(self, cfg, runs_dir, parent_checkpoint=None):
            self.cfg, self.runs_dir = cfg, Path(runs_dir)
            self.run_id = "mx" + uuid.uuid4().hex[:6]
        def run(self):
            rd = self.runs_dir / self.run_id
            rd.mkdir(parents=True)
            cfg = self.cfg
            val = cfg.dataset.validation_path
            tps = 100.0 if cfg.model.n_layer == 1 else 50.0
            _write_json(rd / "metadata.json", {
                "run_id": self.run_id, "status": "COMPLETED",
                "seed": cfg.seed, "config_hash": cfg.config_hash(),
                "config": cfg.to_dict(),
                "train_dataset_hash": cfg.dataset_hash(cfg.dataset.train_path),
                "val_dataset_hash": cfg.dataset_hash(val) if val else None,
                "torch_threads": 1,
                "num_threads": cfg.training.num_threads,
                "system_info": {}, "git_commit": "unknown",
                "core_file_hashes": {},
            })
            _write_json(rd / "summary.json", {
                "run_id": self.run_id, "status": "COMPLETED",
                "final_val_loss": 2.0, "tokens_per_sec": tps,
            })
            torch.save(_ckpt_payload(cfg, 7.0), rd / "checkpoint.pt")
            return {"run_id": self.run_id, "status": "COMPLETED"}

    monkeypatch.setattr(sweep_mod, "ExperimentRunner", MaxFake)
    s = create_session(_spec(tmp_path, _params(tmp_path),
                             metric="tokens_per_sec", max_iterations=1),
                       runs_dir=str(tmp_path / "runs"))
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    assert result["iterations"][0]["winner"]["candidate_id"] == "cand_001"


# ===========================================================================
# CLI
# ===========================================================================

# ===========================================================================
# Mark 4.1: weight-level carry-forward
# ===========================================================================

def _state_sha256(state_dict) -> str:
    """Hash a state dict exactly as runners record it:
    sorted key + b'|' + raw tensor bytes."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        h.update(k.encode())
        h.update(b"|")
        h.update(state_dict[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _lr_params() -> list:
    """Arch-neutral sweep axis: learning rate is excluded from the
    compatibility fingerprint, so candidates stay comparable and the
    parent checkpoint's architecture remains valid across iterations."""
    return [{"name": "training.learning_rate", "type": "categorical",
             "values": [3e-4, 1e-3]}]


def _lr_sched(worse, better):
    """Config-keyed loss schedule: lr < 5e-4 -> `worse`, else `better`."""
    return (lambda cfg: worse if cfg.training.learning_rate < 5e-4 else better)


def _crash_after_iter1(monkeypatch, spath):
    """Interrupt the session while iteration 2's study is executing:
    iteration 1 holds its persisted winner record, iteration 2 is unwon
    and resumable."""
    real_run_study = rsi_mod.run_study
    flaky = {"n": 0}

    def flaky_run_study(path):
        flaky["n"] += 1
        if flaky["n"] == 2:
            raise RuntimeError("crash while iteration 2 starts")
        return real_run_study(path)

    monkeypatch.setattr(rsi_mod, "run_study", flaky_run_study)
    r1 = run_rsi_session(spath)
    assert r1["status"] == "interrupted"
    assert len(r1["iterations"]) == 1
    monkeypatch.setattr(rsi_mod, "run_study", real_run_study)
    return r1


def _ckpt_payload(cfg, w):
    """A checkpoint payload that passes the REAL load_checkpoint_state.
    w may be a scalar (fresh start) or the parent's tensor (+1.0 drift)."""
    return {
        "model_state_dict": {"w": (w if torch.is_tensor(w)
                                   else torch.full((2, 2), w))},
        "optimizer_state_dict": {"state": {}, "param_groups": [{}]},
        "step": 1,
        "epoch": 1,
        "best_val_loss": 1.0,
        "model_config": {k: getattr(cfg.model, k) for k in
                         ("vocab_size", "n_layer", "n_head", "n_embd",
                          "block_size")},
    }


def _install_fake_ckpt(monkeypatch, loss_fn, fail=None):
    """Fake runner with weight-level carry-forward: a parent checkpoint is
    validated by the REAL load_checkpoint_state in __init__ (missing,
    corrupt or arch-incompatible parents hard-fail the candidate -- never
    a silent random-init fallback), provenance is recorded in the run
    metadata, and a child checkpoint is saved for later iterations. Child
    weights derive from the parent's weights (+1.0 on tensor 'w')."""
    class CkptRunner:
        def __init__(self, cfg, runs_dir, parent_checkpoint=None):
            self.cfg, self.runs_dir = cfg, Path(runs_dir)
            self.run_id = "ck" + uuid.uuid4().hex[:6]
            self.parent = parent_checkpoint
            self.parent_state = None
            if parent_checkpoint:
                state = load_checkpoint_state(
                    parent_checkpoint, expected_model_config=cfg.model)
                self.parent_state = state["model_state_dict"]

        def run(self):
            h = self.cfg.config_hash()
            if fail and h in fail:
                raise RuntimeError("simulated candidate failure")
            rd = self.runs_dir / self.run_id
            rd.mkdir(parents=True)
            cfg = self.cfg
            val = cfg.dataset.validation_path
            meta = {
                "run_id": self.run_id,
                "experiment_name": cfg.experiment_name,
                "status": "COMPLETED",
                "seed": cfg.seed,
                "config_hash": h,
                "config": cfg.to_dict(),
                "train_dataset_hash": cfg.dataset_hash(cfg.dataset.train_path),
                "val_dataset_hash": cfg.dataset_hash(val) if val else None,
                "torch_threads": 1,
            }
            if self.parent:
                meta["initialized_from"] = {
                    "checkpoint": str(self.parent),
                    "initial_model_state_sha256":
                        _state_sha256(self.parent_state),
                }
            _write_json(rd / "metadata.json", meta)
            _write_json(rd / "summary.json", {
                "run_id": self.run_id,
                "status": "COMPLETED",
                "final_val_loss": loss_fn(cfg),
            })
            w = (self.parent_state["w"] + 1.0) if self.parent_state else 7.0
            torch.save(_ckpt_payload(cfg, w), rd / "checkpoint.pt")
            return {"run_id": self.run_id, "status": "COMPLETED",
                    "run_dir": str(rd)}

    monkeypatch.setattr(sweep_mod, "ExperimentRunner", CkptRunner)


def test_rsi_weight_lineage_and_provenance(tmp_path, monkeypatch):
    _install_fake_ckpt(monkeypatch, _lr_sched(2.5, 2.0))
    s = create_session(_spec(tmp_path, _lr_params(), max_iterations=2),
                       runs_dir=str(tmp_path / "runs"))
    spath = _session_path(tmp_path / "runs", s)
    r1 = _crash_after_iter1(monkeypatch, spath)
    it1 = r1["iterations"][0]
    runs = tmp_path / "runs"
    parent = runs / it1["winner"]["run_id"] / "checkpoint.pt"
    assert parent.exists()
    before = hashlib.sha256(parent.read_bytes()).hexdigest()

    result = run_rsi_session(spath)
    it2 = result["iterations"][1]
    expected_hash = _state_sha256(
        load_checkpoint_state(str(parent))["model_state_dict"])

    m1 = json.loads((runs / "studies" / f'{it1["study_id"]}.json').read_text())
    assert m1["parent_checkpoint"] is None
    m2 = json.loads((runs / "studies" / f'{it2["study_id"]}.json').read_text())
    assert m2["parent_checkpoint"] == str(parent)
    # every executed iteration-2 candidate records provenance matching
    # the parent's actual tensors
    for cand in m2["candidates"]:
        if cand["run_id"] is None:
            continue
        meta = json.loads(
            (runs / cand["run_id"] / "metadata.json").read_text())
        assert meta["initialized_from"]["checkpoint"] == str(parent)
        assert (meta["initialized_from"]["initial_model_state_sha256"]
                == expected_hash)
    # parent checkpoint bytes are untouched by child runs
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == before
    # winner record carries full lineage, and it survives persistence
    assert it2["winner"]["parent_run_id"] == it1["winner"]["run_id"]
    assert it2["winner"]["parent_checkpoint"] == str(parent)
    assert it2["winner"]["parent_checkpoint_sha256"] == before
    assert it2["winner"]["checkpoint_sha256"] is not None
    on_disk = json.loads(Path(spath).read_text())
    assert on_disk["iterations"][1]["winner"]["parent_run_id"] == \
        it1["winner"]["run_id"]
    assert on_disk["best"]["checkpoint_sha256"] is not None
    assert not (runs / "promotion_requests").exists()


def test_rsi_invalid_parent_checkpoint_fails_safely(tmp_path, monkeypatch):
    """A missing, corrupt or arch-incompatible previous winner checkpoint
    is caught by the integrity gate BEFORE the next study is created: the
    session stops unverified, no candidate ever trains from it (no
    silent random-init fallback), and the iteration-1 winner and session
    best are retained."""
    def mutate_missing(p):
        p.unlink()

    def mutate_corrupt(p):
        p.write_bytes(b"not a checkpoint")

    def mutate_arch(p):
        data = torch.load(str(p), map_location="cpu", weights_only=False)
        data["model_config"]["n_layer"] = 99
        torch.save(data, str(p))

    for name, mutate in [("missing", mutate_missing),
                         ("corrupt", mutate_corrupt),
                         ("arch_mismatch", mutate_arch)]:
        runs = tmp_path / f"runs_{name}"
        s = create_session(
            _spec(tmp_path, _lr_params(), max_iterations=2, name=f"rsi-{name}"),
            runs_dir=str(runs))
        spath = _session_path(runs, s)
        _install_fake_ckpt(monkeypatch, _lr_sched(2.5, 2.0))
        r1 = _crash_after_iter1(monkeypatch, spath)
        parent = runs / r1["iterations"][0]["winner"]["run_id"] / "checkpoint.pt"
        assert parent.exists()
        mutate(parent)
        result = run_rsi_session(spath)
        assert result["status"] == "stopped_unverified_checkpoint", name
        # the unverified parent stops the session BEFORE a new study is
        # created: the crash left 2 manifests (executed iter-1 study +
        # interrupted iter-2 study); the gate adds no third
        assert len(result["iterations"]) == 1, name
        assert len(list((runs / "studies").glob("*.json"))) == 2, name
        # iteration 1's winner and the session best survive the stop
        assert result["best"]["iteration"] == 1, name
        assert result["best"]["candidate_id"] == r1["best"]["candidate_id"], name
        assert result["iterations"][0]["winner"]["run_id"] == \
            r1["iterations"][0]["winner"]["run_id"], name


def test_rsi_winner_missing_checkpoint_not_recorded(tmp_path, monkeypatch):
    """A recommended winner whose run produced no checkpoint is never
    recorded as winner (nor advanced as parent); the session stops as
    unverified instead of advancing."""
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}),
                  save_ckpt=False)
    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=2),
                       runs_dir=str(tmp_path / "runs"))
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    assert result["status"] == "stopped_unverified_checkpoint"
    assert result["iterations"][0]["winner"] is None
    assert result["iterations"][0]["study_id"] is not None
    assert result["best"] is None
    # nothing was carried forward: only the iteration-1 study exists
    assert len(list((tmp_path / "runs" / "studies").glob("*.json"))) == 1


def test_rsi_tampered_winner_checkpoint_not_carried_forward(tmp_path,
                                                            monkeypatch):
    """A winner whose checkpoint bytes no longer match its recorded
    SHA-256 digest (replaced by a still-valid but different checkpoint
    between invocations) is not used as the next iteration's parent."""
    _install_fake_ckpt(monkeypatch, _lr_sched(2.5, 2.0))
    s = create_session(_spec(tmp_path, _lr_params(), max_iterations=2),
                       runs_dir=str(tmp_path / "runs"))
    spath = _session_path(tmp_path / "runs", s)
    r1 = _crash_after_iter1(monkeypatch, spath)
    parent = tmp_path / "runs" / r1["iterations"][0]["winner"]["run_id"] \
        / "checkpoint.pt"
    recorded = r1["iterations"][0]["winner"]["checkpoint_sha256"]
    assert recorded is not None
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == recorded
    cfg = _tiny_config(tmp_path)
    torch.save(_ckpt_payload(cfg, 9.0), parent)  # valid bytes, new digest
    result = run_rsi_session(spath)
    assert result["status"] == "stopped_unverified_checkpoint"
    assert len(result["iterations"]) == 1
    # crash left 2 manifests (executed iter-1 + interrupted iter-2);
    # the gate added no third
    assert len(list((tmp_path / "runs" / "studies").glob("*.json"))) == 2
    assert result["best"]["iteration"] == 1
    assert result["best"]["candidate_id"] == r1["best"]["candidate_id"]
    assert result["best"]["checkpoint_sha256"] == recorded


def test_rsi_first_winner_flagged_bootstrap(tmp_path, monkeypatch):
    """Without a prior session best, the first winner's beats_previous is a
    bootstrap artifact: it is flagged is_bootstrap=True, while a later
    winner (compared against the running best) is a proven improvement
    and is_bootstrap=False."""
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=2),
                       runs_dir=str(tmp_path / "runs"))
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    it1, it2 = result["iterations"]
    assert it1["winner"]["is_bootstrap"] is True
    assert it2["winner"]["is_bootstrap"] is False
    # iteration 2 ties the running best (2.0) -> no improvement, honest stop
    assert result["status"] == "stopped_no_improvement"
    assert result["best"]["iteration"] == 1


def test_rsi_weight_runs_keep_cumulative_budgets(tmp_path, monkeypatch):
    s = create_session(_spec(tmp_path, _lr_params(), max_iterations=3,
                             max_candidates=4),
                       runs_dir=str(tmp_path / "runs"))
    spath = _session_path(tmp_path / "runs", s)
    _install_fake_ckpt(monkeypatch, _lr_sched(2.5, 2.0))
    r1 = _crash_after_iter1(monkeypatch, spath)
    # iteration 2 improves (fresh schedule), so iteration 3 is reached
    # and sees the exhausted session-wide candidate budget
    _install_fake_ckpt(monkeypatch, _lr_sched(1.5, 1.8))
    result = run_rsi_session(spath)
    assert result["status"] == "stopped_budget_exhausted"
    started, _ = _session_usage(tmp_path / "runs")
    assert started == 4
    assert len(result["iterations"]) == 2
    # 3 study manifests: iter-1 executed + interrupted iter-2 study
    # (all pending) + resumed iter-2 study
    assert len(list((tmp_path / "runs" / "studies").glob("*.json"))) == 3


def test_rsi_baseline_checkpoint_seeds_iteration_1(tmp_path, monkeypatch):
    cfg = _tiny_config(tmp_path)
    ext = tmp_path / "external.pt"
    torch.save(_ckpt_payload(cfg, 5.0), ext)
    s = create_session(
        _spec(tmp_path, _lr_params(), max_iterations=1,
              baseline_checkpoint=str(ext)),
        runs_dir=str(tmp_path / "runs"))
    on_disk = json.loads(Path(_session_path(tmp_path / "runs", s)).read_text())
    assert on_disk["baseline_checkpoint"] == str(ext)
    _install_fake_ckpt(monkeypatch, _lr_sched(2.5, 2.0))
    # Also install fake baseline evaluator since the real one can't load the fake checkpoint format
    _install_fake_baseline_eval(monkeypatch, lambda cfg: 2.2)
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    assert result["status"] == "completed"
    m = json.loads((tmp_path / "runs" / "studies"
                    / f'{result["iterations"][0]["study_id"]}.json').read_text())
    assert m["parent_checkpoint"] == str(ext)
    expected = _state_sha256(load_checkpoint_state(str(ext))["model_state_dict"])
    for cand in m["candidates"]:
        meta = json.loads(
            (tmp_path / "runs" / cand["run_id"] / "metadata.json").read_text())
        assert meta["initialized_from"]["checkpoint"] == str(ext)
        assert meta["initialized_from"]["initial_model_state_sha256"] == expected
    assert result["iterations"][0]["winner"]["parent_checkpoint"] == str(ext)


def test_rsi_real_runner_later_iteration_starts_from_winner_weights(tmp_path):
    """Required real integration test: the UNFAKED runner. A two-iteration
    session proves iteration 2's runs recorded exactly the tensors of
    iteration 1's winner checkpoint as their initial weights.
    Provenance, not improvement: 5-step deterministic training does not
    guarantee a strict improvement on iteration 2."""
    s = create_session(_spec(tmp_path, _lr_params(), max_iterations=2),
                       runs_dir=str(tmp_path / "runs"))
    result = run_rsi_session(_session_path(tmp_path / "runs", s))
    assert len(result["iterations"]) == 2
    it1 = result["iterations"][0]
    assert it1["winner"] is not None
    runs = tmp_path / "runs"
    parent = runs / it1["winner"]["run_id"] / "checkpoint.pt"
    assert parent.exists()
    expected = _state_sha256(
        load_checkpoint_state(str(parent))["model_state_dict"])

    m2 = json.loads((runs / "studies"
                     / f'{result["iterations"][1]["study_id"]}.json').read_text())
    assert m2["parent_checkpoint"] == str(parent)
    seen = 0
    for cand in m2["candidates"]:
        if cand["status"] != "completed":
            continue
        meta = json.loads((runs / cand["run_id"] / "metadata.json").read_text())
        assert meta["initialized_from"]["checkpoint"] == str(parent)
        assert (meta["initialized_from"]["initial_model_state_sha256"]
                == expected)
        seen += 1
    assert seen >= 1
    assert result["iterations"][1]["winner"]["parent_run_id"] == \
        it1["winner"]["run_id"]


# ===========================================================================
# Mark 4.2 baseline evaluation
# ===========================================================================

def _install_fake_baseline_eval(monkeypatch, loss_fn):
    """Monkeypatch the rsi module's baseline evaluator to return a scripted
    loss without doing real model loading. Computes real val_dataset_hash
    from the config so the incompatibility gate passes for consistent setups."""
    class FakeBaselineEvaluator:
        def __init__(self):
            pass
        def __call__(self, checkpoint_path, baseline_config, eval_config, metric):
            # Validate checkpoint exists and is loadable (checkpoint.py)
            from src.research.checkpoint import load_checkpoint_state
            load_checkpoint_state(checkpoint_path,
                                  expected_model_config=baseline_config.model)
            # Compute real val dataset hash (same as candidates will use)
            val_hash = (baseline_config.dataset_hash(baseline_config.dataset.validation_path)
                       if baseline_config.dataset.validation_path else None)
            return {
                "checkpoint": checkpoint_path,
                "metric_value": loss_fn(baseline_config),
                "metric_name": "final_val_loss",
                "direction": "minimize",
                "val_dataset_hash": val_hash,
                "eval_config": {
                    "eval_batches": baseline_config.evaluation.eval_batches,
                    "eval_interval": baseline_config.evaluation.eval_interval,
                },
                "compatibility_fingerprint": baseline_config.compatibility_fingerprint(),
                "checkpoint_sha256": hashlib.sha256(
                    Path(checkpoint_path).read_bytes()).hexdigest(),
            }
    import src.research.rsi as rsi_mod
    monkeypatch.setattr(rsi_mod, "_evaluate_baseline_checkpoint", FakeBaselineEvaluator())


def test_rsi_baseline_evaluation_persists_record(tmp_path, monkeypatch):
    """When session has baseline_checkpoint, a baseline evaluation record is
    persisted before iteration 1: checkpoint path+SHA-256, metric name/value/
    direction, val dataset fingerprint, eval config, compatibility metadata.
    First winner has is_bootstrap=False and beats_previous against baseline."""
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    _install_fake_baseline_eval(monkeypatch, lambda cfg: 2.2)  # baseline better than both candidates
    # Create a fake parent checkpoint that the fake evaluator can validate
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)
    parent_dir = runs / "parent_run"
    parent_dir.mkdir(parents=True)
    base = _tiny_config(tmp_path)
    torch.save(_ckpt_payload(base, 7.0), parent_dir / "checkpoint.pt")
    parent_ckpt = str(parent_dir / "checkpoint.pt")

    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=1,
                             baseline_checkpoint=parent_ckpt),
                       runs_dir=str(runs))
    result = run_rsi_session(_session_path(runs, s))

    # Baseline record exists
    assert "baseline" in result
    base_rec = result["baseline"]
    assert base_rec["checkpoint"] == parent_ckpt
    assert "checkpoint_sha256" in base_rec
    assert base_rec["metric_name"] == "final_val_loss"
    assert base_rec["metric_value"] == 2.2
    assert base_rec["direction"] == "minimize"
    expected_val_hash = (base.dataset_hash(base.dataset.validation_path)
                         if base.dataset.validation_path else None)
    assert base_rec["val_dataset_hash"] == expected_val_hash
    assert "eval_config" in base_rec
    assert "compatibility_fingerprint" in base_rec

    # First winner is NOT bootstrap and beats baseline
    it = result["iterations"][0]
    assert it["winner"]["is_bootstrap"] is False
    assert it["winner"]["beats_previous"] is True  # 2.0 < 2.2
    assert result["best"]["metric_value"] == 2.0


def test_rsi_baseline_strict_improvement_gates_first_winner(tmp_path, monkeypatch):
    """Candidates worse/tied to baseline -> no best, stopped_no_improvement.
    Strictly improving -> winner recorded, is_bootstrap=False, beats_previous=True,
    session['best'] set from candidate."""
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    # Baseline equals best candidate (tie)
    _install_fake_baseline_eval(monkeypatch, lambda cfg: 2.0)
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)
    parent_dir = runs / "parent_run"
    parent_dir.mkdir(parents=True)
    base = _tiny_config(tmp_path)
    torch.save(_ckpt_payload(base, 7.0), parent_dir / "checkpoint.pt")
    parent_ckpt = str(parent_dir / "checkpoint.pt")

    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=1,
                             baseline_checkpoint=parent_ckpt),
                       runs_dir=str(runs))
    result = run_rsi_session(_session_path(runs, s))

    # Tie -> no improvement -> stopped_no_improvement, no best
    assert result["status"] == "stopped_no_improvement"
    assert result["best"] is None
    assert result["iterations"][0]["winner"]["is_bootstrap"] is False
    assert result["iterations"][0]["winner"]["beats_previous"] is False


def test_rsi_missing_corrupt_baseline_stops_before_candidates(tmp_path, monkeypatch):
    """Missing/corrupt/arch-mismatch baseline_checkpoint -> terminal stop
    with 0 study manifests, no winner, no best."""
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)

    # Missing checkpoint
    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=1,
                             baseline_checkpoint=str(runs / "missing.pt")),
                       runs_dir=str(runs))
    result = run_rsi_session(_session_path(runs, s))
    assert result["status"] == "stopped_baseline_unverified"
    assert len(result["iterations"]) == 0
    assert result["best"] is None
    assert list((runs / "studies").glob("*.json")) == []  # 0 study manifests

    # Corrupt checkpoint
    corrupt = runs / "corrupt.pt"
    corrupt.write_text("not a checkpoint")
    s2 = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=1,
                              baseline_checkpoint=str(corrupt)),
                        runs_dir=str(runs))
    result2 = run_rsi_session(_session_path(runs, s2))
    assert result2["status"] == "stopped_baseline_unverified"
    assert len(result2["iterations"]) == 0
    assert list((runs / "studies").glob("*.json")) == []  # still 0

    # Architecture mismatch
    base_mismatch = _tiny_config(tmp_path)
    base_mismatch.model.n_layer = 5  # different arch
    mismatch_dir = runs / "mismatch_run"
    mismatch_dir.mkdir(parents=True)
    torch.save(_ckpt_payload(base_mismatch, 7.0), mismatch_dir / "checkpoint.pt")
    s3 = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=1,
                              baseline_checkpoint=str(mismatch_dir / "checkpoint.pt")),
                        runs_dir=str(runs))
    result3 = run_rsi_session(_session_path(runs, s3))
    assert result3["status"] == "stopped_baseline_unverified"
    assert len(result3["iterations"]) == 0
    assert list((runs / "studies").glob("*.json")) == []  # still 0


def test_rsi_baseline_evaluation_recovery_idempotent(tmp_path, monkeypatch):
    """Existing persisted baseline record is NOT re-evaluated or replaced
    on resume; the original value is kept."""
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    _install_fake_baseline_eval(monkeypatch, lambda cfg: 2.2)
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)
    parent_dir = runs / "parent_run"
    parent_dir.mkdir(parents=True)
    base = _tiny_config(tmp_path)
    torch.save(_ckpt_payload(base, 7.0), parent_dir / "checkpoint.pt")
    parent_ckpt = str(parent_dir / "checkpoint.pt")

    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=1,
                             baseline_checkpoint=parent_ckpt),
                       runs_dir=str(runs))
    # First call completes iteration 1
    result = run_rsi_session(_session_path(runs, s))
    assert result["status"] == "completed"
    original_baseline_value = result["baseline"]["metric_value"]

    # Second call (recovery) - should reuse baseline record
    # Change the fake evaluator to return a DIFFERENT value to prove
    # the original is preserved
    _install_fake_baseline_eval(monkeypatch, lambda cfg: 999.0)
    result2 = run_rsi_session(_session_path(runs, s))
    assert result2["baseline"]["metric_value"] == original_baseline_value
    assert result2["baseline"]["metric_value"] != 999.0


def test_rsi_baseline_regression_no_best(tmp_path, monkeypatch):
    """Baseline strictly better than every candidate -> winner recorded with
    beats_previous=False (is_bootstrap=False), no session best, terminal
    stopped_no_improvement. This is the pure-regression case, distinct from
    the tie case (2.0 == 2.0)."""
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    _install_fake_baseline_eval(monkeypatch, lambda cfg: 1.5)  # strictly better than both
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)
    parent_dir = runs / "parent_run"
    parent_dir.mkdir(parents=True)
    base = _tiny_config(tmp_path)
    torch.save(_ckpt_payload(base, 7.0), parent_dir / "checkpoint.pt")
    parent_ckpt = str(parent_dir / "checkpoint.pt")

    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=1,
                             baseline_checkpoint=parent_ckpt),
                       runs_dir=str(runs))
    result = run_rsi_session(_session_path(runs, s))

    assert result["status"] == "stopped_no_improvement"
    assert result["best"] is None
    it = result["iterations"][0]
    assert it["winner"] is not None
    assert it["winner"]["is_bootstrap"] is False
    assert it["winner"]["beats_previous"] is False  # 2.0 not < 1.5
    assert result["baseline"]["metric_value"] == 1.5


def test_rsi_baseline_incompatible_comparison_stops(tmp_path, monkeypatch):
    """A persisted baseline record whose validation-dataset fingerprint does
    not match the candidates' is an incompatible comparison: terminal safe
    stop, winner not recorded as an improvement."""
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    _install_fake_baseline_eval(monkeypatch, lambda cfg: 2.2)
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)
    parent_dir = runs / "parent_run"
    parent_dir.mkdir(parents=True)
    base = _tiny_config(tmp_path)
    torch.save(_ckpt_payload(base, 7.0), parent_dir / "checkpoint.pt")
    parent_ckpt = str(parent_dir / "checkpoint.pt")

    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=1,
                             baseline_checkpoint=parent_ckpt),
                       runs_dir=str(runs))
    # Simulate a persisted baseline evaluated against a DIFFERENT val dataset
    # than the candidates will use (tampered/inconsistent record).
    s["baseline"] = {
        "checkpoint": parent_ckpt,
        "metric_value": 2.2,
        "metric_name": "final_val_loss",
        "direction": "minimize",
        "val_dataset_hash": "different-dataset-hash",
        "eval_config": {"eval_batches": 2, "eval_interval": 5},
        "compatibility_fingerprint": base.compatibility_fingerprint(),
        "checkpoint_sha256": hashlib.sha256(
            Path(parent_ckpt).read_bytes()).hexdigest(),
    }
    _write_json(Path(_session_path(runs, s)), s)
    result = run_rsi_session(_session_path(runs, s))

    assert result["status"] == "stopped_baseline_incompatible"
    assert result["best"] is None
    # The incompatible winner is not recorded
    assert all(rec.get("winner") is None for rec in result["iterations"])


def test_rsi_no_baseline_bootstrap_unchanged(tmp_path, monkeypatch):
    """No-baseline sessions keep exact 4.0/4.1 bootstrap semantics
    (guarded by test_rsi_first_winner_flagged_bootstrap)."""
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)

    s = create_session(_spec(tmp_path, _params(tmp_path), max_iterations=1),
                       runs_dir=str(runs))
    result = run_rsi_session(_session_path(runs, s))

    # No baseline record
    assert "baseline" not in result
    # First winner IS bootstrap
    assert result["iterations"][0]["winner"]["is_bootstrap"] is True
    assert result["iterations"][0]["winner"]["beats_previous"] is True
    assert result["best"]["metric_value"] == 2.0


def _rsi_cli_fixture(tmp_path, **kw):
    base = _tiny_config(tmp_path)
    cfg_path = tmp_path / "baseline.json"
    _write_json(cfg_path, base.to_dict())
    spec = {
        "name": "rsi-cli",
        "params": _params(tmp_path),
        **kw,
    }
    spec_path = tmp_path / "rsi_spec.json"
    _write_json(spec_path, spec)
    return str(cfg_path), str(spec_path)


def test_rsi_cli_create_run_status(tmp_path, monkeypatch, capsys):
    _install_fake(monkeypatch, _loss_by_nlayer({1: 2.5, 2: 2.0}))
    cfg, spec = _rsi_cli_fixture(tmp_path, max_iterations=1)
    runs = tmp_path / "runs"

    import src.research.cli as cli

    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(runs), "rsi", "create",
        "--baseline", cfg, "--spec", spec,
    ])
    assert cli.main() == 0
    sfiles = sorted((runs / "rsi").iterdir())
    assert len(sfiles) == 1 and sfiles[0].name.startswith("rsi_")

    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(runs), "rsi", "run", sfiles[0].name,
    ])
    assert cli.main() == 0

    sess = json.loads(Path(sfiles[0]).read_text())
    assert sess["status"] == "completed"

    monkeypatch.setattr(sys, "argv", [
        "ryukai", "--runs-dir", str(runs), "rsi", "status", sfiles[0].name,
    ])
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "completed" in out and "cand_002" in out
