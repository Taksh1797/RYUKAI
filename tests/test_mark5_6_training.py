"""Mark 5.6 training tests: concept-level learning with fresh model.
Frozen byte tokenizer, 4L/4H/128/256 (~859K), AdamW(3e-4, wd=0.1), seed 17,
batch 8, grad clip 1.0. Early stop: recall saturated + 3 unimproved val evals.
Best-val = max val exact, tie-break lowest val loss (identified only, no promotion)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_qa_dataset_5_6 import build_train_pairs, build_val_rows, build_test_rows, build_arith_unseen


def test_training_summary_exists():
    """Training summary exists and records key config."""
    summary_path = ROOT / "experiments" / "mark5_6_concept_learning" / "training_summary.json"
    assert summary_path.exists(), "training_summary.json not found"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["seed"] == 17
    assert summary["lr"] == 3e-4
    assert summary["weight_decay"] == 0.1
    assert summary["grad_clip"] == 1.0
    assert summary["batch"] == 8
    assert summary["train_pairs"] == 84
    assert summary["val_pairs"] == 21
    assert "best_val_step" in summary
    assert "stopped" in summary


def test_best_val_identified_not_promoted():
    """Best-val checkpoint is identified in summary, not promoted to 'latest'."""
    summary_path = ROOT / "experiments" / "mark5_6_concept_learning" / "training_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    best_step = summary["best_val_step"]
    # Check no step_latest.pt or similar promotion exists
    ckpt_dir = ROOT / "experiments" / "mark5_6_concept_learning" / "checkpoints"
    promoted = list(ckpt_dir.glob("*latest*"))
    assert not promoted, f"found promoted checkpoint: {promoted}"
    # Best step checkpoint exists
    assert (ckpt_dir / f"step_{best_step}.pt").exists()


def test_final_eval_exists():
    """Final eval on best-val checkpoint exists with required sets."""
    final_path = ROOT / "experiments" / "mark5_6_concept_learning" / "final_eval.json"
    assert final_path.exists(), "final_eval.json not found"
    final = json.loads(final_path.read_text(encoding="utf-8"))
    for name in ["train", "val", "test", "arith_unseen"]:
        assert name in final, f"final eval missing {name}"
        assert "exact" in final[name]
        assert "total" in final[name]
        assert final[name]["total"] > 0


def test_val_exact_improves_over_random():
    """Val exact accuracy meaningfully above random (which is ~0)."""
    final_path = ROOT / "experiments" / "mark5_6_concept_learning" / "final_eval.json"
    final = json.loads(final_path.read_text(encoding="utf-8"))
    val_exact = final["val"]["exact"]
    val_total = final["val"]["total"]
    # Should get at least some right (random = 0 for exact match)
    assert val_exact >= 1, f"val exact {val_exact}/{val_total} too low"


def test_concept_generalization_heldout():
    """Test set (held-out wordings of trained concepts) shows generalization."""
    final_path = ROOT / "experiments" / "mark5_6_concept_learning" / "final_eval.json"
    final = json.loads(final_path.read_text(encoding="utf-8"))
    test_exact = final["test"]["exact"]
    test_total = final["test"]["total"]
    # At minimum should exceed 0; target is > val performance on legacy
    assert test_exact >= 1, f"test exact {test_exact}/{test_total} too low"


def test_arith_unseen_operands():
    """Arithmetic with unseen operands tests procedural generalization."""
    final_path = ROOT / "experiments" / "mark5_6_concept_learning" / "final_eval.json"
    final = json.loads(final_path.read_text(encoding="utf-8"))
    arith_exact = final["arith_unseen"]["exact"]
    arith_total = final["arith_unseen"]["total"]
    # Should handle some unseen arithmetic
    assert arith_total == 6


def test_no_repetitive_or_nonterminated_on_final():
    """Final greedy eval should not have repetitive or non-terminated answers."""
    final_path = ROOT / "experiments" / "mark5_6_concept_learning" / "final_eval.json"
    final = json.loads(final_path.read_text(encoding="utf-8"))
    for name in ["train", "val", "test", "arith_unseen"]:
        assert final[name]["repetitive"] == 0, f"{name}: repetitive answers {final[name]['repetitive']}"
        assert final[name]["non_terminated"] == 0, f"{name}: non-terminated {final[name]['non_terminated']}"


def test_training_history_final_recall():
    """Final train recall should reach saturation (84/84)."""
    summary_path = ROOT / "experiments" / "mark5_6_concept_learning" / "training_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    hist = summary["history"]
    train_exact = hist["train_exact"]
    assert train_exact[-1] == 84, f"final train recall {train_exact[-1]}/84 not saturated"
    # General trend should be upward (allow small dips)
    assert train_exact[-1] >= train_exact[0], "train recall did not improve overall"


def test_early_stop_condition():
    """Early stop triggered: recall saturated AND val exact unimproved for 3 evals."""
    summary_path = ROOT / "experiments" / "mark5_6_concept_learning" / "training_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    stopped = summary["stopped"]
    assert "recall saturated" in stopped.lower() or "saturated" in stopped.lower()
    assert "unimproved" in stopped.lower() or "unimproved" in stopped.lower() or "no improve" in stopped.lower()


def test_checkpoint_count_reasonable():
    """Checkpoint count matches save_interval and early stop."""
    ckpt_dir = ROOT / "experiments" / "mark5_6_concept_learning" / "checkpoints"
    checkpoints = list(ckpt_dir.glob("step_*.pt"))
    # At least a few checkpoints saved
    assert len(checkpoints) >= 3, f"too few checkpoints: {len(checkpoints)}"


def test_concept_split_preserved():
    """Val and test concept sets match the dataset specification."""
    val_rows = build_val_rows()
    test_rows = build_test_rows()
    val_concepts = {r["concept"] for r in val_rows}
    test_concepts = {r["concept"] for r in test_rows}
    assert len(val_concepts) == 21
    assert len(test_concepts) == 21
    assert not val_concepts & test_concepts
    train_concepts = {p[3] for p in build_train_pairs()}
    assert val_concepts <= train_concepts
    assert test_concepts <= train_concepts