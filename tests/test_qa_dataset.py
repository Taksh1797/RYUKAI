"""Tests for the Mark 5.1 QA dataset generator (scripts/make_qa_dataset.py)."""

import json
import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from make_qa_dataset import build_dataset, load_eval_questions


def test_dataset_is_nonempty_text():
    text = build_dataset()
    assert isinstance(text, str)
    assert len(text) > 50_000  # meaningful dataset, well above the old 2KB


def test_dataset_within_target_size():
    text = build_dataset()
    assert len(text.encode("utf-8")) <= 300_000  # target 100-300KB


def test_dataset_all_lines_are_qa_blocks():
    text = build_dataset()
    lines = [ln for ln in text.split("\n") if ln.strip()]
    assert len(lines) % 2 == 0, "dataset must be even count of Q/A lines"
    for i in range(0, len(lines), 2):
        assert lines[i].startswith("Q: "), f"bad question line {i}: {lines[i]!r}"
        assert lines[i + 1].startswith("A: "), f"bad answer line {i+1}: {lines[i+1]!r}"
        assert lines[i][3:].strip(), f"empty question at line {i}"
        assert lines[i + 1][3:].strip(), f"empty answer at line {i+1}"


def test_dataset_no_duplicate_qa_pairs():
    text = build_dataset()
    lines = [ln for ln in text.split("\n") if ln.strip()]
    pairs = set()
    for i in range(0, len(lines), 2):
        pair = (lines[i], lines[i + 1])
        assert pair not in pairs, f"duplicate pair: {pair}"
        pairs.add(pair)


def test_dataset_includes_required_categories():
    text = build_dataset()
    for marker in [
        "What is 17 + 24?",          # arithmetic (generated, not in eval set)
        "capital of Italy",           # facts
        "H2O",                        # everyday science (as answer to water formula)
        "Graphics Processing Unit",   # programming
        "Count to 10",                # instructions
        "Hello",                      # conversation
        "I don't know",               # unknown-answer examples
    ]:
        assert marker in text, f"missing category marker: {marker!r}"


def test_dataset_excludes_eval_questions():
    """Original 35 eval questions must not leak into training data."""
    text = build_dataset()
    eval_questions = load_eval_questions()
    for q in eval_questions:
        # Exact question text must not appear in the dataset
        assert f"Q: {q}\n" not in text, f"eval question leaked: {q!r}"


def test_dataset_excludes_heldout_questions():
    """Held-out eval set (Phase 3) must also never appear in training data.
    Regression for Mark 5.1 Phase 2: saturated arithmetic ranges caused
    held-out questions to collide with generated training pairs."""
    text = build_dataset()
    data = json.loads((ROOT / "eval_heldout.json").read_text(encoding="utf-8"))
    for q in data["questions"]:
        assert f"Q: {q['question']}\n" not in text, f"held-out question leaked: {q['question']!r}"


def test_dataset_is_deterministic():
    assert build_dataset() == build_dataset()
