"""Self-checks for the Mark 5.3 small-dataset builder.

The point of the dataset is controlled memorization, so the properties that
matter are mechanical and must hold exactly:
- every pair is byte-ASCII (token index == char index, so the 90/10 token
  split in train.py is an exact char split);
- the serialization is the pipeline's own 'Q: ...\\nA: ...\\n' block format;
- the training text is exactly `repeats` copies of the distinct set;
- every evaluated example genuinely occurs inside the training split.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from make_small_qa_dataset import (
    PAIRS,
    build_dataset,
    build_pairs,
    select_eval_examples,
    serialize,
    split_index,
)

CATEGORIES = {"arithmetic", "facts", "science", "programming",
              "instruction", "conversation"}


def test_pairs_are_balanced_across_six_categories():
    counts = {}
    for cat, _, _ in build_pairs():
        counts[cat] = counts.get(cat, 0) + 1
    assert set(counts) == CATEGORIES
    assert all(n == 7 for n in counts.values()), counts
    assert 35 <= len(PAIRS) <= 50


def test_dataset_is_byte_ascii():
    text = build_dataset(2)
    assert text.encode("ascii").decode("ascii") == text


def test_serialization_matches_pipeline_block_format():
    text = serialize([("arithmetic", "What is 2 + 2?", "4")])
    assert text == "Q: What is 2 + 2?\nA: 4\n"


def test_training_text_is_exact_repetition():
    one = serialize(build_pairs())
    assert build_dataset(5) == one * 5


def test_eval_examples_occur_in_training_split():
    text = build_dataset(40)
    cut = split_index(text)
    rows = select_eval_examples(40)
    assert len(rows) == len(build_pairs())
    for r in rows:
        block = f"Q: {r['question']}\nA: {r['expected']}\n"
        off = r["train_split_offset"]
        assert text[off:off + len(block)] == block
        # the whole block is inside the train split, not straddling the cut
        assert off + len(block) <= cut


def test_eval_questions_are_unique():
    rows = select_eval_examples(40)
    qs = [r["question"] for r in rows]
    assert len(qs) == len(set(qs))


def test_dataset_is_long_enough_for_a_block():
    # train.py requires the train split to exceed the 256-token context
    assert split_index(build_dataset(1)) > 257
