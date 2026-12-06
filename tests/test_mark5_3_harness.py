"""Tests for the Mark 5.3 training harness prompt builder.

'Clean' prompts are the isolated eval prompt 'Q: q\\nA:'. 'Context' prompts
are the training-compatible variant: up to `ctx` chars of the real preceding
training text plus the block prefix, so the model sees exactly the context it
was trained on. Both must stay inside the 256-token window and the context
prompt must be a genuine slice of the training text (not invented).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from make_small_qa_dataset import build_dataset
from train_mark5_3 import build_context_prompts, clean_prompt, repetitive


def test_repetitive_flags_word_and_phrase_loops():
    assert repetitive("Paris Paris Paris Paris Paris")
    assert repetitive("hello world hello world hello world")
    # normal answers are not loops
    assert not repetitive("1 2 3 4 5")
    assert not repetitive("Central Processing Unit")
    assert not repetitive("")


def test_repetitive_ignores_short_words():
    # single-char 'a' repeated is not a persistent generation loop
    assert not repetitive("a a a a a a")


def text40():
    return build_dataset(40)


def _rows():
    """Minimal eval rows mirroring eval_small.json (question + expected)."""
    from make_small_qa_dataset import build_pairs
    return [{"id": f"sm_{i:03d}", "question": q, "expected": a}
            for i, (_, q, a) in enumerate(build_pairs())]


def test_clean_prompt_is_isolated_and_fits():
    for r in _rows():
        p = clean_prompt(r)
        assert p == f"Q: {r['question']}\nA:"
        assert len(p) <= 256


def test_context_prompt_is_a_real_training_slice():
    text = text40()
    prompts = build_context_prompts(text, _rows(), ctx=192)
    for r in _rows():
        p = prompts[r["id"]]
        assert p.endswith(f"Q: {r['question']}\nA:")
        assert len(p) <= 256, "context prompt must fit the 256-token window"
        # a genuine slice: the same text run occurs in the training text
        assert text.count(p) >= 1
        # it carries real preceding context, not just the bare question
        assert len(p) > len(clean_prompt(r))


def test_context_prompt_uses_second_occurrence():
    # the first occurrence has no preceding context (it starts the text);
    # the builder must pick an occurrence that has real context before it
    text = text40()
    rows = _rows()
    prompts = build_context_prompts(text, rows, ctx=192)
    for r in rows:
        assert text.count(prompts[r["id"]]) >= 1
        assert len(prompts[r["id"]]) > len(clean_prompt(r))
