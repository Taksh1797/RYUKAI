#!/usr/bin/env python3
"""Mark 5.3 controlled-memorization dataset.

Builds a small, balanced set of ~49 QA pairs (7 across six categories:
arithmetic, factual knowledge, basic science, programming, instructions,
simple conversation), serialized in the exact format the pipeline trains on
("Q: ...\nA: ...\n"). The set is then repeated many times so the model sees
the same handful of pairs repeatedly -- the point is to test whether the
existing 859K-parameter architecture + byte tokenizer + training objective
can MEMORIZE a small set, not scale it.

All pairs are byte-ASCII, so for this dataset a token index equals a char
index and the positional 90/10 train/val split in train.py maps to an exact
char split. Eval examples are selected only from blocks that genuinely
occur inside the training split, and that is verified, not assumed.

Outputs (isolated under data/qa_small/, never touching the big dataset):
    qa_small_pairs.json   - the 49 (category, question, answer) triples
    qa_small.txt          - the repeated training text (repeats x REPEATS)
    eval_small.json       - eval rows (load_questions schema) whose blocks
                            are verified to occur in the training split
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "qa_small"
DEFAULT_OUT = OUT_DIR / "qa_small.txt"

# 7 pairs per category, byte-ASCII, unambiguous answers.
PAIRS: list[tuple[str, str, str]] = [
    # arithmetic
    ("arithmetic", "What is 2 + 2?", "4"),
    ("arithmetic", "What is 6 * 7?", "42"),
    ("arithmetic", "What is 10 - 4?", "6"),
    ("arithmetic", "What is 9 * 9?", "81"),
    ("arithmetic", "What is 12 / 3?", "4"),
    ("arithmetic", "What is 18 + 18?", "36"),
    ("arithmetic", "What is 100 - 58?", "42"),
    # factual knowledge
    ("facts", "What is the capital of France?", "Paris"),
    ("facts", "What is the capital of Japan?", "Tokyo"),
    ("facts", "What is the largest continent?", "Asia"),
    ("facts", "How many colors are in a rainbow?", "7"),
    ("facts", "What is the biggest planet in our solar system?", "Jupiter"),
    ("facts", "What element has the symbol O?", "Oxygen"),
    ("facts", "How many days are in a common year?", "365"),
    # basic science
    ("science", "What is H2O?", "water"),
    ("science", "What planet is closest to the Sun?", "Mercury"),
    ("science", "What gas do plants take in?", "carbon dioxide"),
    ("science", "What is the chemical symbol for gold?", "Au"),
    ("science", "How many bones are in the adult human body?", "206"),
    ("science", "What force keeps us on the ground?", "gravity"),
    ("science", "What is the boiling point of water in Celsius?", "100"),
    # programming
    ("programming", "What does CPU stand for?", "Central Processing Unit"),
    ("programming", "What does RAM stand for?", "Random Access Memory"),
    ("programming", "What does HTML stand for?", "HyperText Markup Language"),
    ("programming", "What keyword starts a function in Python?", "def"),
    ("programming", "What is a variable in programming?", "a named storage for a value"),
    ("programming", "What does JSON stand for?", "JavaScript Object Notation"),
    ("programming", "What is a loop in programming?", "code that repeats"),
    # instructions
    ("instruction", "Count to 5.", "1 2 3 4 5"),
    ("instruction", "Count to 10.", "1 2 3 4 5 6 7 8 9 10"),
    ("instruction", "Name three colors.", "red blue green"),
    ("instruction", "What comes after Monday?", "Tuesday"),
    ("instruction", "Say hello in Spanish.", "Hola"),
    ("instruction", "List the first five even numbers.", "2 4 6 8 10"),
    ("instruction", "Name two fruits.", "apple banana"),
    # conversation
    ("conversation", "Hi, how are you?", "I am well, thank you"),
    ("conversation", "What is your name?", "RYUKAI"),
    ("conversation", "Can you help me?", "Yes, I can help"),
    ("conversation", "Thank you.", "You are welcome"),
    ("conversation", "Goodbye.", "Goodbye"),
    ("conversation", "Good morning!", "Good morning, how can I help?"),
    ("conversation", "Nice to meet you.", "Nice to meet you too"),
]


def build_pairs() -> list[tuple[str, str, str]]:
    return [list(p) for p in PAIRS]


def serialize(pairs: list[tuple[str, str, str]]) -> str:
    """One 'Q: ...\nA: ...\n' block per pair, in order."""
    out = []
    for _, q, a in pairs:
        out.append(f"Q: {q}\nA: {a}\n")
    assert all(ord(c) < 128 for c in "".join(out)), "dataset must be byte-ASCII"
    return "".join(out)


def build_dataset(repeats: int) -> str:
    """The same small set repeated `repeats` times, so every pair recurs."""
    one = serialize(build_pairs())
    return one * repeats


def split_index(text: str) -> int:
    """train.py: int(0.9 * len(tokens)); token index == char index here."""
    return int(0.9 * len(text))


def select_eval_examples(repeats: int) -> list[dict]:
    """Eval rows whose block is verified to occur inside the training split.

    Returns load_questions-schema rows: {id, category, question, expected,
    acceptable}. Each carries the char offset of a verified occurrence."""
    text = build_dataset(repeats)
    cut = split_index(text)
    rows = []
    seen: set[str] = set()
    for i, (_, q, a) in enumerate(build_pairs()):
        block = f"Q: {q}\nA: {a}\n"
        # locate a genuine occurrence inside the repeated text
        off = text.find(block)
        assert off >= 0 and text[off:off + len(block)] == block
        assert off + len(block) <= cut, f"pair {i} ({q!r}) is not in the training split"
        rows.append({
            "id": f"sm_{i:03d}",
            "category": _category(i),
            "question": q,
            "expected": a,
            "acceptable": [a],
            "train_split_offset": off,
        })
        seen.add(q)
    assert len(seen) == len(rows), "duplicate questions would skew recall counts"
    return rows


def _category(index: int) -> str:
    return build_pairs()[index][0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the Mark 5.3 small QA dataset")
    parser.add_argument("--repeats", type=int, default=40, help="times to repeat the set")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="training text output")
    args = parser.parse_args(argv)

    text = build_dataset(args.repeats)
    rows = select_eval_examples(args.repeats)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs_path = OUT_DIR / "qa_small_pairs.json"
    eval_path = OUT_DIR / "eval_small.json"

    pairs_path.write_text(json.dumps(
        [{"category": c, "question": q, "answer": a} for c, q, a in build_pairs()],
        indent=2), encoding="utf-8")
    Path(args.out).write_text(text, encoding="utf-8")
    # eval_small.json in the load_questions() schema (a "questions" wrapper)
    eval_path.write_text(json.dumps({"questions": rows}, indent=2), encoding="utf-8")

    by_cat: dict[str, int] = {}
    for c, _, _ in build_pairs():
        by_cat[c] = by_cat.get(c, 0) + 1
    print(f"Wrote {pairs_path.name}, {Path(args.out).name}, {eval_path.name}")
    print(f"Distinct pairs: {len(build_pairs())} | Repeats: {args.repeats} | "
          f"Training bytes: {len(text.encode('ascii')):,}")
    for cat in ["arithmetic", "facts", "science", "programming",
                "instruction", "conversation"]:
        print(f"  {cat}: {by_cat.get(cat, 0)}")
    print(f"Eval rows (verified in training split): {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
