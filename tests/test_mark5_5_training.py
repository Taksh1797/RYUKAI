"""Mark 5.5 training-harness tests (no trained model required)."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_model import check_answer
from make_qa_dataset_5_5 import (
    build_arith_unseen,
    build_test_rows,
    build_train_pairs,
    build_val_rows,
)
from train_mark5_4 import END
from train_mark5_5 import best_val_checkpoint, build_row, split_5_5

CATS = ["arithmetic", "facts", "science", "programming",
        "instruction", "conversation", "unknown"]


def test_split_is_balanced_84_14():
    train, val = split_5_5(build_train_pairs())
    assert len(train) == 84 and len(val) == 14
    assert not {p[1] for p in train} & {p[1] for p in val}
    for c in CATS:
        assert [p[0] for p in val].count(c) == 2, f"val {c} != 2"
        assert [p[0] for p in train].count(c) == 12, f"train {c} != 12"


def test_rows_mask_prompt_and_train_answer():
    for p in build_train_pairs():
        x, y = build_row(p)
        m = len(f"Q: {p[1]}\nA: ")
        assert len(x) == len(y)
        assert y[:m - 1].tolist() == [-1] * (m - 1), f"prompt not masked: {p[1]!r}"
        assert y[m - 1] == ord(p[2][0]), f"first trained token wrong: {p[1]!r}"
        assert END not in x.tolist(), "terminator byte in input"


def test_eval_sets_pass_strict_checker():
    rows = build_val_rows() + build_test_rows() + build_arith_unseen()
    for r in rows:
        assert check_answer(r, r["expected"])["exact"], f"{r['id']}: expected must match"
        assert not check_answer(r, r["question"])["exact"], f"{r['id']}: question echo"
        assert not check_answer(r, "")["exact"], f"{r['id']}: empty"
        assert not check_answer(r, r["expected"] * 5)["exact"], f"{r['id']}: repetition"
    num = re.compile(r"(\d+)\s*([+\-*/])\s*(\d+)")
    for r in rows:
        m = num.search(r["question"])
        if not m:
            continue
        a, op, b = m.groups()
        expect = {"+": int(a) + int(b), "-": int(a) - int(b),
                  "*": int(a) * int(b), "/": int(a) / int(b)}[op]
        assert r["expected"] in (str(int(expect)), str(round(expect))), \
            f"{r['id']}: expected {r['expected']!r} != computed {expect}"


def test_best_val_checkpoint_picks_max_exact_tiebreak_loss():
    recs = [
        {"step": 500, "val_exact": 5, "val_total": 14, "val_loss": 4.0},
        {"step": 750, "val_exact": 8, "val_total": 14, "val_loss": 3.2},
        {"step": 1000, "val_exact": 8, "val_total": 14, "val_loss": 2.9},
        {"step": 1250, "val_exact": 6, "val_total": 14, "val_loss": 2.1},
    ]
    assert best_val_checkpoint(recs) == 1000
