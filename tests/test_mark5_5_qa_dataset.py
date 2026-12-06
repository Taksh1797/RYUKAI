"""Mark 5.5 dataset tests: 98-pair balanced train set, paraphrase val/test,
unseen-operand arithmetic diagnostic. No question string may appear in more
than one set; every val/test row must paraphrase a train concept."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_qa_dataset_5_5 import (
    END,
    build_arith_unseen,
    build_train_pairs,
    build_val_rows,
)
from make_small_qa_dataset import build_pairs as build_legacy_pairs


def _all_rows():
    from make_qa_dataset_5_5 import build_test_rows
    return (build_train_pairs(), build_val_rows(),
            build_test_rows(), build_arith_unseen())


def test_train_is_98_pairs_14_per_category():
    pairs = build_train_pairs()
    assert len(pairs) == 98
    cats = [p[0] for p in pairs]
    for c in ["arithmetic", "facts", "science", "programming",
              "instruction", "conversation", "unknown"]:
        assert cats.count(c) == 14, f"{c}: {cats.count(c)} != 14"


def test_train_reuses_all_existing_42_pairs():
    legacy = {(q, a) for _, q, a in build_legacy_pairs()}
    mine = {(q, a) for _, q, a, _ in build_train_pairs()}
    missing = legacy - mine
    assert not missing, f"legacy pairs dropped: {sorted(missing)[:3]}"


def test_question_strings_unique_across_all_sets():
    train, val, test, diag = _all_rows()
    seen = {}
    for name, rows in [("train", train), ("val", val), ("test", test),
                       ("arith_unseen", diag)]:
        for i, r in enumerate(rows):
            q = r[1] if isinstance(rows[0], tuple) else r["question"]
            key = q.casefold()
            assert key not in seen, f"{name}[{i}] {q!r} duplicates {seen[key]}"
            seen[key] = name


def test_val_and_test_rows_paraphrase_train_concepts():
    concepts = {p[3] for p in build_train_pairs()}
    for name, rows in [("val", build_val_rows()),
                       ("test", _all_rows()[2])]:
        for r in rows:
            assert r["concept"] in concepts, f"{name} {r['id']}: unknown concept {r['concept']!r}"
            assert r["question"].casefold() not in {
                p[1].casefold() for p in build_train_pairs()
            }, f"{name} {r['id']}: question string copied from train"


def test_arith_unseen_operands_disjoint_from_train():
    num = re.compile(r"\d+")
    train_num = set()
    for p in build_train_pairs():
        if p[0] == "arithmetic":
            train_num |= set(num.findall(p[1]))
    for r in build_arith_unseen():
        ops = set(num.findall(r["question"]))
        assert not ops & train_num, f"{r['id']}: operands {ops & train_num} seen in train"
        # and the expected answer must actually equal the computed value
        q = r["question"].lower().replace("what is ", "")
        a, b = [int(x) for x in num.findall(q)]
        op = "+" if "+" in q else ("-" if "-" in q else ("*" if "*" in q else "/"))
        expect = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[op]
        assert str(round(expect)) == r["expected"], f"{r['id']}: {a} {op} {b} != {r['expected']}"


def test_unknown_category_answers_uniform():
    unknown = [p for p in build_train_pairs() if p[0] == "unknown"]
    assert len(unknown) == 14
    answers = {p[2].lower().rstrip(".") for p in unknown}
    assert answers == {"i do not know"}, f"unknown answers not uniform: {answers}"


def test_all_sets_byte_ascii_terminator_free():
    train, val, test, diag = _all_rows()
    chunks = [f"{q} {a}" for _, q, a, _ in train]
    chunks += [f"{r['question']} {r['expected']}" for r in val + test + diag]
    blob = "\n".join(chunks)
    assert all(ord(c) < 128 for c in blob), "non-ASCII in dataset"
    assert chr(END) not in blob, "terminator byte present in data"
    assert "\x00" not in blob, "PAD byte present in data"


def test_rows_follow_eval_schema():
    for name, rows in [("val", build_val_rows()),
                       ("test", _all_rows()[2]),
                       ("arith_unseen", build_arith_unseen())]:
        for r in rows:
            assert set(r) == {"id", "category", "question", "expected",
                             "acceptable", "concept"}, f"{name} schema drift: {set(r)}"
            assert r["expected"] in r["acceptable"], f"{name} {r['id']}: expected not acceptable"
        assert len({r["question"] for r in rows}) == len(rows), f"{name}: duplicate questions"
