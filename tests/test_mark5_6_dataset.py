"""Mark 5.6 dataset tests: 42 concepts × 3 wordings (2 train, 1 held-out),
concept-grouped 21/21 val/test split, heldout_unknown probe, arith_unseen reuse.
All question strings globally unique (casefold); no leakage; byte-ASCII."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_qa_dataset_5_6 import (
    END,
    build_arith_unseen,
    build_heldout_unknown,
    build_train_pairs,
    build_val_rows,
    build_test_rows,
    validate_all,
)
from make_small_qa_dataset import build_pairs as build_legacy_pairs


def _all_rows():
    return (build_train_pairs(), build_val_rows(),
            build_test_rows(), build_arith_unseen(), build_heldout_unknown())


def test_train_is_84_pairs_14_per_category():
    """42 concepts × 2 train wordings = 84 pairs; 14 per category (7 concepts × 2)."""
    pairs = build_train_pairs()
    assert len(pairs) == 84
    cats = [p[0] for p in pairs]
    for c in ["arithmetic", "facts", "science", "programming",
              "instruction", "conversation"]:
        assert cats.count(c) == 14, f"{c}: {cats.count(c)} != 14"


def test_train_reuses_all_existing_42_legacy_pairs():
    """Legacy 42 pairs (make_small_qa_dataset) all appear in train wordings."""
    legacy = {(q, a) for _, q, a in build_legacy_pairs()}
    mine = {(q, a) for _, q, a, _ in build_train_pairs()}
    missing = legacy - mine
    assert not missing, f"legacy pairs dropped: {sorted(missing)[:3]}"


def test_concept_count_42():
    """Exactly 42 distinct concepts in train."""
    pairs = build_train_pairs()
    concepts = {p[3] for p in pairs}
    assert len(concepts) == 42


def test_two_train_wordings_per_concept():
    """Each concept has exactly 2 train wordings."""
    pairs = build_train_pairs()
    by_concept = {}
    for p in pairs:
        by_concept.setdefault(p[3], 0)
        by_concept[p[3]] += 1
    for c, cnt in by_concept.items():
        assert cnt == 2, f"concept {c}: {cnt} train wordings != 2"


def test_question_strings_unique_across_all_sets():
    """No casefolded question string appears in more than one set."""
    train, val, test, diag, unk = _all_rows()
    seen = {}
    for name, rows in [("train", train), ("val", val), ("test", test),
                       ("arith_unseen", diag), ("heldout_unknown", unk)]:
        for i, r in enumerate(rows):
            q = r[1] if isinstance(rows[0], tuple) else r["question"]
            key = q.casefold()
            assert key not in seen, f"{name}[{i}] {q!r} duplicates {seen[key]}"
            seen[key] = name


def test_heldout_wordings_disjoint_from_train():
    """Val/test held-out questions never appear in train (casefold)."""
    train, val, test, _, _ = _all_rows()
    train_qs = {p[1].casefold() for p in train}
    for name, rows in [("val", val), ("test", test)]:
        for r in rows:
            assert r["question"].casefold() not in train_qs, \
                f"{name} {r['id']}: held-out question copied from train"


def test_val_test_concept_split_21_21():
    """Val 21 concepts, test 21 concepts; no concept in both."""
    val = build_val_rows()
    test = build_test_rows()
    val_concepts = {r["concept"] for r in val}
    test_concepts = {r["concept"] for r in test}
    assert len(val_concepts) == 21, f"val concepts {len(val_concepts)} != 21"
    assert len(test_concepts) == 21, f"test concepts {len(test_concepts)} != 21"
    assert not val_concepts & test_concepts, "concept overlap between val and test"
    # Every val/test concept must be in train
    train_concepts = {p[3] for p in build_train_pairs()}
    assert val_concepts <= train_concepts, "val concept not in train"
    assert test_concepts <= train_concepts, "test concept not in train"


def test_answer_consistency_per_concept():
    """All wordings of a concept share the same answer."""
    train, val, test, _, _ = _all_rows()
    # Build expected answer per concept from train
    concept_answer = {}
    for p in train:
        concept_answer[p[3]] = p[2]
    for name, rows in [("val", val), ("test", test)]:
        for r in rows:
            assert r["expected"] == concept_answer[r["concept"]], \
                f"{name} {r['id']}: answer mismatch for concept {r['concept']}"


def test_arith_unseen_operands_disjoint_and_correct():
    """Unseen arithmetic operands disjoint from train; answers recomputed."""
    num = re.compile(r"\d+")
    train_num = set()
    for p in build_train_pairs():
        if p[0] == "arithmetic":
            train_num |= set(num.findall(p[1]))
    for r in build_arith_unseen():
        ops = set(num.findall(r["question"]))
        assert not ops & train_num, f"{r['id']}: operands {ops & train_num} seen in train"
        q = r["question"].lower().replace("what is ", "")
        a, b = [int(x) for x in num.findall(q)]
        op = "+" if "+" in q else ("-" if "-" in q else ("*" if "*" in q else "/"))
        expect = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[op]
        assert str(round(expect)) == r["expected"], f"{r['id']}: {a} {op} {b} != {r['expected']}"


def test_heldout_unknown_uniform():
    """All heldout_unknown answers normalize to 'i do not know'."""
    unk = build_heldout_unknown()
    assert len(unk) >= 7
    answers = {r["expected"].lower().rstrip(".") for r in unk}
    assert answers == {"i do not know"}, f"unknown answers not uniform: {answers}"


def test_all_sets_byte_ascii_terminator_free():
    """Byte-ASCII only; no END (0x1E) or PAD (0x00) in any string."""
    train, val, test, diag, unk = _all_rows()
    chunks = [f"{q} {a}" for _, q, a, _ in train]
    chunks += [f"{r['question']} {r['expected']}" for r in val + test + diag + unk]
    blob = "\n".join(chunks)
    assert all(ord(c) < 128 for c in blob), "non-ASCII in dataset"
    assert chr(END) not in blob, "terminator byte present in data"
    assert "\x00" not in blob, "PAD byte present in data"


def test_rows_follow_eval_schema():
    """Val/test/arith_unseen/heldout_unknown rows have exact schema."""
    for name, rows in [("val", build_val_rows()),
                       ("test", build_test_rows()),
                       ("arith_unseen", build_arith_unseen()),
                       ("heldout_unknown", build_heldout_unknown())]:
        for r in rows:
            assert set(r) == {"id", "category", "question", "expected",
                              "acceptable", "concept"}, f"{name} schema drift: {set(r)}"
            assert r["expected"] in r["acceptable"], f"{name} {r['id']}: expected not acceptable"
        assert len({r["question"] for r in rows}) == len(rows), f"{name}: duplicate questions"


def test_validate_all_runs():
    """validate_all() executes without error and returns counts."""
    counts = validate_all()
    assert counts["train"] == 84
    assert counts["val"] == 21
    assert counts["test"] == 21
    assert counts["arith_unseen"] == 6
    assert counts["heldout_unknown"] >= 7
    assert counts["concepts"] == 42