#!/usr/bin/env python3
"""Mark 5.5 basic-QA generalization dataset.

Train: 98 balanced pairs, 14 per category across seven categories
(arithmetic, facts, science, programming, instruction, conversation,
unknown-answer handling). The 42 pairs from data/qa_small are reused
verbatim; 7 new pairs are added per old category plus 14 new
unknown-answer pairs. Every pair carries a `concept` tag so the val/test
paraphrase rows can be grouped by underlying fact (leak check).

Val and test rows are ALTERNATIVE WORDINGS of train concepts: same
underlying fact, different question string, disjoint across train/val/
test and never used for model selection (test stays out entirely).
`build_arith_unseen()` is a separate diagnostic: same operators as
trained arithmetic but operand pairs the model has not seen, so a
correct answer requires computation, not recall.

All text is byte-ASCII and free of the END (0x1E) and PAD (0x00) bytes.
Outputs under data/qa_5_5/; Mark 5.3/5.4 data is untouched.
"""

import argparse
import json
import sys
from pathlib import Path

from make_small_qa_dataset import build_pairs as _legacy_pairs

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "qa_5_5"
END = 0x1E      # trained terminator; must not appear in any dataset text
PAD = 0         # padding token; must not appear in any dataset text

UNANSWERED = "I do not know"

# 56 new train pairs: 7 per existing category + 14 unknown-answer pairs.
# Each: (category, question, answer, concept).
NEW_TRAIN: list[tuple[str, str, str, str]] = [
    # arithmetic
    ("arithmetic", "What is 5 + 3?", "8", "add_5_3"),
    ("arithmetic", "What is 4 * 4?", "16", "mult_4_4"),
    ("arithmetic", "What is 20 - 7?", "13", "sub_20_7"),
    ("arithmetic", "What is 16 / 4?", "4", "div_16_4"),
    ("arithmetic", "What is 9 + 6?", "15", "add_9_6"),
    ("arithmetic", "What is 50 + 50?", "100", "add_50_50"),
    ("arithmetic", "What is 100 - 25?", "75", "sub_100_25"),
    # facts
    ("facts", "What is the capital of Canada?", "Ottawa", "cap_canada"),
    ("facts", "What is the capital of Italy?", "Rome", "cap_italy"),
    ("facts", "What is the capital of China?", "Beijing", "cap_china"),
    ("facts", "How many months are in a year?", "12", "months_in_year"),
    ("facts", "What is the tallest mountain in the world?", "Mount Everest", "tallest_mountain"),
    ("facts", "What is the smallest prime number?", "2", "smallest_prime"),
    ("facts", "What is the largest ocean?", "Pacific", "largest_ocean"),
    # science
    ("science", "What is CO2?", "carbon dioxide", "co2"),
    ("science", "What is the chemical symbol for sodium?", "Na", "sodium_symbol"),
    ("science", "What is the chemical symbol for iron?", "Fe", "iron_symbol"),
    ("science", "What gas do humans breathe in?", "oxygen", "breathed_gas"),
    ("science", "What is the freezing point of water in Celsius?", "0", "freezing_point"),
    ("science", "What organ pumps blood in the human body?", "heart", "blood_pump"),
    ("science", "Which planet is called the Red Planet?", "Mars", "red_planet"),
    # programming
    ("programming", "What does SSD stand for?", "Solid State Drive", "ssd"),
    ("programming", "What does URL stand for?", "Uniform Resource Locator", "url"),
    ("programming", "What keyword returns a value from a Python function?", "return", "return_kw"),
    ("programming", "What is a list in Python?", "an ordered collection", "python_list"),
    ("programming", "What is an array in programming?", "an indexed collection", "array_def"),
    ("programming", "What does API stand for?", "Application Programming Interface", "api"),
    ("programming", "What does GET do in HTTP?", "request a resource", "http_get"),
    # instruction
    ("instruction", "Count to 3.", "1 2 3", "count_3"),
    ("instruction", "Count backwards from 5.", "5 4 3 2 1", "count_back_5"),
    ("instruction", "Name two even numbers.", "2 4", "two_evens"),
    ("instruction", "What comes before Sunday?", "Saturday", "before_sunday"),
    ("instruction", "Say goodbye in French.", "Au revoir", "bye_french"),
    ("instruction", "List three animals.", "cat dog fish", "three_animals"),
    ("instruction", "Say thank you in Italian.", "Grazie", "thanks_italian"),
    # conversation
    ("conversation", "Good night.", "Good night, sleep well", "conv_goodnight"),
    ("conversation", "Are you there?", "Yes, I am here", "conv_there"),
    ("conversation", "I am happy.", "That is good to hear", "conv_happy"),
    ("conversation", "I am sad.", "I am sorry to hear that", "conv_sad"),
    ("conversation", "Are you tired?", "No, I am not tired", "conv_tired"),
    ("conversation", "What is your favorite color?", "blue", "conv_favcolor"),
    ("conversation", "Good luck.", "You too", "conv_goodluck"),
    # unknown-answer handling: uniform, honest answer
    ("unknown", "What is my mother's name?", UNANSWERED, "unk_momname"),
    ("unknown", "When will it rain tomorrow?", UNANSWERED, "unk_rain"),
    ("unknown", "What is the capital of Ruritania?", UNANSWERED, "unk_ruritania_cap"),
    ("unknown", "Who will win tomorrow's match?", UNANSWERED, "unk_match"),
    ("unknown", "How tall is the tallest house in Ruritania?", UNANSWERED, "unk_house"),
    ("unknown", "What is the answer to my riddle?", UNANSWERED, "unk_riddle"),
    ("unknown", "What was lunch yesterday?", UNANSWERED, "unk_lunch"),
    ("unknown", "What is your favorite food?", UNANSWERED, "unk_food"),
    ("unknown", "Which color is lucky?", UNANSWERED, "unk_lucky"),
    ("unknown", "When will the sun turn blue?", UNANSWERED, "unk_sunblue"),
    ("unknown", "What is under the seventh rock?", UNANSWERED, "unk_rock"),
    ("unknown", "Who is hiding in the basement?", UNANSWERED, "unk_basement"),
    ("unknown", "What is the password of the vault?", UNANSWERED, "unk_password"),
    ("unknown", "What will tomorrow's lottery numbers be?", UNANSWERED, "unk_lottery"),
]

# Concept tags for the legacy 42 pairs (by index, matching make_small_qa_dataset).
LEGACY_CONCEPTS: list[str] = [
    "add_2_2", "mult_6_7", "sub_10_4", "mult_9_9", "div_12_3", "add_18_18", "sub_100_58",
    "cap_france", "cap_japan", "largest_continent", "rainbow_colors", "largest_planet",
    "oxygen_symbol", "common_year_days",
    "h2o", "closest_planet", "plant_gas", "gold_symbol", "bones", "gravity", "boiling_point",
    "cpu", "ram", "html", "python_func_kw", "variable_def", "json", "loop_def",
    "count_5", "count_10", "three_colors", "after_monday", "hello_spanish",
    "first_five_even", "two_fruits",
    "conv_hi", "conv_name", "conv_help", "conv_thanks", "conv_goodbye",
    "conv_goodmorning", "conv_nice",
]

# Val rows: (category, question, expected, acceptable, concept)
VAL_ROWS: list[tuple[str, str, str, list, str]] = [
    ("arithmetic", "Calculate 2 + 2.", "4", ["4"], "add_2_2"),
    ("arithmetic", "Solve 6 * 7.", "42", ["42"], "mult_6_7"),
    ("arithmetic", "Work out 10 - 4.", "6", ["6"], "sub_10_4"),
    ("arithmetic", "What does 9 * 9 equal?", "81", ["81"], "mult_9_9"),
    ("facts", "Name the largest continent on Earth.", "Asia", ["Asia"], "largest_continent"),
    ("facts", "In which country is Tokyo the capital?", "Japan", ["Japan"], "cap_japan"),
    ("science", "What is the chemical formula for water?", "H2O", ["H2O", "h2o"], "h2o"),
    ("science", "Which planet orbits closest to the Sun?", "Mercury", ["Mercury"], "closest_planet"),
    ("programming", "What is the full name of RAM?", "Random Access Memory", ["Random Access Memory"], "ram"),
    ("programming", "Which Python keyword defines a function?", "def", ["def"], "python_func_kw"),
    ("instruction", "Give the numbers from 1 to 5.", "1 2 3 4 5", ["1 2 3 4 5"], "count_5"),
    ("instruction", "Which day of the week follows Monday?", "Tuesday", ["Tuesday"], "after_monday"),
    ("conversation", "Hello! How are you doing?", "I am well, thank you", ["I am well, thank you"], "conv_hi"),
    ("unknown", "What is the weather like on Planet Zeta?", UNANSWERED, [UNANSWERED], "unk_lottery"),
]

# Test rows: different concepts/wordings than val; same underlying train facts.
TEST_ROWS: list[tuple[str, str, str, list, str]] = [
    ("arithmetic", "Calculate 18 + 18.", "36", ["36"], "add_18_18"),
    ("arithmetic", "What does 12 / 3 equal?", "4", ["4"], "div_12_3"),
    ("arithmetic", "Solve 100 - 58.", "42", ["42"], "sub_100_58"),
    ("facts", "What city is the capital of France?", "Paris", ["Paris"], "cap_france"),
    ("facts", "How many days does a non-leap year have?", "365", ["365"], "common_year_days"),
    ("science", "What gas do plants absorb from the air?", "carbon dioxide", ["carbon dioxide"], "plant_gas"),
    ("science", "At what Celsius temperature does water boil?", "100", ["100"], "boiling_point"),
    ("programming", "CPU expands to what?", "Central Processing Unit", ["Central Processing Unit"], "cpu"),
    ("programming", "HTML stands for what?", "HyperText Markup Language", ["HyperText Markup Language"], "html"),
    ("instruction", "Greet someone in Spanish.", "Hola", ["Hola"], "hello_spanish"),
    ("instruction", "Name the first five even numbers.", "2 4 6 8 10", ["2 4 6 8 10"], "first_five_even"),
    ("conversation", "I would like to say thanks.", "You are welcome", ["You are welcome"], "conv_thanks"),
    ("conversation", "How should I greet you in the morning?", "Good morning, how can I help?", ["Good morning, how can I help?"], "conv_goodmorning"),
    ("unknown", "What will the sun do next week?", UNANSWERED, [UNANSWERED], "unk_sunblue"),
]

# Arithmetic diagnostic: operators seen in training, operand pairs unseen.
# Both operands of each row must be absent from every trained arithmetic question.
ARITH_UNSEEN: list[str] = [
    "What is 13 + 14?",
    "What is 21 - 8?",
    "What is 14 * 15?",
    "What is 64 / 8?",
    "What is 11 * 13?",
    "What is 33 + 19?",
]


def build_train_pairs() -> list[tuple[str, str, str, str]]:
    """98 pairs: (category, question, answer, concept). 14 per category."""
    legacy = [(c, q, a, concept)
              for (c, q, a), concept in zip(_legacy_pairs(), LEGACY_CONCEPTS)]
    assert len(legacy) == 42, f"legacy pair count {len(legacy)} != 42"
    return legacy + [tuple(p) for p in NEW_TRAIN]


def _row_set(rows: list[tuple[str, str, str, list, str]], prefix: str) -> list[dict]:
    out = []
    for i, (cat, q, exp, acc, concept) in enumerate(rows):
        out.append({"id": f"{prefix}_{i:03d}", "category": cat, "question": q,
                    "expected": exp, "acceptable": list(acc), "concept": concept})
    return out


def build_val_rows() -> list[dict]:
    return _row_set(VAL_ROWS, "val")


def build_test_rows() -> list[dict]:
    return _row_set(TEST_ROWS, "tst")


def build_arith_unseen() -> list[dict]:
    """Unseen-operand diagnostic. Answers are computed, not stored."""
    import re
    num = re.compile(r"\d+")
    out = []
    for i, q in enumerate(ARITH_UNSEEN):
        expr = q.lower().replace("what is ", "")
        a, b = (int(x) for x in num.findall(expr))
        op = "+" if "+" in expr else ("-" if "-" in expr else ("*" if "*" in expr else "/"))
        expect = {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op]
        if op == "/":
            assert b != 0 and a % b == 0, f"diagnostic division must be exact: {q!r}"
        out.append({"id": f"aru_{i:03d}", "category": "arithmetic_unseen", "question": q,
                    "expected": str(expect), "acceptable": [str(expect)],
                    "concept": "unseen_operands"})
    return out


def all_question_strings() -> list[tuple[str, str]]:
    """(set_name, question) for every question in every set, for uniqueness."""
    out = [("train", q) for _, q, _, _ in build_train_pairs()]
    out += [("val", r["question"]) for r in build_val_rows()]
    out += [("test", r["question"]) for r in build_test_rows()]
    out += [("arith_unseen", r["question"]) for r in build_arith_unseen()]
    return out


def validate_all() -> dict:
    """Data-quality gates (Phase 2 checks): counts, uniqueness, byte-safety,
    concept closure, unseen-operand disjointness. Raises on any violation."""
    import re
    train = build_train_pairs()
    val, test, diag = build_val_rows(), build_test_rows(), build_arith_unseen()

    cats = [p[0] for p in train]
    for c in ["arithmetic", "facts", "science", "programming",
              "instruction", "conversation", "unknown"]:
        assert cats.count(c) == 14, f"category {c}: {cats.count(c)} != 14"
    assert len(train) == 98

    qs = [q for _, q in all_question_strings()]
    assert len(qs) == len({q.casefold() for q in qs}), "duplicate question string across sets"

    concepts = {p[3] for p in train}
    for r in val + test:
        assert r["concept"] in concepts, f"{r['id']}: concept {r['concept']} not trained"

    num = re.compile(r"\d+")
    train_num = set()
    for p in train:
        if p[0] == "arithmetic":
            train_num |= set(num.findall(p[1]))
    for r in diag:
        ops = set(num.findall(r["question"]))
        assert not ops & train_num, f"{r['id']}: operands {ops & train_num} seen in train"

    blob = "".join(f" {q} {a}" for _, q, a, _ in train)
    blob += "".join(f" {r['question']} {r['expected']}" for r in val + test + diag)
    assert all(ord(c) < 128 for c in blob), "dataset must be byte-ASCII"
    assert chr(END) not in blob, "END byte present in dataset"
    assert chr(PAD) not in blob, "PAD byte present in dataset"
    return {"train": len(train), "val": len(val), "test": len(test),
            "arith_unseen": len(diag)}


def write_outputs(out_dir: Path | None = None) -> dict:
    d = out_dir or OUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    train = build_train_pairs()
    stats = validate_all()

    (d / "qa_5_5_train.json").write_text(json.dumps(
        [{"category": c, "question": q, "answer": a, "concept": k} for c, q, a, k in train],
        indent=2), encoding="utf-8")
    for name, rows in [("val", build_val_rows()), ("test", build_test_rows()),
                       ("arith_unseen", build_arith_unseen())]:
        (d / f"qa_5_5_{name}.json").write_text(
            json.dumps({"questions": rows}, indent=2), encoding="utf-8")

    by_cat: dict[str, int] = {}
    for c, _, _, _ in train:
        by_cat[c] = by_cat.get(c, 0) + 1
    print(f"Wrote {d.name}/qa_5_5_{{train,val,test,arith_unseen}}.json")
    print(f"train {stats['train']} | val {stats['val']} | test {stats['test']} | "
          f"arith_unseen {stats['arith_unseen']}")
    for c, n in sorted(by_cat.items()):
        print(f"  {c}: {n}")
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate the Mark 5.5 QA dataset")
    p.add_argument("--out", default=str(OUT_DIR))
    args = p.parse_args(argv)
    write_outputs(Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
