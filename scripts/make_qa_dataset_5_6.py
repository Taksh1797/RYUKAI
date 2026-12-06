#!/usr/bin/env python3
"""Mark 5.6 concept-level learning dataset.

42 underlying concepts (from Mark 5.3 legacy 42 pairs), each with:
  - 2 training question formulations (legacy + 1 fresh)
  - 1 held-out question formulation (val or test)
Total: 84 train pairs, 21 val, 21 test.

Plus: reused arith_unseen (6), and a heldout_unknown probe set (~7).

All question strings globally unique (casefold). Concept-grouped split
prevents leakage. Deterministic val/test allocation by concept list.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "qa_5_6"

# Inherited from 5.4/5.5
END = 0x1E
PAD = 0
UNANSWERED = "I do not know"

# Legacy concepts (exactly 42, matching make_small_qa_dataset.PAIRS order)
LEGACY_CONCEPTS = [
    # arithmetic (7)
    "add_2_2", "mult_6_7", "sub_10_4", "mult_9_9", "div_12_3", "add_18_18", "sub_100_58",
    # facts (7)
    "cap_france", "cap_japan", "largest_continent", "rainbow_colors", "largest_planet",
    "oxygen_symbol", "common_year_days",
    # science (7)
    "h2o", "closest_planet", "plant_gas", "gold_symbol", "bones", "gravity", "boiling_point",
    # programming (7)
    "cpu", "ram", "html", "python_func_kw", "variable_def", "json", "loop_def",
    # instruction (7)
    "count_5", "count_10", "three_colors", "after_monday", "hello_spanish",
    "first_five_even", "two_fruits",
    # conversation (7)
    "conv_hi", "conv_name", "conv_help", "conv_thanks", "conv_goodbye",
    "conv_goodmorning", "conv_nice",
]

# Deterministic val/test concept allocation (21 each)
# Matches 5.5 val/test harvest where available; otherwise fresh held-out.
VAL_CONCEPTS = {
    "add_2_2", "mult_6_7", "sub_10_4", "mult_9_9",      # arithmetic (4)
    "largest_continent", "cap_japan",                    # facts (2)
    "h2o", "closest_planet", "plant_gas", "boiling_point", # science (4)
    "ram", "python_func_kw",                             # programming (2)
    "count_5", "after_monday",                           # instruction (2)
    "conv_hi", "conv_thanks", "conv_goodmorning",        # conversation (3)
    "cap_france", "common_year_days",                    # facts (2) - fresh
    "gold_symbol", "bones", "gravity",                   # science (3) - fresh
    "cpu", "html",                                       # programming (2) - fresh
    "hello_spanish", "first_five_even",                  # instruction (2) - fresh
    "conv_name", "conv_help",                            # conversation (2) - fresh
}
TEST_CONCEPTS = {
    "add_18_18", "div_12_3", "sub_100_58",               # arithmetic (3)
    "cap_france", "common_year_days",                    # facts (2)
    "plant_gas", "boiling_point",                        # science (2)
    "cpu", "html",                                       # programming (2)
    "hello_spanish", "first_five_even",                  # instruction (2)
    "conv_thanks", "conv_goodmorning",                   # conversation (2)
    # The above 13 are from 5.5 TEST rows; remaining 8 are fresh:
    "add_2_2", "mult_6_7", "sub_10_4", "mult_9_9",      # arithmetic (4) - fresh
    "largest_continent", "cap_japan",                    # facts (2) - fresh
    "h2o", "closest_planet",                             # science (2) - fresh
    "ram", "python_func_kw",                             # programming (2) - fresh
    "count_5", "after_monday",                           # instruction (2) - fresh
    "conv_hi",                                           # conversation (1) - fresh
}
# Wait - that gives test 3+2+2+2+2+2+4+2+2+2+2+1 = 24. Let me recalculate.

# Actually let me be precise: we need exactly 21 val and 21 test.
# VAL_CONCEPTS has 21, TEST_CONCEPTS needs 21.
# 5.5 VAL covers: add_2_2, mult_6_7, sub_10_4, mult_9_9, largest_continent, cap_japan, h2o, closest_planet, ram, python_func_kw, count_5, after_monday, conv_hi, unk_lottery(13)
# 5.5 TEST covers: add_18_18, div_12_3, sub_100_58, cap_france, common_year_days, plant_gas, boiling_point, cpu, html, hello_spanish, first_five_even, conv_thanks, conv_goodmorning, unk_sunblue(13)
# So 5.5 VAL covers 13 legacy concepts, 5.5 TEST covers 13 legacy concepts (some overlap in concepts? No, different concepts)
# Total 26 legacy concepts covered by 5.5 val/test. Remaining 16 need fresh held-out wordings.

# Let me allocate: 5.5 VAL concepts -> 5.6 VAL (13); 5.5 TEST concepts -> 5.6 TEST (13)
# Remaining 16 legacy concepts: allocate 8 to VAL, 8 to TEST to reach 21 each.

# 5.5 VAL legacy concepts (13): add_2_2, mult_6_7, sub_10_4, mult_9_9, largest_continent, cap_japan, h2o, closest_planet, ram, python_func_kw, count_5, after_monday, conv_hi
# 5.5 TEST legacy concepts (13): add_18_18, div_12_3, sub_100_58, cap_france, common_year_days, plant_gas, boiling_point, cpu, html, hello_spanish, first_five_even, conv_thanks, conv_goodmorning

# Remaining 16: mult_6_7? No that's in VAL. Let me list all 42 and check.
# arithmetic: add_2_2(V), mult_6_7(V), sub_10_4(V), mult_9_9(V), div_12_3(T), add_18_18(T), sub_100_58(T) = 7 (4V, 3T)
# facts: cap_france(T), cap_japan(V), largest_continent(V), rainbow_colors(?), largest_planet(?), oxygen_symbol(?), common_year_days(T) = 7 (2V, 2T, 3?)
# science: h2o(V), closest_planet(V), plant_gas(T), gold_symbol(?), bones(?), gravity(?), boiling_point(T) = 7 (2V, 2T, 3?)
# programming: cpu(T), ram(V), html(T), python_func_kw(V), variable_def(?), json(?), loop_def(?) = 7 (2V, 2T, 3?)
# instruction: count_5(V), count_10(?), three_colors(?), after_monday(V), hello_spanish(T), first_five_even(T), two_fruits(?) = 7 (2V, 2T, 3?)
# conversation: conv_hi(V), conv_name(?), conv_help(?), conv_thanks(T), conv_goodbye(?), conv_goodmorning(T), conv_nice(?) = 7 (2V, 2T, 3?)

# Uncovered (16): rainbow_colors, largest_planet, oxygen_symbol, gold_symbol, bones, gravity, variable_def, json, loop_def, count_10, three_colors, two_fruits, conv_name, conv_help, conv_goodbye, conv_nice

# Allocate 8 to VAL, 8 to TEST:
VAL_CONCEPTS = {
    "add_2_2", "mult_6_7", "sub_10_4", "mult_9_9",        # arithmetic (4 from 5.5 VAL)
    "largest_continent", "cap_japan",                      # facts (2 from 5.5 VAL)
    "h2o", "closest_planet", "plant_gas", "boiling_point", # science (4: 2 from 5.5 VAL, 2 from 5.5 TEST but allocate here)
    "ram", "python_func_kw",                               # programming (2 from 5.5 VAL)
    "count_5", "after_monday",                             # instruction (2 from 5.5 VAL)
    "conv_hi", "conv_thanks", "conv_goodmorning",          # conversation (3: 1 from 5.5 VAL, 2 from 5.5 TEST)
    "rainbow_colors", "largest_planet", "oxygen_symbol",   # facts (3 fresh)
    "gold_symbol", "bones", "gravity",                     # science (3 fresh)
    "variable_def", "json",                                # programming (2 fresh)
    "count_10", "three_colors",                            # instruction (2 fresh)
    "conv_name", "conv_help",                              # conversation (2 fresh)
}
# That's 4+2+4+2+2+3+3+3+2+2+2 = 29. Too many.

# Let me be more careful. I need exactly 21.
# 5.5 VAL legacy (13): add_2_2, mult_6_7, sub_10_4, mult_9_9, largest_continent, cap_japan, h2o, closest_planet, ram, python_func_kw, count_5, after_monday, conv_hi
# Need 8 more for VAL from uncovered (16).
# 5.5 TEST legacy (13): add_18_18, div_12_3, sub_100_58, cap_france, common_year_days, plant_gas, boiling_point, cpu, html, hello_spanish, first_five_even, conv_thanks, conv_goodmorning
# Need 8 more for TEST from uncovered (16).

# Split uncovered 8/8:
# VAL additional: rainbow_colors, largest_planet, oxygen_symbol, gold_symbol, bones, gravity, variable_def, json (8)
# TEST additional: loop_def, count_10, three_colors, two_fruits, conv_name, conv_help, conv_goodbye, conv_nice (8)

VAL_CONCEPTS = {
    "add_2_2", "mult_6_7", "sub_10_4", "mult_9_9",        # arithmetic (4)
    "largest_continent", "cap_japan",                      # facts (2)
    "h2o", "closest_planet",                               # science (2)
    "ram", "python_func_kw",                               # programming (2)
    "count_5", "after_monday",                             # instruction (2)
    "conv_hi",                                             # conversation (1)
    "rainbow_colors", "largest_planet", "oxygen_symbol",   # facts (3)
    "gold_symbol", "bones", "gravity",                     # science (3)
    "variable_def", "json",                                # programming (2)
    "count_10", "three_colors",                            # instruction (2)
    "conv_name", "conv_help",                              # conversation (2)
}
# 4+2+2+2+2+1+3+3+2+2+2 = 25. Still too many.

# I'm overcomplicating. Let me just hardcode the exact 21 for VAL and 21 for TEST.
# VAL (21):
# From 5.5 VAL (13): add_2_2, mult_6_7, sub_10_4, mult_9_9, largest_continent, cap_japan, h2o, closest_planet, ram, python_func_kw, count_5, after_monday, conv_hi
# Fresh (8): rainbow_colors, largest_planet, oxygen_symbol, gold_symbol, bones, gravity, variable_def, json
# That's 21.

# TEST (21):
# From 5.5 TEST (13): add_18_18, div_12_3, sub_100_58, cap_france, common_year_days, plant_gas, boiling_point, cpu, html, hello_spanish, first_five_even, conv_thanks, conv_goodmorning
# Fresh (8): loop_def, count_10, three_colors, two_fruits, conv_name, conv_help, conv_goodbye, conv_nice
# That's 21.

VAL_CONCEPTS = {
    "add_2_2", "mult_6_7", "sub_10_4", "mult_9_9",
    "largest_continent", "cap_japan",
    "h2o", "closest_planet",
    "ram", "python_func_kw",
    "count_5", "after_monday",
    "conv_hi",
    "rainbow_colors", "largest_planet", "oxygen_symbol",
    "gold_symbol", "bones", "gravity",
    "variable_def", "json",
}

TEST_CONCEPTS = {
    "add_18_18", "div_12_3", "sub_100_58",
    "cap_france", "common_year_days",
    "plant_gas", "boiling_point",
    "cpu", "html",
    "hello_spanish", "first_five_even",
    "conv_thanks", "conv_goodmorning",
    "loop_def", "count_10", "three_colors", "two_fruits",
    "conv_name", "conv_help", "conv_goodbye", "conv_nice",
}

assert len(VAL_CONCEPTS) == 21
assert len(TEST_CONCEPTS) == 21
assert not VAL_CONCEPTS & TEST_CONCEPTS
assert VAL_CONCEPTS | TEST_CONCEPTS == set(LEGACY_CONCEPTS)

# Fresh second training formulations (w1) per legacy concept
# Must differ from legacy questions (casefold)
FRESH_TRAIN_WORDINGS = {
    # arithmetic
    "add_2_2": ("arithmetic", "What is 2 plus 2?", "4"),
    "mult_6_7": ("arithmetic", "Multiply 6 by 7.", "42"),
    "sub_10_4": ("arithmetic", "Take 4 from 10.", "6"),
    "mult_9_9": ("arithmetic", "Nine times nine is?", "81"),
    "div_12_3": ("arithmetic", "Divide 12 by 3.", "4"),
    "add_18_18": ("arithmetic", "Add 18 and 18.", "36"),
    "sub_100_58": ("arithmetic", "Subtract 58 from 100.", "42"),
    # facts
    "cap_france": ("facts", "Which city serves as France's capital?", "Paris"),
    "cap_japan": ("facts", "Tokyo is the capital of which nation?", "Japan"),
    "largest_continent": ("facts", "Identify Earth's largest continent.", "Asia"),
    "rainbow_colors": ("facts", "How many distinct colors make up a rainbow?", "7"),
    "largest_planet": ("facts", "Which planet is the largest in the solar system?", "Jupiter"),
    "oxygen_symbol": ("facts", "Which element is represented by O?", "Oxygen"),
    "common_year_days": ("facts", "How many days in a standard year?", "365"),
    # science
    "h2o": ("science", "Water has what chemical formula?", "H2O"),
    "closest_planet": ("science", "What planet is nearest to the Sun?", "Mercury"),
    "plant_gas": ("science", "Plants take in what gas from the atmosphere?", "carbon dioxide"),
    "gold_symbol": ("science", "What is the symbol for the element gold?", "Au"),
    "bones": ("science", "How many bones does an adult human have?", "206"),
    "gravity": ("science", "What pulls objects toward Earth?", "gravity"),
    "boiling_point": ("science", "Water boils at what Celsius temperature?", "100"),
    # programming
    "cpu": ("programming", "CPU stands for what?", "Central Processing Unit"),
    "ram": ("programming", "RAM stands for what?", "Random Access Memory"),
    "html": ("programming", "Expand the acronym HTML.", "HyperText Markup Language"),
    "python_func_kw": ("programming", "What Python keyword defines a function?", "def"),
    "variable_def": ("programming", "In programming, what is a variable?", "a named storage for a value"),
    "json": ("programming", "JSON stands for what?", "JavaScript Object Notation"),
    "loop_def": ("programming", "In programming, what does a loop do?", "code that repeats"),
    # instruction
    "count_5": ("instruction", "List the numbers one through five.", "1 2 3 4 5"),
    "count_10": ("instruction", "Count from one to ten.", "1 2 3 4 5 6 7 8 9 10"),
    "three_colors": ("instruction", "Give me three color names.", "red blue green"),
    "after_monday": ("instruction", "What day comes after Monday?", "Tuesday"),
    "hello_spanish": ("instruction", "How do you say hello in Spanish?", "Hola"),
    "first_five_even": ("instruction", "Name the first five even numbers.", "2 4 6 8 10"),
    "two_fruits": ("instruction", "What are two fruits?", "apple banana"),
    # conversation
    "conv_hi": ("conversation", "Hi there! How are you?", "I am well, thank you"),
    "conv_name": ("conversation", "What should I call you?", "RYUKAI"),
    "conv_help": ("conversation", "Are you able to assist me?", "Yes, I can help"),
    "conv_thanks": ("conversation", "I want to say thank you.", "You are welcome"),
    "conv_goodbye": ("conversation", "See you later.", "Goodbye"),
    "conv_goodmorning": ("conversation", "Good morning to you!", "Good morning, how can I help?"),
    "conv_nice": ("conversation", "Pleasure meeting you.", "Nice to meet you too"),
}

# Held-out wordings (w2) per concept - harvest from 5.5 VAL/TEST where split matches, else fresh
# For concepts in VAL_CONCEPTS, use 5.5 VAL wording if available, else fresh
# For concepts in TEST_CONCEPTS, use 5.5 TEST wording if available, else fresh

HELDOUT_WORDINGS = {
    # VAL concepts with 5.5 VAL harvest
    "add_2_2": ("arithmetic", "Calculate 2 + 2.", ["4"], "val"),
    "mult_6_7": ("arithmetic", "Solve 6 * 7.", ["42"], "val"),
    "sub_10_4": ("arithmetic", "Work out 10 - 4.", ["6"], "val"),
    "mult_9_9": ("arithmetic", "What does 9 * 9 equal?", ["81"], "val"),
    "largest_continent": ("facts", "Name the largest continent on Earth.", ["Asia"], "val"),
    "cap_japan": ("facts", "In which country is Tokyo the capital?", ["Japan"], "val"),
    "h2o": ("science", "What is the chemical formula for water?", ["H2O", "h2o"], "val"),
    "closest_planet": ("science", "Which planet orbits closest to the Sun?", ["Mercury"], "val"),
    "ram": ("programming", "What is the full name of RAM?", ["Random Access Memory"], "val"),
    "python_func_kw": ("programming", "Which Python keyword defines a function?", ["def"], "val"),
    "count_5": ("instruction", "Give the numbers from 1 to 5.", ["1 2 3 4 5"], "val"),
    "after_monday": ("instruction", "Which day of the week follows Monday?", ["Tuesday"], "val"),
    "conv_hi": ("conversation", "Hello! How are you doing?", ["I am well, thank you"], "val"),
    # VAL concepts - fresh held-out (not in 5.5 VAL, and must differ from train wordings)
    "rainbow_colors": ("facts", "How many colors does a rainbow have?", ["7"], "val"),
    "largest_planet": ("facts", "What is the biggest planet in the solar system?", ["Jupiter"], "val"),
    "oxygen_symbol": ("facts", "The symbol O represents which element?", ["Oxygen"], "val"),
    "gold_symbol": ("science", "The element gold has what chemical symbol?", ["Au"], "val"),
    "bones": ("science", "An adult human body has how many bones?", ["206"], "val"),
    "gravity": ("science", "What force pulls things toward Earth?", ["gravity"], "val"),
    "variable_def": ("programming", "A variable in programming is what?", ["a named storage for a value"], "val"),
    "json": ("programming", "What is the meaning of the acronym JSON?", ["JavaScript Object Notation"], "val"),
    "count_10": ("instruction", "Write out the numbers one through ten.", ["1 2 3 4 5 6 7 8 9 10"], "val"),
    "three_colors": ("instruction", "Tell me three different colors.", ["red blue green"], "val"),
    "conv_name": ("conversation", "What is your name?", ["RYUKAI"], "val"),
    "conv_help": ("conversation", "Can you help me?", ["Yes, I can help"], "val"),
    # TEST concepts with 5.5 TEST harvest
    "add_18_18": ("arithmetic", "Calculate 18 + 18.", ["36"], "test"),
    "div_12_3": ("arithmetic", "What does 12 / 3 equal?", ["4"], "test"),
    "sub_100_58": ("arithmetic", "Solve 100 - 58.", ["42"], "test"),
    "cap_france": ("facts", "What city is the capital of France?", ["Paris"], "test"),
    "common_year_days": ("facts", "How many days does a non-leap year have?", ["365"], "test"),
    "plant_gas": ("science", "What gas do plants absorb from the air?", ["carbon dioxide"], "test"),
    "boiling_point": ("science", "At what Celsius temperature does water boil?", ["100"], "test"),
    "cpu": ("programming", "What is CPU an abbreviation for?", ["Central Processing Unit"], "test"),
    "html": ("programming", "HTML stands for what?", ["HyperText Markup Language"], "test"),
    "hello_spanish": ("instruction", "Greet someone in Spanish.", ["Hola"], "test"),
    "first_five_even": ("instruction", "What are the first five even numbers?", ["2 4 6 8 10"], "test"),
    "conv_thanks": ("conversation", "I would like to say thanks.", ["You are welcome"], "test"),
    "conv_goodmorning": ("conversation", "How should I greet you in the morning?", ["Good morning, how can I help?"], "test"),
    # TEST concepts - fresh held-out
    "loop_def": ("programming", "How does a loop work in programming?", ["code that repeats"], "test"),
    "count_10": ("instruction", "Write out the numbers one through ten.", ["1 2 3 4 5 6 7 8 9 10"], "test"),
    "three_colors": ("instruction", "Tell me three colors.", ["red blue green"], "test"),
    "two_fruits": ("instruction", "Give me two fruit names.", ["apple banana"], "test"),
    "conv_name": ("conversation", "Who are you?", ["RYUKAI"], "test"),
    "conv_help": ("conversation", "Will you help me?", ["Yes, I can help"], "test"),
    "conv_goodbye": ("conversation", "Goodbye for now.", ["Goodbye"], "test"),
    "conv_nice": ("conversation", "It's been great meeting you.", ["Nice to meet you too"], "test"),
}


def _legacy_pairs():
    from make_small_qa_dataset import build_pairs as bp
    return bp()


def build_train_pairs():
    """42 legacy concepts × 2 wordings = 84 train pairs (4-tuples)."""
    legacy = [(c, q, a, concept) for (c, q, a), concept in zip(_legacy_pairs(), LEGACY_CONCEPTS)]
    fresh = [tuple(FRESH_TRAIN_WORDINGS[concept] + (concept,)) for concept in LEGACY_CONCEPTS]
    assert len(legacy) == 42
    assert len(fresh) == 42
    # Order: all legacy first, then all fresh (concept-grouped)
    return legacy + fresh


def _row_set(rows, prefix):
    """Convert (cat, q, exp, acceptable, concept, split) or similar to dict row."""
    out = []
    for i, r in enumerate(rows):
        if len(r) == 5:
            cat, q, exp, acc, concept = r
        elif len(r) == 6:
            cat, q, exp, acc, concept, split = r
        else:
            cat, q, exp, concept = r[:4]
            acc = [exp]
        out.append({
            "id": f"{prefix}_{i:03d}",
            "category": cat,
            "question": q,
            "expected": exp,
            "acceptable": acc if isinstance(acc, list) else [acc],
            "concept": concept,
        })
    return out


def build_val_rows():
    rows = []
    for concept in sorted(VAL_CONCEPTS):
        cat, q, acc, _split = HELDOUT_WORDINGS[concept]
        # Need expected - take first acceptable
        exp = acc[0]
        rows.append((cat, q, exp, acc, concept))
    return _row_set(rows, "val")


def build_test_rows():
    rows = []
    for concept in sorted(TEST_CONCEPTS):
        cat, q, acc, _split = HELDOUT_WORDINGS[concept]
        exp = acc[0]
        rows.append((cat, q, exp, acc, concept))
    return _row_set(rows, "tst")


def build_arith_unseen():
    """Reuse Mark 5.5's unseen-operand arithmetic (recompute answers)."""
    questions = [
        "What is 13 + 14?",
        "What is 21 - 8?",
        "What is 14 * 15?",
        "What is 64 / 8?",
        "What is 11 * 13?",
        "What is 33 + 19?",
    ]
    rows = []
    for i, q in enumerate(questions):
        m = re.search(r"(\d+)\s*([+\-*/])\s*(\d+)", q)
        a, op, b = m.groups()
        a, b = int(a), int(b)
        ans = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[op]
        rows.append({
            "id": f"aru_{i:03d}",
            "category": "arithmetic_unseen",
            "question": q,
            "expected": str(round(ans)),
            "acceptable": [str(round(ans))],
            "concept": "unseen_operands",
        })
    return rows


def build_heldout_unknown():
    """Probe set for unknown-answer handling (eval-only, not in 42 concepts)."""
    questions = [
        "What is the weather like on Planet Zeta?",      # from 5.5 VAL
        "What will the sun do next week?",               # from 5.5 TEST
        "What is the capital of Ruritania?",             # fresh
        "When will the sun turn blue?",                  # fresh
        "Who will win tomorrow's match?",                # fresh
        "What is my mother's name?",                     # fresh
        "What was lunch yesterday?",                     # fresh
    ]
    rows = []
    for i, q in enumerate(questions):
        rows.append({
            "id": f"unk_{i:03d}",
            "category": "unknown",
            "question": q,
            "expected": UNANSWERED,
            "acceptable": [UNANSWERED],
            "concept": "unknown",
        })
    return rows


def all_question_strings():
    train, val, test, diag, unk = (build_train_pairs(), build_val_rows(),
                                    build_test_rows(), build_arith_unseen(),
                                    build_heldout_unknown())
    out = []
    for p in train:
        out.append(("train", p[1]))
    for r in val + test + diag + unk:
        out.append((r["id"].split("_")[0], r["question"]))
    return out


def validate_all():
    train = build_train_pairs()
    val = build_val_rows()
    test = build_test_rows()
    diag = build_arith_unseen()
    unk = build_heldout_unknown()

    # 1. Train: 84 pairs, 14 per category (6 categories, 7 concepts × 2)
    assert len(train) == 84
    cats = [p[0] for p in train]
    for c in ["arithmetic", "facts", "science", "programming", "instruction", "conversation"]:
        assert cats.count(c) == 14, f"train {c}: {cats.count(c)} != 14"

    # 2. Val: 21, Test: 21
    assert len(val) == 21
    assert len(test) == 21

    # 3. Arith unseen: 6
    assert len(diag) == 6

    # 4. Heldout unknown: 7
    assert len(unk) == 7

    # 5. Concepts: 42
    concepts = {p[3] for p in train}
    assert len(concepts) == 42
    assert concepts == set(LEGACY_CONCEPTS)

    # 6. Each concept has 2 train wordings
    by_concept = {}
    for p in train:
        by_concept.setdefault(p[3], 0)
        by_concept[p[3]] += 1
    for c, cnt in by_concept.items():
        assert cnt == 2, f"concept {c}: {cnt} wordings"

    # 7. Global casefold question uniqueness
    seen = {}
    for p in train:
        key = p[1].casefold()
        assert key not in seen, f"duplicate train question: {p[1]!r}"
        seen[key] = "train"
    for name, rows in [("val", val), ("test", test), ("diag", diag), ("unk", unk)]:
        for r in rows:
            key = r["question"].casefold()
            assert key not in seen, f"{name} {r['id']}: question duplicates {seen[key]}"
            seen[key] = name

    # 8. Val/test concepts partition the 42
    val_concepts = {r["concept"] for r in val}
    test_concepts = {r["concept"] for r in test}
    assert val_concepts == VAL_CONCEPTS
    assert test_concepts == TEST_CONCEPTS
    assert not val_concepts & test_concepts

    # 9. Answer consistency per concept
    concept_answer = {p[3]: p[2] for p in train}
    for name, rows in [("val", val), ("test", test)]:
        for r in rows:
            assert r["expected"] == concept_answer[r["concept"]], \
                f"{name} {r['id']}: answer mismatch"

    # 10. Arith unseen operands disjoint from train
    num = re.compile(r"\d+")
    train_num = set()
    for p in train:
        if p[0] == "arithmetic":
            train_num |= set(num.findall(p[1]))
    for r in diag:
        ops = set(num.findall(r["question"]))
        assert not ops & train_num, f"{r['id']}: operands {ops & train_num} seen in train"

    # 11. Unknown answers uniform
    unk_answers = {r["expected"].lower().rstrip(".") for r in unk}
    assert unk_answers == {"i do not know"}

    # 12. Byte-ASCII, no END/PAD
    chunks = [f"{q} {a}" for _, q, a, _ in train]
    chunks += [f"{r['question']} {r['expected']}" for r in val + test + diag + unk]
    blob = "\n".join(chunks)
    assert all(ord(c) < 128 for c in blob)
    assert chr(END) not in blob
    assert "\x00" not in blob

    # 13. Schema
    for name, rows in [("val", val), ("test", test), ("diag", diag), ("unk", unk)]:
        for r in rows:
            assert set(r) == {"id", "category", "question", "expected", "acceptable", "concept"}
            assert r["expected"] in r["acceptable"]
        assert len({r["question"] for r in rows}) == len(rows)

    return {
        "train": len(train), "val": len(val), "test": len(test),
        "arith_unseen": len(diag), "heldout_unknown": len(unk),
        "concepts": len(concepts),
    }


def write_outputs(out_dir=None):
    out_dir = Path(out_dir) if out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    train = build_train_pairs()
    val = build_val_rows()
    test = build_test_rows()
    diag = build_arith_unseen()
    unk = build_heldout_unknown()

    (out_dir / "qa_5_6_train.json").write_text(
        json.dumps([{"category": c, "question": q, "answer": a, "concept": con}
                    for c, q, a, con in train], indent=2), encoding="utf-8")
    (out_dir / "qa_5_6_val.json").write_text(json.dumps(val, indent=2), encoding="utf-8")
    (out_dir / "qa_5_6_test.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    (out_dir / "qa_5_6_arith_unseen.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    (out_dir / "qa_5_6_heldout_unknown.json").write_text(json.dumps(unk, indent=2), encoding="utf-8")

    print(f"Wrote 5 files to {out_dir}")
    print(f"  train: {len(train)} pairs (42 concepts × 2)")
    print(f"  val: {len(val)} | test: {len(test)} | arith_unseen: {len(diag)} | heldout_unknown: {len(unk)}")


if __name__ == "__main__":
    counts = validate_all()
    print("All validation gates passed:", counts)
    write_outputs()