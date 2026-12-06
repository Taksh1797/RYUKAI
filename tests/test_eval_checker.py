"""Tests for strict answer checking in eval_model.py (Mark 5.1.1 audit).

The legacy checker used case-insensitive substring matching, so "6" matched
"16" and "M" matched "formers". The strict checker must:
- compare whole answers, never substrings (partial credit is reported
  separately and must never count as exact);
- compare numbers by value, with the first number token in the answer;
- never credit question echoes, empty or chained generations;
- normalize case, whitespace and a trailing period for text answers.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_model import check_answer, extract_answer, norm_text, extract_first_number


def q(category, question, expected, acceptable=None):
    return {"id": "t", "category": category, "question": question,
            "expected": expected, "acceptable": acceptable or []}


# --- numeric: "6" must not match "16", "16" must not match "160"

def test_six_does_not_match_sixteen():
    assert not check_answer(q("arithmetic", "What is 12 - 6?", "6"), "16")["exact"]


def test_sixteen_does_not_match_sixteen_zero():
    assert not check_answer(q("arithmetic", "What is 4 * 4?", "16"), "160")["exact"]


def test_incorrect_arithmetic_answer():
    v = check_answer(q("arithmetic", "What is 156 + 87?", "243"), "250")
    assert not v["exact"] and not v["partial"]


def test_correct_arithmetic_answer():
    assert check_answer(q("arithmetic", "What is 8 - 1?", "7"), "7")["exact"]


def test_correct_numeric_answer_with_harmless_whitespace():
    assert check_answer(q("arithmetic", "What is 17 + 24?", "41"), "   41\t")["exact"]


def test_equivalent_numeric_format():
    # leading zeros and a trailing period are harmless formatting
    assert check_answer(q("arithmetic", "What is 8 - 1?", "7"), "007")["exact"]
    assert check_answer(q("arithmetic", "What is 8 - 1?", "7"), "7.")["exact"]


# --- scalar: a numeric target must be answered by EXACTLY one number

def test_repeated_numbers_do_not_match_scalar():
    # Mark 5.2 false positive: the generator looped "1 1 1 2 3 4", and the old
    # first-number rule matched scalar target "1". A scalar answer is exactly
    # one numeric value; anything else is not an exact match.
    v = check_answer(q("arithmetic", "What is the smallest?", "1"), "1 1 1 2 3 4")
    assert not v["exact"]


# --- counting: ordered-sequence validator

def test_counting_sequence_comma_separated_is_ordered_match():
    # "Count to 5." is checked as the ordered number sequence 1..5, not by
    # text equality, so a comma-separated answer still counts.
    qn = q("instruction", "Count to 5.", "1 2 3 4 5")
    assert check_answer(qn, "1, 2, 3, 4, 5")["exact"]


def test_counting_sequence_out_of_order_not_exact():
    qn = q("instruction", "Count to 5.", "1 2 3 4 5")
    assert not check_answer(qn, "5 4 3 2 1")["exact"]


def test_counting_sequence_incomplete_not_exact():
    qn = q("instruction", "Count to 8.", "1 2 3 4 5 6 7 8")
    assert not check_answer(qn, "1 2 3 4 5")["exact"]


def test_counting_sequence_partial_is_not_exact():
    # a stopped sequence is partial at most, never exact
    qn = q("instruction", "Count to 8.", "1 2 3 4 5 6 7 8")
    v = check_answer(qn, "1 2 3 4")
    assert not v["exact"]


def test_chemical_notation_O2_is_not_the_number_2():
    # regression from the first strict audit: candidate generated "2" for
    # "What gas do plants produce?" and scored EXACT because the acceptable
    # "O2" was parsed as the number 2. O2 is chemistry notation, text.
    qn = q("basic_science", "What gas do plants produce?", "oxygen",
           ["oxygen", "Oxygen", "O2"])
    assert not check_answer(qn, "2")["exact"]
    assert check_answer(qn, "O2")["exact"]
    assert check_answer(qn, "oxygen")["exact"]


# --- question echo without an answer must never be correct

def test_question_echo_not_correct():
    v = check_answer(q("arithmetic", "What is 17 + 24?", "41"), "What is 17 + 24?")
    assert not v["exact"]
    assert v["failure"] == "question_echo"


def test_generation_chained_with_next_question_is_cut():
    # answer "4" followed by a new question block: the 4 still counts,
    # the chained question does not pollute the comparison
    assert check_answer(q("arithmetic", "What is 2 + 2?", "4"),
                        "4\nQ: What is 5 + 5?\nA:")["exact"]
    assert not check_answer(q("arithmetic", "What is 2 + 2?", "4"),
                            "\nQ: What is 5 + 5?\nA:")["exact"]


# --- empty / malformed generations

def test_empty_generation():
    v = check_answer(q("arithmetic", "What is 2 + 2?", "4"), "")
    assert not v["exact"] and v["failure"] == "empty_or_too_short"


def test_whitespace_only_generation():
    v = check_answer(q("general_knowledge", "What is the capital of Italy?", "Rome"), "   ")
    assert not v["exact"] and v["failure"] == "empty_or_too_short"


# --- partial matches must never count as exact

def test_partial_match_never_counts_as_exact():
    # legacy substring rule let "6" inside "16" score; now: partial only
    qn = q("instruction", "Count to 8.", "1 2 3 4 5 6 7 8",
           ["1", "2", "3", "4", "5", "6", "7", "8"])
    v = check_answer(qn, "16")
    assert v["partial"] and not v["exact"]


def test_text_partial_only():
    qn = q("general_knowledge", "What is the capital of Italy?", "Rome",
           ["Rome", "rome"])
    v = check_answer(qn, "It is Rome, in the north.")
    assert not v["exact"] and v["partial"]


# --- text: normalized comparison (case, whitespace, trailing period)

def test_text_normalized_case_and_punctuation():
    assert check_answer(q("general_knowledge", "What is the capital of Italy?",
                          "Rome"), "rome.")["exact"]
    assert check_answer(q("conversation", "Good morning!", "Good morning",
                          ["good morning", "morning", "hello", "hi"]),
                         "GOOD  MORNING")["exact"]


def test_text_unrelated_word_is_not_correct():
    v = check_answer(q("general_knowledge", "What is the capital of Italy?", "Rome"),
                     "Berlin")
    assert not v["exact"] and not v["partial"]


# --- helpers

def test_extract_answer_cuts_at_next_question_block():
    assert extract_answer("16\nQ: What is 62 + 30?\nA") == "16"
    assert extract_answer("Q: What is 5 + 5?\nA:") == ""
    assert extract_answer("A: 41") == "41"


def test_norm_text():
    assert norm_text("  ROME . ") == "rome"
    assert norm_text("a\n\nb") == "a b"


def test_extract_first_number():
    assert extract_first_number("16") == 16
    assert extract_first_number("abc") is None
    assert extract_first_number("  7 ") == 7
