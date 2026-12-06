#!/usr/bin/env python3
"""Evaluation script for RYUKAI basic QA capabilities."""

import json
import argparse
import re
import torch
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from src import BPETokenizer, create_model


def load_questions(path: str) -> list:
    with open(path, 'r') as f:
        data = json.load(f)
    return data["questions"]


def generate_answer(model, tokenizer, question: str, max_new_tokens: int = 50,
                    temperature: float = 0.7, top_k: int = 50, device: str = "cpu") -> str:
    """Generate answer for a question."""
    # Format as instruction
    prompt = f"Q: {question}\nA:"
    input_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        output = model.generate(
            input_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

    generated_ids = output[0].tolist()
    generated_text = tokenizer.decode(generated_ids)
    # Extract only the answer part
    if "A:" in generated_text:
        answer = generated_text.split("A:")[-1].strip()
    else:
        answer = generated_text[len(prompt):].strip()
    return answer


def norm_text(s: str) -> str:
    """Lowercase, collapse whitespace, strip one trailing period."""
    s = re.sub(r"\s+", " ", s.lower()).strip()
    if s.endswith("."):
        s = s[:-1].rstrip()
    return s


def extract_answer(generated: str) -> str:
    """Keep only the generated answer: cut at the next 'Q:' block and
    strip a leading 'A:' if present. Chained questions cannot pollute
    the comparison."""
    s = generated.replace("\n", " ")
    m = re.search(r"\bQ\s*:", s)
    if m:
        s = s[:m.start()]
    s = s.strip()
    if re.match(r"^A:\s*", s):
        s = re.sub(r"^A:\s*", "", s)
    return s.strip()


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_numbers(text: str) -> list:
    """All numbers in order, as floats."""
    return [float(x) for x in _NUMBER_RE.findall(text)]


def extract_first_number(text: str):
    nums = extract_numbers(text)
    return nums[0] if nums else None


def _is_numeric_target(t: str) -> bool:
    """True when t is built only from number tokens - a scalar '7' or an
    ordered sequence '1 2 3' - so the answer is compared as the ordered
    list of its numbers. 'O2' and '299792458 m/s' carry letters and stay
    in text mode, otherwise a generated '2' would match 'O2'."""
    return not re.search(r"[A-Za-z]", re.sub(_NUMBER_RE, "", t))


def _num_equal(a: str, b: str) -> bool:
    """Ordered list of numbers must match exactly. A scalar target accepts
    only a single equal number; a counting target only its exact ordered
    sequence. So '1 1 1 2 3 4' does not match scalar '1', and '5 4 3' does
    not match '1 2 3'."""
    return extract_numbers(a) == extract_numbers(b)


def check_answer(q: dict, generated: str) -> dict:
    """Strict check. q: question dict with 'question', 'expected', 'acceptable'.
    Returns dict with keys:
    exact: whole-answer match (numeric by value, text normalized).
    partial: expected/acceptable appears inside a longer answer.
             NEVER counts as exact (regression for the legacy
             substring rule that let '6' match '16').
    failure: empty_or_too_short | question_echo | none
    """
    ans = extract_answer(generated)
    expected = q["expected"]
    acceptable = q.get("acceptable", [])
    exp_norm = norm_text(expected)
    acceptable_norm = [norm_text(a) for a in acceptable]

    ans_norm = norm_text(ans)
    partial = exp_norm and exp_norm in ans_norm and exp_norm != ans_norm
    for a in acceptable_norm:
        if a and a in ans_norm and a != ans_norm:
            partial = True

    if _is_numeric_target(exp_norm) and _num_equal(ans, exp_norm):
        return {"exact": True, "partial": False, "failure": "none"}
    for a in acceptable_norm:
        if _is_numeric_target(a) and _num_equal(ans, a):
            return {"exact": True, "partial": False, "failure": "none"}

    exact = bool(exp_norm and ans_norm == exp_norm)
    if not exact:
        for a in acceptable_norm:
            if a and ans_norm == a:
                exact = True
                break

    if exact:
        return {"exact": True, "partial": False, "failure": "none"}

    if len(ans_norm) < 2:
        return {"exact": False, "partial": False, "failure": "empty_or_too_short"}
    if norm_text(q["question"]) in ans_norm:
        # the raw question text was echoed back with no separate answer
        return {"exact": False, "partial": False, "failure": "question_echo"}
    return {"exact": False, "partial": partial, "failure": "none"}


def main():
    parser = argparse.ArgumentParser(description="Evaluate RYUKAI on basic QA")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--tokenizer", type=str, required=True, help="Tokenizer path")
    parser.add_argument("--questions", type=str, default="eval_questions.json", help="Questions file")
    parser.add_argument("--max_new_tokens", type=int, default=50, help="Max new tokens")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--device", type=str, default="cpu", help="Device")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for results")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    print(f"Using {args.threads} CPU threads")

    # Load tokenizer
    print(f"Loading tokenizer from {args.tokenizer}...")
    tokenizer = BPETokenizer.load(args.tokenizer)
    print(f"Vocabulary size: {len(tokenizer)}")

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=args.device)

    model_config = checkpoint.get("model_config", {})
    vocab_size = model_config.get("vocab_size", len(tokenizer))
    n_layer = model_config.get("n_layer", 4)
    n_head = model_config.get("n_head", 4)
    n_embd = model_config.get("n_embd", 128)
    block_size = model_config.get("block_size", 256)

    model = create_model(
        vocab_size=vocab_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        block_size=block_size,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(args.device)
    model.eval()

    print(f"Model parameters: {model.get_num_params():,}")
    print(f"Step: {checkpoint.get('step', 'unknown')}")
    print(f"Best val loss: {checkpoint.get('best_val_loss', 'unknown')}")

    # Load questions
    questions = load_questions(args.questions)
    print(f"\nLoaded {len(questions)} questions")

    # Evaluate
    results = []
    category_stats = {}

    for i, q in enumerate(questions):
        print(f"\n[{i+1}/{len(questions)}] {q['category']}: {q['question']}")
        answer = generate_answer(model, tokenizer, q["question"],
                                 args.max_new_tokens, args.temperature, args.top_k, args.device)
        verdict = check_answer(q, answer)
        is_correct = verdict["exact"]

        category = q["category"]
        if category not in category_stats:
            category_stats[category] = {"total": 0, "correct": 0}
        category_stats[category]["total"] += 1
        if is_correct:
            category_stats[category]["correct"] += 1

        result = {
            "id": q["id"],
            "category": category,
            "question": q["question"],
            "expected": q["expected"],
            "generated": answer,
            "correct": is_correct,
            "partial": verdict["partial"],
            "failure_type": verdict["failure"],
        }
        results.append(result)

        status = "OK" if is_correct else ("PARTIAL" if verdict["partial"] else "FAIL")
        print(f"  {status} Expected: {q['expected']}")
        print(f"  Generated: {answer[:100]}")
        if verdict["failure"] != "none":
            print(f"  Failure: {verdict['failure']}")

    # Summary
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    partial = sum(1 for r in results if r.get("partial") and not r["correct"])
    accuracy = correct / total * 100

    print(f"\n{'='*60}")
    print(f"EXACT ACCURACY: {correct}/{total} = {accuracy:.1f}%")
    print(f"PARTIAL ONLY: {partial}/{total} (never counted as exact)")
    print(f"{'='*60}")

    print("\nBY CATEGORY:")
    for cat, stats in sorted(category_stats.items()):
        cat_acc = stats["correct"] / stats["total"] * 100
        print(f"  {cat}: {stats['correct']}/{stats['total']} = {cat_acc:.1f}%")

    # Failure analysis
    failures = [r for r in results if not r["correct"]]
    if failures:
        failure_types = {}
        for f in failures:
            ft = f["failure_type"] or "unknown"
            failure_types[ft] = failure_types.get(ft, 0) + 1
        print("\nFAILURE ANALYSIS:")
        for ft, count in sorted(failure_types.items(), key=lambda x: -x[1]):
            print(f"  {ft}: {count}")

    # Sample outputs
    print("\nSAMPLE OUTPUTS (first 5):")
    for r in results[:5]:
        status = "OK" if r["correct"] else "FAIL"
        print(f"  {status} Q: {r['question']}")
        print(f"      A: {r['generated'][:80]}")

    # Save results
    if args.output:
        output_data = {
            "checkpoint": args.checkpoint,
            "step": checkpoint.get("step"),
            "best_val_loss": checkpoint.get("best_val_loss"),
            "checker": "strict_mark5_1_1" if "partial" in results[0] else "legacy_substring",
            "total_questions": total,
            "correct": correct,
            "partial": partial,
            "accuracy": accuracy,
            "by_category": {k: v["correct"]/v["total"]*100 for k, v in category_stats.items()},
            "failure_analysis": failure_types if failures else {},
            "results": results,
        }
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to {args.output}")

    return 0 if correct > 0 else 1


if __name__ == "__main__":
    sys.exit(main())