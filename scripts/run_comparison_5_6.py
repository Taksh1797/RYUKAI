#!/usr/bin/env python3
"""Run comparison between Mark 5.5 and Mark 5.6 checkpoints."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_model import check_answer
from make_qa_dataset_5_6 import (
    build_arith_unseen,
    build_test_rows,
    build_train_pairs,
    build_val_rows,
)
from make_small_qa_dataset import build_pairs as legacy_pairs
from src import BPETokenizer, create_model
from train_mark5_3 import repetitive
from train_mark5_4 import (
    CFG,
    END,
    TOKENIZER,
    answer_token_loss,
    generate_answer,
    make_batch,
    mean_val_loss,
)
from train_mark5_4 import build_row as _build_row_3


def build_row(pair):
    return _build_row_3((None, pair[1], pair[2]))


def pair_rows(pairs, prefix):
    return [
        {"id": f"{prefix}_{i:03d}", "category": c, "question": q, "expected": a, "acceptable": [a]}
        for i, p in enumerate(pairs)
        for c, q, a in [p[:3]]
    ]


def eval_qa_rows(model, tok, rows, label):
    model.eval()
    results = []
    for r in rows:
        gen, terminated = generate_answer(model, tok, r["question"])
        v = check_answer(r, gen)
        rep = repetitive(gen)
        exact = v["exact"] and not rep
        results.append({
            "id": r["id"], "category": r.get("category", label),
            "question": r["question"], "expected": r["expected"],
            "generated": gen, "correct": exact, "partial": v["partial"],
            "failure_type": "repetitive" if (rep and not v["exact"]) else v["failure"],
            "terminated": terminated, "repetitive": rep,
        })
    return {
        "exact": sum(r["correct"] for r in results),
        "total": len(results),
        "repetitive": sum(r["repetitive"] for r in results),
        "non_terminated": sum(not r["terminated"] for r in results),
        "results": results,
    }


def load_model(path):
    ck = torch.load(str(path), weights_only=False)
    m = create_model(**ck["model_config"])
    m.load_state_dict(ck["model_state_dict"])
    return m


# Load Mark 5.5 best-val checkpoint
MARK5_5_CKPT = ROOT / "experiments" / "mark5_5_qa_generalization" / "checkpoints"
m55_summary = MARK5_5_CKPT.parent / "training_summary.json"
best_step_55 = json.loads(m55_summary.read_text())["best_val_step"]
m55 = load_model(MARK5_5_CKPT / f"step_{best_step_55}.pt")

# Load Mark 5.6 best-val checkpoint
MARK5_6_CKPT = ROOT / "experiments" / "mark5_6_concept_learning" / "checkpoints"
m56_summary = json.loads((ROOT / "experiments" / "mark5_6_concept_learning" / "training_summary.json").read_text())
best_step_56 = m56_summary["best_val_step"]
m56 = load_model(MARK5_6_CKPT / f"step_{best_step_56}.pt")

tok = BPETokenizer.load(str(TOKENIZER))

val_qa = build_val_rows()
test_qa = build_test_rows()
diag_qa = build_arith_unseen()
train_pairs = build_train_pairs()

cmp_ = {"note": "mark5_5 best-val vs mark5_6 best-val, greedy + strict checker",
        "mark5_5_on_5_6_sets": {}, "mark5_6_on_legacy42": {}}

for name, rows in [("val", val_qa), ("test", test_qa), ("arith_unseen", diag_qa)]:
    cmp_["mark5_5_on_5_6_sets"][name] = eval_qa_rows(m55, tok, rows, name)["exact"]
    print(f"mark5_5 on {name}: {cmp_['mark5_5_on_5_6_sets'][name]}")

cmp_["mark5_6_on_legacy42"] = eval_qa_rows(
    m56, tok, pair_rows(legacy_pairs(), "lg"), "legacy42")
print(f"mark5_6 on legacy42: {cmp_['mark5_6_on_legacy42']['exact']}/{cmp_['mark5_6_on_legacy42']['total']}")

OUT = ROOT / "experiments" / "mark5_6_concept_learning"
(OUT / "comparison_mark5_5.json").write_text(json.dumps(cmp_, indent=2), encoding="utf-8")
print("comparison saved")