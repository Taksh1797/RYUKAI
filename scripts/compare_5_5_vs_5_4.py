#!/usr/bin/env python3
"""Mark 5.5 vs Mark 5.4 comparison from existing checkpoints.

Loads the Mark 5.5 best-val checkpoint (identified in
experiments/mark5_5_qa_generalization/training_summary.json, NOT promoted)
and the Mark 5.4 step_5000 checkpoint, runs the same greedy + strict
checker evals both ways, and writes
experiments/mark5_5_qa_generalization/comparison_mark5_4.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_qa_dataset_5_5 import build_arith_unseen, build_test_rows, build_val_rows
from make_small_qa_dataset import build_pairs as legacy_pairs
from src import BPETokenizer
from train_mark5_5 import (MARK5_4_CKPT, OUT, TOKENIZER, eval_qa_rows,
                           load_model, pair_rows)


def main(argv: list[str] | None = None) -> int:
    tok = BPETokenizer.load(str(TOKENIZER))
    best_step = json.loads(
        (OUT / "training_summary.json").read_text(encoding="utf-8"))["best_val_step"]
    m55 = load_model(OUT / "checkpoints" / f"step_{best_step}.pt")

    cmp_ = {
        "note": "mark5_4 step_5000 vs mark5_5 best-val, greedy + strict checker",
        "mark5_5_best_val_step": best_step,
        "mark5_4_on_5_5_sets": {},
        "mark5_5_on_5_5_sets": {},
        "mark5_5_on_legacy42": {},
    }
    sets = {"val": build_val_rows(), "test": build_test_rows(),
            "arith_unseen": build_arith_unseen()}
    if MARK5_4_CKPT.exists():
        m54 = load_model(MARK5_4_CKPT)
        for name, rows in sets.items():
            cmp_["mark5_4_on_5_5_sets"][name] = eval_qa_rows(m54, tok, rows, name)["exact"]
    for name, rows in sets.items():
        cmp_["mark5_5_on_5_5_sets"][name] = eval_qa_rows(m55, tok, rows, name)["exact"]
    cmp_["mark5_5_on_legacy42"] = eval_qa_rows(
        m55, tok, pair_rows(legacy_pairs(), "lg"), "legacy42")
    (OUT / "comparison_mark5_4.json").write_text(
        json.dumps(cmp_, indent=2), encoding="utf-8")
    print(json.dumps({k: cmp_[k] for k in
                      ["mark5_4_on_5_5_sets", "mark5_5_on_5_5_sets",
                       "mark5_5_on_legacy42"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
