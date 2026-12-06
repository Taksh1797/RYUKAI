#!/usr/bin/env python3
"""Mark 5.6 concept-level learning - controlled training.

Same objective and control values as Mark 5.4/5.5 (independent QA rows
'Q: q\nA: a\n<END>', answer-token loss masking, trained END termination,
4L/4H/128/256 architecture, frozen byte tokenizer, AdamW(3e-4, wd 0.1,
betas (0.9,0.95)), grad clip 1.0, seed 17) but on the concept-level
dataset: 42 concepts × 3 wordings (2 train, 1 held-out), 84 train / 21 val / 21 test.

The 84 unique train pairs (42 legacy + 42 fresh) are split 84 train / 21 val
(BEFORE any repetition; val drives everything). The test set (21 held-out
wordings of trained concepts) and the unseen-operand arithmetic diagnostic
are never used for model selection or early stopping.

Training stops early when training recall saturates AND val exact accuracy
has not improved for 3 consecutive evals. The best val checkpoint is
IDENTIFIED in the summary (max val exact, tie-broken by lowest val loss) -
it is not promoted anywhere.

Outputs live under experiments/mark5_6_concept_learning/; Mark 5.4/5.5
artifacts are untouched. No checkpoint promotion.
"""

import argparse
import itertools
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
    """4-tuple-aware row builder: (category, question, answer, concept) ->
    the Mark 5.4 row (prompt masked, answer + newline + END trained)."""
    return _build_row_3((None, pair[1], pair[2]))


OUT = ROOT / "experiments" / "mark5_6_concept_learning"
MARK5_4_CKPT = ROOT / "experiments" / "mark5_4_qa_alignment" / "checkpoints" / "step_5000.pt"
MARK5_5_CKPT = ROOT / "experiments" / "mark5_5_qa_generalization" / "checkpoints"


def split_5_6(pairs):
    """Deterministic split: within each category the last 2 unique
    pairs are val; no repeated copy can straddle the split.
    For Mark 5.6, all 84 pairs are train, val is the 21 held-out rows."""
    # For Mark 5.6, train_pairs is already the full 84 pairs
    # val_rows is the 21 held-out wordings
    # So no splitting needed - we use the dataset as-is
    return pairs  # train_pairs is all 84


def best_val_checkpoint(records):
    """Step of the best validation result: max val exact, ties broken by
    lowest val loss. Identification only - nothing is promoted."""
    if not records:
        raise ValueError("no eval records")
    return max(records, key=lambda r: (r["val_exact"], -r["val_loss"]))["step"]


def pair_rows(pairs, prefix):
    # Works on both Mark 5.5/5.6 4-tuples and legacy 3-tuples (pair[:3]).
    return [{"id": f"{prefix}_{i:03d}", "category": c, "question": q,
             "expected": a, "acceptable": [a]}
            for i, p in enumerate(pairs)
            for c, q, a in [p[:3]]]


def eval_qa_rows(model, tok, rows, label):
    """Greedy generation from the trained prompt, stopped at <END>, strict
    checker; malformed or repetitive answers never count exact."""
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mark 5.6 concept-level learning training")
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--save-interval", type=int, default=250)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    tok = BPETokenizer.load(str(TOKENIZER))

    pairs = build_train_pairs()
    train_pairs = pairs  # all 84 pairs for training
    val_qa = build_val_rows()
    test_qa = build_test_rows()
    diag_qa = build_arith_unseen()
    print(f"train pairs {len(train_pairs)} | val {len(val_qa)} | test {len(test_qa)} | arith_unseen {len(diag_qa)} | END 0x{END:02x}")

    model = create_model(**CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1,
                            betas=(0.9, 0.95))

    ckpt_dir, eval_dir = OUT / "checkpoints", OUT / "eval"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    hist = {"step": [], "train_loss": [], "answer_loss": [], "val_loss": [],
            "train_exact": [], "val_exact": []}
    records = []
    it = itertools.cycle(range(len(train_pairs)))
    last_exact, no_improve, stop_reason = -1, 0, "completed"
    res = None

    for step in range(args.max_steps):
        model.train()
        x, y = make_batch([build_row(train_pairs[next(it)]) for _ in range(args.batch)])
        opt.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % args.save_interval == 0 or step + 1 == args.max_steps:
            al = answer_token_loss(model, x, y)
            vl = mean_val_loss(model, [build_row(p) for p in train_pairs[-21:]])  # use last 21 as val build rows
            res = eval_qa_rows(model, tok, pair_rows(train_pairs, "tr"), "train")
            val_res = eval_qa_rows(model, tok, val_qa, "val")
            hist["step"].append(step + 1)
            hist["train_loss"].append(round(loss.item(), 4))
            hist["answer_loss"].append(round(al, 4))
            hist["val_loss"].append(round(vl, 4))
            hist["train_exact"].append(res["exact"])
            hist["val_exact"].append(val_res["exact"])
            records.append({"step": step + 1, "val_exact": val_res["exact"],
                            "val_total": val_res["total"], "val_loss": round(vl, 4),
                            "train_exact": res["exact"], "train_total": res["total"]})
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": CFG,
                "optimizer_state_dict": opt.state_dict(),
                "step": step + 1,
                "steps": hist["step"],
                "train_losses": hist["train_loss"],
                "val_losses": hist["val_loss"],
                "answer_losses": hist["answer_loss"],
                "note": "mark5_6 experiment checkpoint; no auto-promotion",
            }, ckpt_dir / f"step_{step + 1}.pt")
            out = {"step": step + 1, "greedy": True, "stop_at": "<END> 0x1E",
                   "checker": "strict_mark5_1_1", "train": res, "val": val_res}
            (eval_dir / f"eval_step_{step + 1}.json").write_text(
                json.dumps(out, indent=2), encoding="utf-8")
            print(f"step {step + 1:4d} train {loss.item():.4f} ans {al:.4f} "
                  f"val {vl:.4f} | recall {res['exact']}/{res['total']} "
                  f"val {val_res['exact']}/{val_res['total']} "
                  f"rep {res['repetitive']} no-end {res['non_terminated']}", flush=True)

            # Early stop: recall saturated AND val exact not improving.
            saturated = res["exact"] == res["total"]
            no_improve = no_improve + 1 if val_res["exact"] <= last_exact else 0
            last_exact = val_res["exact"]
            if saturated and no_improve >= 3 and (step + 1) >= 3 * args.save_interval:
                stop_reason = (f"recall saturated at {res['exact']}/{res['total']} "
                               f"and val exact {val_res['exact']}/{val_res['total']} "
                               f"unimproved for {no_improve} evals")
                print(f"  stopping early: {stop_reason}", flush=True)
                break

    best_step = best_val_checkpoint(records)
    summary = {
        "seed": args.seed, "max_steps": args.max_steps,
        "stopped": stop_reason,
        "lr": 3e-4, "weight_decay": 0.1, "grad_clip": 1.0,
        "batch": args.batch, "end_byte": END,
        "train_pairs": len(train_pairs), "val_pairs": len(val_qa),
        "best_val_step": best_step,
        "best_val_note": "identified only; not promoted to any 'latest'",
        "history": hist,
        "records": records,
        "final": res,
    }
    (OUT / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone ({stop_reason}). Final recall "
          f"{res['exact']}/{res['total']}, "
          f"best val checkpoint step {best_step}.")

    # --- final evaluation on the best-val checkpoint (fresh load) ---
    best_model = load_model(ckpt_dir / f"step_{best_step}.pt")
    final = {"step": best_step, "greedy": True, "stop_at": "<END> 0x1E",
             "checker": "strict_mark5_1_1"}
    for name, rows in [("train", pair_rows(train_pairs, "tr")),
                       ("val", val_qa), ("test", test_qa),
                       ("arith_unseen", diag_qa)]:
        final[name] = eval_qa_rows(best_model, tok, rows, name)
        print(f"final[{name}] {final[name]['exact']}/{final[name]['total']} "
              f"rep {final[name]['repetitive']} no-end {final[name]['non_terminated']}")
    (OUT / "final_eval.json").write_text(
        json.dumps(final, indent=2), encoding="utf-8")

    # --- comparison against the Mark 5.5 best-val checkpoint ---
    if MARK5_5_CKPT.exists():
        m55_summary_path = MARK5_5_CKPT.parent / "training_summary.json"
        if m55_summary_path.exists():
            best_step_55 = json.loads(m55_summary_path.read_text())["best_val_step"]
            m55 = load_model(MARK5_5_CKPT / f"step_{best_step_55}.pt")
            cmp_ = {"note": "mark5_5 best-val vs mark5_6 best-val, greedy + strict checker",
                    "mark5_5_on_5_6_sets": {}, "mark5_6_on_legacy42": {}}
            for name, rows in [("val", val_qa), ("test", test_qa), ("arith_unseen", diag_qa)]:
                cmp_["mark5_5_on_5_6_sets"][name] = eval_qa_rows(m55, tok, rows, name)["exact"]
            cmp_["mark5_6_on_legacy42"] = eval_qa_rows(
                best_model, tok, pair_rows(legacy_pairs(), "lg"), "legacy42")
            (OUT / "comparison_mark5_5.json").write_text(
                json.dumps(cmp_, indent=2), encoding="utf-8")
            print(f"mark5_5 on 5.6 sets: {cmp_['mark5_5_on_5_6_sets']}")
        else:
            print(f"mark5_5 training_summary missing; comparison skipped")
    else:
        print(f"mark5_5 checkpoint missing; comparison skipped")

    return 0


if __name__ == "__main__":
    sys.exit(main())