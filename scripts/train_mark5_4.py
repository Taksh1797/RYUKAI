#!/usr/bin/env python3
"""Mark 5.4 Q/A objective alignment.

Trains a fresh model on each QA example as an INDEPENDENT sequence:

    Q: {question}\nA: {answer}\n<END>

with prompt labels masked (-1), so the objective is "given this question,
produce the answer and terminate" - not stream continuation (the Mark 5.3
failure mode). Rows are right-padded; causal attention (src/model.py) keeps
rows independent, so padded positions neither leak into the loss (labels -1)
nor contaminate another example's context (requirement 2).

<END> is byte 0x1E - unused by the byte-ASCII dataset, and the 256-vocab
byte tokenizer is frozen, so the terminator reuses an existing embedding row
(no architecture change). Inference uses the exact trained prompt
'Q: {q}\nA: ' and greedy generation stops at <END> (harness-side wrapper;
the model is not modified).

The 42 UNIQUE pairs are split 36 train / 6 val BEFORE repetition - repeated
copies never straddle the split (the Mark 5.3 90/10 char-split defect).
Val loss is computed on the val pairs' independent rows.

Everything else holds the Mark 5.3 control values: 4L/4H/128/256
architecture, byte tokenizer, AdamW(3e-4, wd 0.1, betas (0.9,0.95)),
grad clip 1.0, seed 17. Outputs live under experiments/mark5_4_qa_alignment/;
Mark 5.3 artifacts are untouched. No checkpoint promotion.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_model import check_answer
from make_small_qa_dataset import build_pairs
from src import BPETokenizer, create_model
from train_mark5_3 import repetitive

CFG = dict(vocab_size=256, n_layer=4, n_head=4, n_embd=128, block_size=256)
END = 0x1E          # trained terminator; unused byte in the dataset
PAD = 0             # right-padding token; excluded from loss via y = -1
TOKENIZER = ROOT / "checkpoints" / "mark5_1_qa" / "tokenizer.json"
OUT = ROOT / "experiments" / "mark5_4_qa_alignment"


def prompt_text(question: str) -> str:
    """The exact prefix the row is trained on - the inference prompt (req 6)."""
    return f"Q: {question}\nA: "


def build_row(pair):
    """One QA example as an independent sequence.

    x: prompt + answer + '\\n'  (the input ends at the newline; <END> is a
    trained target, not an input token - the model learns '\\n' -> END).
    y: next-token labels. Positions 0..m-2 (the prompt, up to but not
    including the last prompt char) are -1; position m-1 predicts the first
    answer char, so loss runs exactly over answer + '\\n' + END (reqs 3, 4).
    len(x) == len(y)."""
    _, q, a = pair
    p = prompt_text(q)
    m = len(p)
    x_str = p + a + "\n"
    x = [ord(c) for c in x_str]
    y = [-1] * (m - 1) + [ord(c) for c in a + "\n" + chr(END)]
    assert len(x) == len(y), "input and label lengths must match"
    assert len(x) <= CFG["block_size"], f"row overflows the window: {q!r}"
    assert all(ord(c) < 128 for c in x_str), "row must be byte-ASCII"
    assert END not in x, "terminator byte must not appear in the input"
    return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def make_batch(rows):
    """Right-pad ragged rows to one batch. Padded positions carry x=PAD and
    y=-1, so they contribute nothing to the loss (req 4)."""
    T = max(len(x) for x, _ in rows)
    x = torch.full((len(rows), T), PAD, dtype=torch.long)
    y = torch.full((len(rows), T), -1, dtype=torch.long)
    for i, (xi, yi) in enumerate(rows):
        x[i, :len(xi)] = xi
        y[i, :len(yi)] = yi
    return x, y


def split_unique(pairs):
    """Split the UNIQUE pairs 36/6 before any repetition; no repeated copy of
    the same example straddles train/val (Mark 5.3 validation-split fix)."""
    n_val = len(pairs) // 7
    return pairs[:len(pairs) - n_val], pairs[len(pairs) - n_val:]


def trim_at_end(ids):
    """Generated ids cut at the trained terminator (END itself excluded)."""
    try:
        return list(ids[:ids.index(END)])
    except ValueError:
        return list(ids)


def generate_answer(model, tok, question, max_new_tokens=64):
    """Greedy generation from the trained prompt, stopped at <END> (req 7).
    Returns (answer_text, terminated)."""
    ids = torch.tensor([tok.encode(prompt_text(question))], dtype=torch.long)
    assert len(ids[0]) <= CFG["block_size"], "prompt overflows the window"
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens,
                             temperature=1.0, top_k=1)
    new = out[0].tolist()[len(ids[0]):]
    return tok.decode(trim_at_end(new)).strip(), END in new


def answer_token_loss(model, x, y):
    """Mean CE over the trained (answer + '\\n' + END) tokens of a batch."""
    was = model.training
    model.eval()
    with torch.no_grad():
        logits = model(x)[0]
        per = F.cross_entropy(
            logits.reshape(-1, CFG["vocab_size"]), y.reshape(-1),
            ignore_index=-1, reduction="none").reshape(y.shape)
        mask = (y != -1).float()
        out = float((per * mask).sum() / mask.sum())
    if was:
        model.train()
    return out


def mean_val_loss(model, val_rows):
    """Token-mean CE over the val pairs' answer tokens (CE with ignore_index
    averages over non-masked positions only)."""
    was = model.training
    model.eval()
    with torch.no_grad():
        x, y = make_batch(val_rows)
        out = model(x, y)[1].item()
    if was:
        model.train()
    return out


def eval_rows(pairs, prefix):
    return [{"id": f"{prefix}_{i:03d}", "category": c, "question": q,
             "expected": a, "acceptable": [a]}
            for i, (c, q, a) in enumerate(pairs)]


def evaluate(model, tok, rows, step, eval_dir):
    """Greedy training-recall eval at one checkpoint: trained prompt, stop at
    <END>, strict checker; malformed or repetitive answers never count exact."""
    model.eval()
    results = []
    for r in rows:
        gen, terminated = generate_answer(model, tok, r["question"])
        v = check_answer(r, gen)
        rep = repetitive(gen)
        exact = v["exact"] and not rep
        results.append({
            "id": r["id"], "category": r["category"],
            "question": r["question"], "expected": r["expected"],
            "generated": gen, "correct": exact, "partial": v["partial"],
            "failure_type": "repetitive" if (rep and not v["exact"]) else v["failure"],
            "terminated": terminated, "repetitive": rep,
        })
    out = {
        "step": step, "greedy": True, "stop_at": "<END> 0x1E",
        "checker": "strict_mark5_1_1",
        "train": {
            "exact": sum(r["correct"] for r in results),
            "total": len(results),
            "repetitive": sum(r["repetitive"] for r in results),
            "non_terminated": sum(not r["terminated"] for r in results),
            "results": results,
        },
    }
    (eval_dir / f"eval_step_{step}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mark 5.4 Q/A alignment training")
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--save-interval", type=int, default=250)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    tok = BPETokenizer.load(str(TOKENIZER))

    train_pairs, val_pairs = split_unique(build_pairs())
    train_rows = [build_row(p_) for p_ in train_pairs]
    val_rows = [build_row(p_) for p_ in val_pairs]
    rows = eval_rows(train_pairs, "tr")
    print(f"train pairs {len(train_pairs)} | val pairs {len(val_pairs)} "
          f"(unique split, no copy straddles) | END byte 0x{END:02x}")

    model = create_model(**CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1,
                            betas=(0.9, 0.95))

    ckpt_dir, eval_dir = OUT / "checkpoints", OUT / "eval"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    hist = {"step": [], "train_loss": [], "answer_loss": [], "val_loss": [],
            "train_exact": []}
    it = itertools.cycle(range(len(train_rows)))
    stalled, last_exact, stop_reason = 0, -1, "completed"
    res = None

    for step in range(args.max_steps):
        model.train()
        x, y = make_batch([train_rows[next(it)] for _ in range(args.batch)])
        opt.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % args.save_interval == 0 or step + 1 == args.max_steps:
            al = answer_token_loss(model, x, y)
            vl = mean_val_loss(model, val_rows)
            hist["step"].append(step + 1)
            hist["train_loss"].append(round(loss.item(), 4))
            hist["answer_loss"].append(round(al, 4))
            hist["val_loss"].append(round(vl, 4))
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": CFG,
                "optimizer_state_dict": opt.state_dict(),
                "step": step + 1,
                "steps": hist["step"],
                "train_losses": hist["train_loss"],
                "val_losses": hist["val_loss"],
                "answer_losses": hist["answer_loss"],
                "note": "mark5_4 experiment checkpoint; no auto-promotion",
            }, ckpt_dir / f"step_{step + 1}.pt")
            res = evaluate(model, tok, rows, step + 1, eval_dir)
            exact = res["train"]["exact"]
            hist["train_exact"].append(exact)
            stalled = stalled + 1 if exact == last_exact else 0
            last_exact = exact
            print(f"step {step + 1:4d} train {loss.item():.4f} ans {al:.4f} "
                  f"val {vl:.4f} | recall {exact}/{res['train']['total']} "
                  f"rep {res['train']['repetitive']} "
                  f"no-end {res['train']['non_terminated']}", flush=True)
            if stalled >= 3 and exact < 0.9 * res["train"]["total"]:
                stop_reason = (f"plateau at {exact}/{res['train']['total']} "
                               f"for {stalled} evals")
                print(f"  stopping early: {stop_reason}", flush=True)
                break

    summary = {
        "seed": args.seed, "max_steps": args.max_steps,
        "stopped": stop_reason,
        "lr": 3e-4, "weight_decay": 0.1, "grad_clip": 1.0,
        "batch": args.batch, "end_byte": END,
        "train_pairs": len(train_pairs), "val_pairs": len(val_pairs),
        "history": hist,
        "final": res,
    }
    (OUT / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone ({stop_reason}). Final recall "
          f"{res['train']['exact']}/{res['train']['total']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
