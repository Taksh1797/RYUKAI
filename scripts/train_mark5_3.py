#!/usr/bin/env python3
"""Mark 5.3 controlled memorization experiment.

Trains a FRESH model (existing 4L/4H/128/256 architecture, existing byte
tokenizer) from scratch on data/qa_small/qa_small.txt only. No prior
checkpoint is used as a training source. Every step checkpoint and every
per-checkpoint eval result are preserved under
experiments/mark5_3_memorization/; there is no best-model promotion.

Per-checkpoint evaluation is greedy (temperature 1.0, top_k 1) under two
prompt formats:
  clean   - the isolated eval prompt 'Q: q\\nA:'
  context - up to ctx real chars of preceding training text plus the block
            prefix, i.e. a genuine slice of the text the model trained on

Answers are checked with the strict checker (eval_model.check_answer).
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_model import check_answer
from src import BPETokenizer, create_dataloader, create_model

CFG = dict(vocab_size=256, n_layer=4, n_head=4, n_embd=128, block_size=256)
TOKENIZER = ROOT / "checkpoints" / "mark5_1_qa" / "tokenizer.json"
DATA = ROOT / "data" / "qa_small"
OUT = ROOT / "experiments" / "mark5_3_memorization"

_ANS_RE = re.compile(r"A: ")
ANS_LEN = 40  # longest dataset answer is 32 chars; boundary tokens are harmless


def clean_prompt(row: dict) -> str:
    return f"Q: {row['question']}\nA:"


def build_context_prompts(text: str, rows: list, ctx: int = 192) -> dict:
    """Training-compatible prompts: up to `ctx` real chars of preceding
    training text plus the block prefix 'Q: q\\nA:'. Each prompt is a genuine
    slice of `text` and fits the 256-token window."""
    prompts = {}
    for r in rows:
        block = f"Q: {r['question']}\nA: {r.get('expected', '')}\n"
        off = text.find(block)
        assert off >= 0, f"block for {r['id']} not found in training text"
        while off == 0:  # first occurrence has no preceding context; use a later one
            off = text.find(block, off + 1)
            assert off >= 0, f"no second occurrence for {r['id']}"
        prefix = f"Q: {r['question']}\nA:"
        prompts[r["id"]] = text[max(0, off - ctx): off + len(prefix)]
    return prompts


def generate_from_prompt(model, tok, prompt: str, max_new_tokens: int = 50) -> str:
    """Greedy generation from an arbitrary prompt; returns the text after the
    last 'A:' (prompt always ends with 'A:')."""
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    assert len(ids[0]) <= CFG["block_size"], f"prompt {len(ids[0])} tokens overflows"
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens,
                             temperature=1.0, top_k=1)
    gen = tok.decode(out[0].tolist())
    return gen.split("A:")[-1].strip() if "A:" in gen else ""


def repetitive(text: str) -> bool:
    """Persistent generation loop: one word (>=2 chars) repeated 5x or a
    2-word phrase repeated 3x in a ~50-token answer."""
    words = text.split()
    if len(words) < 5:
        return False
    counts = Counter(w for w in words if len(w) >= 2)
    if counts and counts.most_common(1)[0][1] >= 5:
        return True
    return any(len(words[i]) >= 2 and words[i] == words[i + 2]
               and words[i + 1] == words[i + 3]
               for i in range(len(words) - 3))


def answer_token_loss(model, x: torch.Tensor, y: torch.Tensor) -> float:
    """Mean CE over positions whose label is an answer token. y[t] = x[t+1];
    when 'A: ' ends at char e of the x window, label indices e-1..e-1+ANS_LEN
    are the answer's tokens."""
    model.eval()
    with torch.no_grad():
        logits = model(x)[0]
        per = F.cross_entropy(
            logits.reshape(-1, CFG["vocab_size"]), y.reshape(-1),
            reduction="none").reshape(x.shape)
    mask = torch.zeros_like(per)
    for b in range(x.shape[0]):
        text = "".join(chr(t) for t in x[b].tolist())
        for m in _ANS_RE.finditer(text):
            s = m.end() - 1
            e = min(s + ANS_LEN, x.shape[1])
            mask[b, s:e] = 1.0
    if mask.sum() == 0:
        return float(per.mean())
    return float((per * mask).sum() / mask.sum())


def mean_val_loss(model, loader) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            _, loss = model(batch["input_ids"], batch["labels"])
            tot += loss.item() * batch["input_ids"].shape[0]
            n += 1
    model.train()
    return tot / max(n, 1)


def evaluate(model, tok, rows, text, ctx, step, eval_dir) -> dict:
    """Greedy eval at one checkpoint, clean and context prompts, strict check."""
    model.eval()
    modes = {"clean": {r["id"]: clean_prompt(r) for r in rows},
             "context": build_context_prompts(text, rows, ctx=ctx)}
    out = {"step": step, "greedy": True, "checker": "strict_mark5_1_1"}
    for mode, prompts in modes.items():
        results = []
        for r in rows:
            gen = generate_from_prompt(model, tok, prompts[r["id"]])
            v = check_answer(r, gen)
            results.append({
                "id": r["id"], "category": r.get("category", "?"),
                "question": r["question"], "expected": r["expected"],
                "generated": gen, "correct": v["exact"], "partial": v["partial"],
                "failure_type": v["failure"], "repetitive": repetitive(gen),
            })
        out[mode] = {"exact": sum(r["correct"] for r in results),
                     "total": len(results), "results": results}
    path = eval_dir / f"eval_step_{step}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mark 5.3 memorization training")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--save-interval", type=int, default=200)
    p.add_argument("--ctx", type=int, default=192,
                   help="chars of preceding training text in context prompts")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    tok = BPETokenizer.load(str(TOKENIZER))
    text = DATA.joinpath("qa_small.txt").read_text(encoding="ascii")
    rows = json.loads(DATA.joinpath("eval_small.json").read_text())["questions"]

    # byte tokenizer: token == char, so the 90/10 token split is a char split
    ids = tok.encode(text)
    cut = int(0.9 * len(ids))
    train_loader = create_dataloader(ids[:cut], context_length=256,
                                     stride=128, batch_size=4, shuffle=True)
    val_loader = create_dataloader(ids[cut:], context_length=256,
                                   stride=128, batch_size=4, shuffle=False)

    model = create_model(**CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1,
                            betas=(0.9, 0.95))

    ckpt_dir, eval_dir = OUT / "checkpoints", OUT / "eval"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    hist = {"step": [], "train_loss": [], "answer_loss": [], "val_loss": []}
    loader_iter = iter(train_loader)

    model.train()
    for step in range(args.max_steps):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            batch = next(loader_iter)
        opt.zero_grad()
        xb, yb = batch["input_ids"], batch["labels"]
        _, loss = model(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        is_save = (step + 1) % args.save_interval == 0 or step + 1 == args.max_steps
        if step % 100 == 0 or is_save:
            al = answer_token_loss(model, xb, yb) if is_save else None
            vl = mean_val_loss(model, val_loader) if is_save else None
            if is_save:
                hist["step"].append(step + 1)
                hist["train_loss"].append(round(loss.item(), 4))
                hist["answer_loss"].append(round(al, 4))
                hist["val_loss"].append(round(vl, 4))
            print(f"step {step + 1:4d} train {loss.item():.4f}"
                  + (f" ans {al:.4f} val {vl:.4f}" if is_save else ""), flush=True)
        if is_save:
            path = ckpt_dir / f"step_{step + 1}.pt"
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": CFG,
                "optimizer_state_dict": opt.state_dict(),
                "step": step + 1,
                "steps": hist["step"],
                "train_losses": hist["train_loss"],
                "val_losses": hist["val_loss"],
                "answer_losses": hist["answer_loss"],
                "best_val_loss": vl,
                "note": "mark5_3 experiment checkpoint; no auto-promotion",
            }, path)
            print(f"  saved {path.relative_to(ROOT)}; evaluating...", flush=True)
            res = evaluate(model, tok, rows, text, args.ctx, step + 1, eval_dir)
            print(f"  clean   exact {res['clean']['exact']}/{res['clean']['total']}"
                  f" | context exact {res['context']['exact']}/{res['context']['total']}",
                  flush=True)

    summary = {
        "seed": args.seed, "max_steps": args.max_steps,
        "lr": 3e-4, "weight_decay": 0.1, "grad_clip": 1.0,
        "train_windows": len(train_loader.dataset), "val_windows": len(val_loader.dataset),
        "history": hist,
        "final": evaluate(model, tok, rows, text, args.ctx, args.max_steps, eval_dir),
    }
    (OUT / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone. Final clean exact "
          f"{summary['final']['clean']['exact']}/{summary['final']['clean']['total']}, "
          f"context exact {summary['final']['context']['exact']}/{summary['final']['context']['total']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
