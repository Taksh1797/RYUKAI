#!/usr/bin/env python3
"""Mark 5.2 read-only training-signal audit for the mark5_1_qa candidate.

No training. Runs controlled generation on existing checkpoints only and
writes two NEW json files (never overwrites prior evidence):
  eval_mark5_2_recall.json   - 100 training-split recall examples + signal probe
  eval_mark5_2_greedy.json   - greedy decoding on original 35 + held-out 39
"""

import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_model import generate_answer, check_answer, load_questions
from make_qa_dataset import _build_pairs
from src import BPETokenizer, create_model

CAND_CHECKPOINT = ROOT / "checkpoints" / "mark5_1_qa" / "final_step_4000.pt"
CAND_TOKENIZER = ROOT / "checkpoints" / "mark5_1_qa" / "tokenizer.json"
DATASET = ROOT / "data" / "qa_train" / "qa_train.txt"

# 100 recall examples: 50 arithmetic + spread across the other 6 categories
TARGETS = {"arithmetic": 50, "facts": 10, "science": 8, "programming": 8,
           "instruction": 8, "conversation": 8, "unknown": 8}


def load_candidate(device="cpu"):
    checkpoint = torch.load(CAND_CHECKPOINT, map_location=device, weights_only=False)
    cfg = checkpoint["model_config"]
    model = create_model(vocab_size=cfg["vocab_size"], n_layer=cfg["n_layer"],
                         n_head=cfg["n_head"], n_embd=cfg["n_embd"],
                         block_size=cfg["block_size"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    tokenizer = BPETokenizer.load(str(CAND_TOKENIZER))
    return model, tokenizer


def pick_recall_examples():
    """Deterministic 100 pairs, each verified inside the training split."""
    full_text = DATASET.read_text(encoding="utf-8")
    # train.py splits by token index: int(0.9 * len(tokens)); for this
    # all-ASCII dataset token index == char index, so the char split holds.
    assert full_text.encode("utf-8") == full_text.encode("ascii")
    split_char = int(0.9 * len(full_text))

    triples = _build_pairs()
    # cumulative char offsets, mirroring build_dataset() serialization
    by_cat: dict[str, list[tuple[int, str, str]]] = {}
    pos = 0
    for cat, q, a in triples:
        block = f"Q: {q}\nA: {a}\n"
        by_cat.setdefault(cat, []).append((pos, q, a))
        pos += len(block)
    assert pos == len(full_text), f"reconstructed {pos} != dataset {len(full_text)} bytes"

    picks: list[dict] = []
    for cat, target in TARGETS.items():
        in_split = [(p, q, a) for p, q, a in by_cat[cat]
                    if p + len(f"Q: {q}\nA: {a}\n") <= split_char]
        assert len(in_split) >= target, f"{cat}: only {len(in_split)} pairs in train split"
        idxs = [round(i * len(in_split) / target) for i in range(target)]
        for i in sorted(set(idxs)):
            p, q, a = in_split[i]
            block = f"Q: {q}\nA: {a}\n"
            assert full_text[p:p + len(block)] == block, f"pair at {p} corrupted"
            picks.append({"category": cat, "question": q, "expected": a,
                          "acceptable": [a], "train_split_offset": p})
    return picks, full_text


def signal_probe(model, tokenizer, train_text, n_windows=4, block=256):
    """Per-token CE at answer vs question positions inside training windows.

    loss index j predicts char j+1; a char is an 'answer char' if it falls
    inside an 'A: <text>' span of the window text."""
    toks = torch.tensor([tokenizer.encode(train_text[:block * n_windows])])
    losses_report = []
    with torch.no_grad():
        for w in range(n_windows):
            s = w * block
            ids = toks[0, s:s + block]
            logits, _ = model(ids.unsqueeze(0))
            per_tok = F.cross_entropy(
                logits[0, :-1].reshape(-1, logits.size(-1)), ids[1:], reduction="none")
            n_pos = block - 1
            win_text = train_text[s:s + n_pos]
            is_ans = [False] * n_pos
            for m in re.finditer(r"A: ", win_text):
                end = win_text.find("\n", m.end())
                end = len(win_text) if end < 0 else end
                for j in range(m.end(), end):
                    if j < n_pos:
                        is_ans[j] = True
            ans_loss = per_tok[[j - 1 for j in range(1, n_pos) if is_ans[j]]]
            q_loss = per_tok[[j - 1 for j in range(1, n_pos) if not is_ans[j]]]
            losses_report.append({
                "window": w,
                "answer_token_loss": round(float(ans_loss.mean()), 4) if len(ans_loss) else None,
                "answer_tokens": int(len(ans_loss)),
                "other_token_loss": round(float(q_loss.mean()), 4) if len(q_loss) else None,
            })
    return losses_report


def gen_batch(model, tokenizer, rows, mode, device):
    if mode == "greedy":
        kwargs = dict(temperature=1.0, top_k=1)
    else:
        kwargs = dict(temperature=0.7, top_k=50)
    out = []
    for r in rows:
        answer = generate_answer(model, tokenizer, r["question"],
                                 max_new_tokens=50, device=device, **kwargs)
        v = check_answer(r, answer)
        out.append({**{k: r[k] for k in ("category", "question", "expected")},
                    "generated": answer, "exact": v["exact"],
                    "partial": v["partial"], "failure": v["failure"]})
    return out


def summarize(rows):
    cats = {}
    for r in rows:
        c = cats.setdefault(r["category"], {"total": 0, "exact": 0, "partial": 0})
        c["total"] += 1
        c["exact"] += int(r["exact"])
        c["partial"] += int(r["partial"])
    return cats


def main():
    torch.set_num_threads(4)
    device = "cpu"
    model, tokenizer = load_candidate(device)
    print(f"Loaded candidate: {len(tokenizer)} vocab, {model.get_num_params():,} params")

    picks, _ = pick_recall_examples()
    print(f"Recall set: {len(picks)} training-split examples")

    recall_sampling = gen_batch(model, tokenizer, picks, "sampling", device)
    recall_greedy = gen_batch(model, tokenizer, picks, "greedy", device)
    print(f"Recall (sampling 0.7/top50): "
          f"{sum(r['exact'] for r in recall_sampling)}/{len(recall_sampling)} exact")
    print(f"Recall (greedy): "
          f"{sum(r['exact'] for r in recall_greedy)}/{len(recall_greedy)} exact")

    original = load_questions(str(ROOT / "eval_questions.json"))
    heldout = load_questions(str(ROOT / "eval_heldout.json"))
    orig_greedy = gen_batch(model, tokenizer, original, "greedy", device)
    held_greedy = gen_batch(model, tokenizer, heldout, "greedy", device)
    print(f"Held-out (greedy): {sum(r['exact'] for r in held_greedy)}/{len(held_greedy)} exact")
    print(f"Original 35 (greedy): {sum(r['exact'] for r in orig_greedy)}/{len(orig_greedy)} exact")

    text = DATASET.read_text(encoding="utf-8")
    probe = signal_probe(model, tokenizer, text)

    recall_out = {
        "mode_note": "sampling = temp 0.7 top_k 50 (matches Mark 5.1 eval); greedy = temp 1.0 top_k 1",
        "training_split_recall": {
            "total": len(picks),
            "sampling": {"exact": sum(r["exact"] for r in recall_sampling),
                         "partial": sum(r["partial"] for r in recall_sampling),
                         "by_category": summarize(recall_sampling)},
            "greedy": {"exact": sum(r["exact"] for r in recall_greedy),
                       "partial": sum(r["partial"] for r in recall_greedy),
                       "by_category": summarize(recall_greedy)},
            "rows_sampling": recall_sampling,
            "rows_greedy": recall_greedy,
        },
        "signal_probe": probe,
    }
    greedy_out = {
        "decode": "greedy (temp 1.0, top_k 1)",
        "heldout": {"exact": sum(r["exact"] for r in held_greedy),
                    "partial": sum(r["partial"] for r in held_greedy),
                    "by_category": summarize(held_greedy),
                    "rows": held_greedy},
        "original35": {"exact": sum(r["exact"] for r in orig_greedy),
                       "partial": sum(r["partial"] for r in orig_greedy),
                       "by_category": summarize(orig_greedy),
                       "rows": orig_greedy},
    }
    (ROOT / "eval_mark5_2_recall.json").write_text(json.dumps(recall_out, indent=2))
    (ROOT / "eval_mark5_2_greedy.json").write_text(json.dumps(greedy_out, indent=2))
    print("Wrote eval_mark5_2_recall.json and eval_mark5_2_greedy.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
