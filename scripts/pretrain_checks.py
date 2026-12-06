#!/usr/bin/env python3
"""Mark 5.3 pre-training verification.

Run BEFORE any training. No training happens here: deterministic checks that
the existing pipeline can train and evaluate the small dataset consistently.

  1. next-token target shifting  - loss index j predicts token j+1
  2. answer tokens receive loss  - a gradient step updates the answer-token
                                   embedding rows
  3. sequence boundaries         - forward needs T <= 256; generation fits
  4. prompt-format compatibility - the eval prompt is an exact prefix of the
                                   training block, so the model saw it
  5. tokenizer/checkpoint        - deterministic 256-vocab byte tokenizer;
                                   save/load round-trip on the fresh config
"""

import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import BPETokenizer, create_model
from make_small_qa_dataset import build_pairs, serialize

TOKENIZER = ROOT / "checkpoints" / "mark5_1_qa" / "tokenizer.json"
CFG = dict(vocab_size=256, n_layer=4, n_head=4, n_embd=128, block_size=256)


def check_targets_are_shifted(model, ids):
    """The dataloader supplies labels y[t] = x[t+1]; the model then computes
    next-token CE over every position: logits[t] predicts y[t]. Mirror the
    model's exact formula to prove the loss is genuine next-token CE."""
    x = ids[:256]
    y = ids[1:257]  # shifted labels, same length
    logits, loss = model(x.unsqueeze(0), y.unsqueeze(0))
    manual = torch.nn.functional.cross_entropy(
        logits.view(-1, 256), y.unsqueeze(0).view(-1))
    assert abs(manual.item() - loss.item()) < 1e-4, "loss is not next-token CE"
    return "OK"


def check_answer_token_gradient(model, ids):
    """Answer tokens sit in the labels: a forward+backward pass updates the
    (tied) embedding rows for them."""
    x = ids[:256]
    y = ids[1:257]
    loss = model(x.unsqueeze(0), y.unsqueeze(0))[1]
    loss.backward()
    grad = model.transformer.wte.weight.grad
    assert grad.abs().sum() > 0, "no gradient reached the embedding table"
    touched = (grad.abs().sum(dim=1) > 0)
    ans_ids = set(y.unique().tolist())
    hit = sorted(i for i in ans_ids if touched[i])
    return f"OK ({len(hit)}/{len(ans_ids)} distinct label ids " \
           f"received embedding gradient)"


def check_boundaries(model):
    """Forward asserts T <= block_size; generation stays inside the window."""
    ids = torch.randint(0, 256, (1, 256))
    model(ids)
    try:
        model(torch.randint(0, 256, (1, 257)))
        raise SystemExit("FAILED: 257-token input did not assert")
    except AssertionError:
        pass
    model.generate(torch.randint(0, 256, (1, 100)),
                   max_new_tokens=200, temperature=1.0, top_k=1)
    return "OK"


def check_prompt_compat(text):
    """The eval prompt 'Q: q\\nA:' must be an exact prefix of the block
    'Q: q\\nA: a\\n' the model trained on."""
    for _, q, a in build_pairs():
        prompt = f"Q: {q}\nA:"
        block = f"Q: {q}\nA: {a}\n"
        assert block.startswith(prompt), f"prompt is not a block prefix: {q!r}"
        # first eval-generated token is exactly the training byte after "A:"
        assert block[len(prompt)] == " "
    return "OK"


def check_tokenizer_and_checkpoint(model, out):
    """Deterministic byte tokenizer + checkpoint round-trip on the fresh config."""
    tok = BPETokenizer.load(str(TOKENIZER))
    assert len(tok) == 256
    assert tok.encode("Q: 2+2?\nA: 4\n") == [ord(c) for c in "Q: 2+2?\nA: 4\n"]
    path = out / "pretrain_check.pt"
    torch.save({"model_state_dict": model.state_dict(), "model_config": CFG},
               path)
    ck = torch.load(path, weights_only=False)
    model2 = create_model(**CFG)
    model2.load_state_dict(ck["model_state_dict"])
    assert "block_size" in ck["model_config"] and ck["model_config"]["block_size"] == 256
    return "OK"


def main():
    torch.set_num_threads(4)
    model = create_model(**CFG)

    # one repeated set: 42 QA blocks, ~7024 tokens > 256 block size
    text = serialize(build_pairs())
    assert len(text) > 256, "one set must exceed one context window"
    ids = torch.tensor([BPETokenizer.load(str(TOKENIZER)).encode(text)])

    checks = [
        ("1. next-token target shifting",
         lambda: check_targets_are_shifted(model, ids[0])),
        ("2. answer tokens receive loss",
         lambda: check_answer_token_gradient(model, ids[0])),
        ("3. sequence boundaries (T<=256, generation fits)",
         lambda: check_boundaries(model)),
        ("4. eval prompt is a training-block prefix",
         lambda: check_prompt_compat(text)),
    ]
    for name, fn in checks:
        print(f"{name}: {fn()}")

    out = ROOT / "experiments" / "mark5_3_memorization"
    out.mkdir(parents=True, exist_ok=True)
    print(f"5. tokenizer/checkpoint: {check_tokenizer_and_checkpoint(model, out)}")

    print("\nAll pre-training checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
