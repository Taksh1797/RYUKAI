"""Mark 5.4 tests: Q/A objective alignment.

Each QA example is an independent sequence 'Q: q\nA: a\n<END>'; prompt and
padding labels are -1 so only answer + terminator tokens carry loss;
inference uses the exact trained prompt 'Q: q\nA: ' and stops at <END>.
"""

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
from train_mark5_4 import CFG, END, PAD, build_row, make_batch, prompt_text, split_unique, trim_at_end

TOKENIZER = ROOT / "checkpoints" / "mark5_1_qa" / "tokenizer.json"


def test_inference_prompt_is_training_prefix():
    # the prompt fed at inference must be an exact prefix of the trained row
    for pair in build_pairs():
        _, q, a = pair
        p = prompt_text(q)
        x, y = build_row(pair)
        seq = "".join(chr(t) for t in x)
        assert seq.startswith(p[:-1]), f"row does not start with the inference prompt: {q!r}"
        # first trained target is the first answer char, right after 'A: '
        assert y[:len(p) - 1].tolist() == [-1] * (len(p) - 1)
        assert y[len(p) - 1] == ord(a[0])
        assert len(p) + 2 <= CFG["block_size"]


def test_prompt_tokens_masked_answer_tokens_trained():
    _, q, a = build_pairs()[0]
    p = prompt_text(q)
    x, y = build_row(("x", q, a))
    trained = [ord(c) for c in a + "\n" + chr(END)]
    assert y[len(p) - 1:].tolist() == trained, "loss must run exactly over answer + \\n + END"
    assert len(x) == len(y)
    assert END not in [ord(c) for c in p + a], "terminator byte must be unused in the data"


def test_answer_tokens_receive_gradient():
    model = create_model(**CFG)
    model.train()
    pair = build_pairs()[0]
    x, y = make_batch([build_row(pair)])
    loss = model(x, y)[1]
    assert loss.item() > 0
    loss.backward()
    grad = model.transformer.wte.weight.grad
    assert grad.abs().sum() > 0, "no gradient reached the embedding table"
    trained = [ord(c) for c in pair[2] + "\n" + chr(END)]
    hit = [i for i in trained if grad.abs().sum(dim=1)[i] > 0]
    assert len(hit) > 0, "answer-token embedding rows got no gradient"


def test_padding_does_not_contribute_to_loss():
    model = create_model(**CFG)
    model.eval()
    rows = [build_row(p) for p in build_pairs()[:4]]
    assert len({len(x) for x, _ in rows}) > 1, "need ragged rows to exercise padding"
    x, y = make_batch(rows)
    for i, (xi, _) in enumerate(rows):
        if len(xi) < x.shape[1]:
            assert y[i, len(xi):].eq(-1).all(), "padding labels must be -1"
            assert x[i, len(xi):].eq(PAD).all()
    with torch.no_grad():
        logits, loss = model(x, y)
    manual = F.cross_entropy(logits.view(-1, CFG["vocab_size"]), y.view(-1), ignore_index=-1)
    assert abs(loss.item() - manual.item()) < 1e-5, "padded positions leaked into the loss"


def test_one_qa_cannot_contaminate_another_row():
    pairs = build_pairs()
    x, y = make_batch([build_row(p) for p in pairs])
    tok = BPETokenizer.load(str(TOKENIZER))
    for i, (_, q, a) in enumerate(pairs):
        text = tok.decode(x[i].tolist())
        assert f"Q: {q}\nA: {a}" in text, "own question+answer must be present"
        assert text.count("Q: ") == 1 and text.count("A: ") == 1, "no foreign block in the row"
        for j, (_, q2, _) in enumerate(pairs):
            if j != i:
                assert f"Q: {q2}" not in text, "another example's question leaked into this row"


def test_trim_at_end_stops_generation():
    assert trim_at_end([7, 8, END, 9]) == [7, 8]
    assert trim_at_end([7, 8]) == [7, 8]  # END never emitted: keep all
    assert trim_at_end([END]) == []


def test_malformed_or_repetitive_never_counts_exact():
    row = {"question": "What is the capital of France?", "expected": "Paris", "acceptable": ["Paris"]}
    assert check_answer(row, "Paris")["exact"], "correct answer must count"
    assert not check_answer(row, "Paris Paris Paris Paris Paris")["exact"]
    assert repetitive("Paris Paris Paris Paris Paris"), "loop must be flagged"
    assert not check_answer(row, "")["exact"]
    assert not check_answer(row, "What is the capital of France?")["exact"], "question echo must not count"


def test_split_unique_before_repetition():
    train, val = split_unique(build_pairs())
    assert len(train) + len(val) == 42
    qs = {p[1] for p in train}
    qv = {p[1] for p in val}
    assert not qs & qv, "repeated copies of the same example must not straddle the split"


def test_tokenizer_and_checkpoint_compat():
    import tempfile
    tok = BPETokenizer.load(str(TOKENIZER))
    assert len(tok) == 256
    model = create_model(**CFG)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ckpt.pt"
        torch.save({"model_state_dict": model.state_dict(), "model_config": CFG}, path)
        ck = torch.load(path, weights_only=False)
        m2 = create_model(**CFG)
        m2.load_state_dict(ck["model_state_dict"])
        assert m2.transformer.wte.weight.shape[0] == CFG["vocab_size"]
