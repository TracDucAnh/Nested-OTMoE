"""Fast zero-shot scoring = the reference full-vocabulary scoring (same scores, fewer forwards / logits)."""

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def reference_scores(model, tok, items, max_length=2048):
    """The previous implementation: one row per (prompt, choice), logits at every position."""
    out = []
    for it in items:
        p_ids = tok(it["prompt"], add_special_tokens=False)["input_ids"]
        row = []
        for c in it["choices"]:
            c_ids = tok(it["prompt"] + c, add_special_tokens=False)["input_ids"][len(p_ids):]
            ids = (p_ids + c_ids)[-max_length:]
            ctx = max(1, len(ids) - len(c_ids))
            x = torch.tensor([ids])
            lp = F.log_softmax(model(input_ids=x).logits[0, :-1].float(), -1)
            tl = lp.gather(-1, x[0, 1:, None]).squeeze(-1)
            row.append(float(tl[ctx - 1:len(ids) - 1].mean()))
        out.append(row)
    return out


def test_fast_scoring_matches_reference(tiny):
    from otmoe.zeroshot import score_items

    tok = AutoTokenizer.from_pretrained(tiny["model"])
    model = AutoModelForCausalLM.from_pretrained(tiny["model"], torch_dtype=torch.float32).eval()
    letters = ["A", "B", "C", "D"]            # one token each with this tokenizer (like " A".." D" with real BPEs)
    p0 = tok("x Answer:", add_special_tokens=False)["input_ids"]
    assert all(len(tok("x Answer:" + c, add_special_tokens=False)["input_ids"]) == len(p0) + 1 for c in letters)
    items = []
    for i in range(7):   # MMLU-like (single-token choices) and XCOPA-like (multi-token choices), varied lengths
        items.append({"prompt": "question " * (3 + 2 * i) + "Answer:", "choices": letters, "label": i % 4})
        items.append({"prompt": "the premise " * (1 + i), "choices": [" so it rained hard", " then sun"],
                      "label": i % 2})
    ref = reference_scores(model, tok, items)
    rows = []                                  # rows actually forwarded: 1 per MMLU-like item, 2 per XCOPA-like item
    hook = model.register_forward_pre_hook(lambda mod, args, kw: rows.append(kw["input_ids"].shape[0]),
                                           with_kwargs=True)
    score_items(model, tok, items, "cpu", batch_size=64)
    hook.remove()
    assert sum(rows) == 7 * 1 + 7 * 2
    for bs, tokens in ((1, None), (4, None), (64, 40)):
        preds, scores = score_items(model, tok, items, "cpu", batch_size=bs, max_batch_tokens=tokens,
                                    return_scores=True)
        np.testing.assert_allclose(np.array([x for r in scores for x in r]), np.array([x for r in ref for x in r]),
                                   rtol=1e-4, atol=1e-4)
        assert preds == [int(np.argmax(r)) for r in ref]
    # truncation from the left (long prompts) is preserved
    ref_t = reference_scores(model, tok, items, max_length=12)
    _, sc_t = score_items(model, tok, items, "cpu", batch_size=8, max_length=12, return_scores=True)
    np.testing.assert_allclose(np.array([x for r in sc_t for x in r]), np.array([x for r in ref_t for x in r]),
                               rtol=1e-4, atol=1e-4)
