"""Stage-2 retrieval protocol v2: mean pooling without the first token + per-language centring.

v1 (plain mean pooling + raw cosine) was degenerate on Granite: the first position carries a massive activation
(norm ~4000 vs ~5), so every mean-pooled sentence pointed the same way (modal_runs/diag_represent.py)."""

import json
import os

import torch

from otmoe.config import REPRESENT_PROTOCOL
from otmoe.modeling.loading import load_model, load_tokenizer
from otmoe.modeling.moe import get_decoder_layers
from otmoe.pipeline import Job, represent_outdated, stale_jobs
from otmoe.represent import POOLINGS, encode, retrieval_units

TEXTS = ["the cat sleeps on the mat", "a dog runs in the park today", "we eat rice and fish",
         "she reads a long book at night", "rain falls on the old roof", "he plays music with friends"]


def _model(clean):
    tok = load_tokenizer(clean["granite"], padding_side="right")
    lm = load_model(clean["granite"], "float32", device=torch.device("cpu")).eval()
    return tok, lm


def _mean_cos(x):
    x = torch.nn.functional.normalize(x, dim=-1)
    s = x @ x.T
    return ((s.sum() - s.diag().sum()) / (len(s) * (len(s) - 1))).item()


def test_skip_first_pooling_ignores_a_massive_first_token(clean):
    tok, lm = _model(clean)
    layers = get_decoder_layers(lm)
    k = len(layers) - 2                      # hidden_states[k + 1] = output of block k (before the final norm)
    assert k >= 0
    clean_emb, _ = encode(lm, tok, TEXTS, torch.device("cpu"))
    sink = torch.zeros(lm.config.hidden_size)
    sink[:3] = 4000.0                         # a fixed outlier direction, as in the real model

    def add_sink(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h.clone()
        h[:, 0] += sink
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    handle = layers[k].register_forward_hook(add_sink)
    try:
        emb, _ = encode(lm, tok, TEXTS, torch.device("cpu"))
    finally:
        handle.remove()
    assert set(emb) == set(POOLINGS)
    # v1 pooling collapses onto the outlier; v2 pooling is exactly the sink-free embedding
    assert _mean_cos(emb["mean"][k + 1]) > 0.99
    assert torch.allclose(emb["skip_first"][k + 1], clean_emb["skip_first"][k + 1], atol=1e-4)
    assert _mean_cos(emb["skip_first"][k + 1]) < 0.99


def test_one_token_text_keeps_its_token(clean):
    tok, lm = _model(clean)
    one = [t for t in ["a", "the", "x", "I"] if len(tok(t, add_special_tokens=False)["input_ids"]) == 1][:1]
    assert one, "no single-token word in the tiny vocabulary"
    emb, _ = encode(lm, tok, one + TEXTS[:2], torch.device("cpu"))
    assert torch.allclose(emb["skip_first"][:, 0], emb["mean"][:, 0])
    assert torch.isfinite(emb["skip_first"]).all()


def test_centring_removes_a_common_offset():
    g = torch.Generator().manual_seed(0)
    n, d = 200, 32
    signal = torch.randn(n, d, generator=g)
    offset_x, offset_en = 50 * torch.randn(d, generator=g), 50 * torch.randn(d, generator=g)
    x = signal + offset_x
    en = signal + 0.1 * torch.randn(n, d, generator=g) + offset_en
    raw = retrieval_units(x, en, centered=False)
    cen = retrieval_units(x, en, centered=True)
    acc = lambda u: (sum(u["x2en"]) + sum(u["en2x"])) / (2 * n)  # noqa: E731
    assert acc(raw) < 0.5 < 0.95 < acc(cen)


def test_represent_results_of_another_protocol_are_stale(tmp_path):
    out = tmp_path / "represent" / "afp" / "s42"
    out.mkdir(parents=True)
    job = Job("represent/afp/s42", "represent", str(out), [], lambda: ["true"])
    (out / "DONE.json").write_text(json.dumps({"ok": True}))
    (out / "results.json").write_text(json.dumps({"retrieval": {}}))           # v1 file: no protocol field
    assert "retrieval protocol" in represent_outdated(job)
    assert "represent/afp/s42" in stale_jobs({job.id: job})
    (out / "results.json").write_text(json.dumps({"retrieval_protocol": REPRESENT_PROTOCOL, "retrieval": {}}))
    assert represent_outdated(job) is None
    assert stale_jobs({job.id: job}) == {}
    os.remove(out / "DONE.json")                                               # unfinished: nothing to re-run
    assert represent_outdated(job) is None
