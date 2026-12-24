"""The contrastive / HiddenOT arms stop the English forward at the block their loss uses: the loss and the
gradients must equal those of the former implementation (one full forward over [English; target]), with less
compute (counted as token x block passes)."""

import argparse
import contextlib

import pytest
import torch
import torch.nn.functional as F

from otmoe.align.data import ENGLISH
from otmoe.align.objectives import add_common_align_args, build_align_objective
from otmoe.config import parse_args_with_config
from otmoe.modeling.loading import load_model, load_tokenizer
from otmoe.modeling.lora import attach_lora
from otmoe.modeling.moe import default_middle_band, get_decoder, get_decoder_layers, get_lm_head, \
    get_router_gates, infer_moe_info
from otmoe.training.objective import TrainContext
from otmoe.training.trainer import add_trainer_args
from otmoe.utils.common import parse_layers
from otmoe.utils.dist import setup_distributed
from otmoe.utils.memory import enable_gradient_checkpointing


def _objective(clean, method, tmp_path, checkpointing=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default=method)
    add_trainer_args(parser)
    add_common_align_args(parser)
    args = parse_args_with_config(parser, ["--config", clean["align_cfg"], "--method", method,
                                           "--model_name_or_path", clean["granite"], "--align_set", clean["align_set"],
                                           "--output_dir", str(tmp_path)], ignore_unknown_keys=True)
    torch.manual_seed(0)
    info = setup_distributed("cpu")
    tok = load_tokenizer(args.model_name_or_path, padding_side="right")
    base = load_model(args.model_name_or_path, "float32", device=info.device)
    moe = infer_moe_info(base)
    layers = parse_layers(args.layers, moe.num_layers) or default_middle_band(moe.num_layers)
    model = attach_lora(base, args, layers, None)
    for n, p in model.named_parameters():      # LoRA B starts at zero: give every adapter a non-trivial value
        if p.requires_grad:
            p.data.normal_(0, 0.05)
    if checkpointing:
        assert enable_gradient_checkpointing(model)
    model.train()
    ctx = TrainContext(args=args, model=model, tokenizer=tok, decoder=get_decoder(model), lm_head=get_lm_head(model),
                       gates=get_router_gates(model), moe=moe, lora_layers=layers, dist=info,
                       output_dir=str(tmp_path), cache_path=lambda *_: None)
    obj = build_align_objective(method)
    obj.setup(ctx)
    items = [(obj.records[ri], t) for ri, t in obj.items[:6]]
    return obj, items


def _old_contrastive(obj, items):
    """The former implementation: one full forward over [English; target]."""
    en, xs = [rec[ENGLISH] for rec, _ in items], [rec[t] for rec, t in items]
    n = len(items)
    ids, mask = obj.encode(en + xs)
    out, tap = obj.forward(ids, mask, obj.moe_layers, hidden_states=True)
    pooled = obj.mean_pool(out.hidden_states[obj.layer + 1], mask)
    loss = obj.info_nce(pooled[:n], pooled[n:], en, xs, obj.temperature)
    tmask = mask.clone()
    tmask[:n] = 0
    return loss, obj.lb_loss(tap, tmask)


def _old_hidden_ot_english(obj, en_ids, en_mask):
    with obj.reference():
        ref = obj.forward(en_ids, en_mask, hidden_states=True)[0].hidden_states[obj.layer + 1].float()
    return ref, obj.forward(en_ids, en_mask, hidden_states=True)[0].hidden_states[obj.layer + 1].float()


@contextlib.contextmanager
def _count_block_tokens(obj):
    """Sum over decoder-block calls of the number of (padded) tokens processed."""
    box = [0]
    hs = [b.register_forward_pre_hook(lambda m, a, kw: box.__setitem__(0, box[0] + (a[0] if a else kw["hidden_states"]).shape[:2].numel()),
                                      with_kwargs=True)
          for b in get_decoder_layers(obj.ctx.model)]
    try:
        yield box
    finally:
        for h in hs:
            h.remove()


def _loss_and_grads(obj, fn):
    for p in obj.params:
        p.grad = None
    loss = fn()
    loss.backward()
    return loss.detach(), [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in obj.params]


def _assert_same(a, b):
    (la, ga), (lb, gb) = a, b
    assert torch.allclose(la, lb, rtol=1e-5, atol=1e-6), (la, lb)
    for x, y in zip(ga, gb):
        assert torch.allclose(x, y, rtol=1e-4, atol=1e-6), (x - y).abs().max()


@pytest.mark.parametrize("method", ["afp"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_contrastive_early_stop_is_exact_and_cheaper(clean, tmp_path, method, checkpointing):
    obj, items = _objective(clean, method, tmp_path, checkpointing)
    obj.setup_queue(0)                        # in-batch negatives only, as the former implementation

    def combine(pair):
        loss, lb = pair
        return loss + 0.1 * lb

    with _count_block_tokens(obj) as old_work:
        old = _loss_and_grads(obj, lambda: combine(_old_contrastive(obj, items)))
    with _count_block_tokens(obj) as new_work:
        new = _loss_and_grads(obj, lambda: combine(obj.contrastive(items)))
    _assert_same(old, new)
    assert new_work[0] < old_work[0]
    _assert_same(_loss_and_grads(obj, lambda: obj.loss(items)[0]), _loss_and_grads(obj, lambda: obj.loss(items)[0]))


def test_hidden_ot_early_stop_is_exact(clean, tmp_path):
    obj, items = _objective(clean, "hidden_ot", tmp_path)
    en_ids, en_mask = obj.encode([rec[ENGLISH] for rec, _ in items])
    old_ref, old_h = _old_hidden_ot_english(obj, en_ids, en_mask)
    with obj.reference():
        new_ref = obj.hidden_at(en_ids, en_mask, obj.layer).float()
    new_h = obj.hidden_at(en_ids, en_mask, obj.layer).float()
    assert torch.allclose(old_ref, new_ref, atol=1e-6) and torch.allclose(old_h, new_h, atol=1e-6)
    # gradient through the truncated forward == through the full one
    w = torch.randn_like(old_h)
    old = _loss_and_grads(obj, lambda: (_old_hidden_ot_english(obj, en_ids, en_mask)[1] * w).sum())
    new = _loss_and_grads(obj, lambda: (obj.hidden_at(en_ids, en_mask, obj.layer).float() * w).sum())
    _assert_same(old, new)


def test_hidden_at_matches_hidden_states_at_every_block(clean, tmp_path):
    obj, items = _objective(clean, "afp", tmp_path)
    ids, mask = obj.encode([rec[t] for rec, t in items])
    with torch.no_grad():
        full = obj.forward(ids, mask, hidden_states=True)[0].hidden_states
        for layer in range(obj.ctx.moe.num_layers):
            got = obj.hidden_at(ids, mask, layer)
            m = mask.bool()
            assert torch.allclose(got[m], full[layer + 1][m], atol=1e-5), layer
