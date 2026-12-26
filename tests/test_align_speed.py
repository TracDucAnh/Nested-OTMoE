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
    pooled = obj.pool(out.hidden_states[obj.layer + 1], mask)
    loss = obj.info_nce(pooled[:n], pooled[n:], en, xs, obj.temperature)
    tmask = mask.clone()
    tmask[:n] = 0
    return loss, obj.lb_loss(tap, tmask)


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


def _released_hidden_ot_loss(obj, items):
    """Dinh et al. (2026), released optimal_transport/Llama3-8B-OT-eng-reg.py, `compute_total_loss` with uniform
    pooling (attention weights cancel under the per-token L2 normalisation) -- functions copied verbatim."""
    import math

    import torch.nn.functional as F

    def sinkhorn(C, eps, max_iter):
        C = C.float()
        B, m, n = C.shape
        log_a = torch.full((B, m), -math.log(m)); log_b = torch.full((B, n), -math.log(n))
        f = torch.zeros(B, m); g = torch.zeros(B, n)
        for _ in range(max_iter):
            f = eps * log_a - eps * torch.logsumexp((g.unsqueeze(1) - C) / eps, dim=2)
            g = eps * log_b - eps * torch.logsumexp((f.unsqueeze(2) - C) / eps, dim=1)
        return torch.exp((f.unsqueeze(2) + g.unsqueeze(1) - C) / eps)

    def pool(hidden, mask):
        alpha = mask.float() / mask.float().sum(1, keepdim=True).clamp(min=1.0)
        return F.normalize(hidden * alpha.unsqueeze(-1), p=2, dim=-1)

    def ot_layer(h_tgt, h_en, tm, em, eps, it):
        C = (1.0 - torch.bmm(h_tgt.float(), h_en.float().transpose(1, 2))).clamp(0.0, 2.0)
        valid = tm.float().unsqueeze(2) * em.float().unsqueeze(1)
        T = sinkhorn(C * valid + (1.0 - valid) * 2.0, eps, it)
        return (C * T * valid).sum(dim=(1, 2)).mean()

    tok = obj.ctx.tokenizer

    def _encode(text, max_length):                     # dataloader/alignment_dataloader.py, verbatim
        bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
        eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
        body = tok.encode(text, add_special_tokens=False)
        ids = bos + body + eos
        if len(ids) > max_length:
            keep = max_length - len(bos) - len(eos)
            ids = bos + body[:keep] + eos
        return ids

    def batch(texts):                                  # _collate_fn: right padding with pad_token_id
        seqs = [_encode(t, obj.args.align_max_length) for t in texts]
        n = max(map(len, seqs))
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = torch.tensor([s + [pad] * (n - len(s)) for s in seqs])
        mask = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in seqs])
        return ids, mask

    a = obj.args
    en_ids, en_mask = batch([rec[ENGLISH] for rec, _ in items])
    with obj.reference():
        frz = obj.forward(en_ids, en_mask, hidden_states=True)[0].hidden_states
    lora = obj.forward(en_ids, en_mask, hidden_states=True)[0].hidden_states
    ids, mask = batch([rec[t] for rec, t in items])
    out, tap = obj.forward(ids, mask, obj.moe_layers, hidden_states=True)
    w = F.softmax(obj.layer_logits, dim=0)
    ot = sum(w[i] * ot_layer(pool(out.hidden_states[l + 1], mask), pool(frz[l + 1].float(), en_mask), mask, en_mask,
                             a.hidden_ot_eps, a.hidden_ot_iters) for i, l in enumerate(obj.ot_layers))
    m = en_mask.float()
    reg = sum(w[i] * ((((lora[l + 1].float() - frz[l + 1].float()) ** 2).sum(-1) * m).sum(1) / m.sum(1).clamp(min=1.0)).mean()
              for i, l in enumerate(obj.ot_layers))
    lm = obj.lm_loss(out.last_hidden_state, ids, mask)
    return lm + a.hidden_ot_lambda_ot * ot + a.hidden_ot_lambda_reg * reg + obj.lambda_lb * obj.lb_loss(tap, mask)


def test_hidden_ot_matches_the_released_code(clean, tmp_path):
    obj, items = _objective(clean, "hidden_ot", tmp_path)
    obj.args.hidden_ot_iters = 20
    with torch.no_grad():                      # non-trivial layer weights and adapter (LoRA B = 0 at init)
        obj.layer_logits.copy_(torch.randn_like(obj.layer_logits))
        for p in obj.params:
            if p is not obj.layer_logits:
                p.add_(0.01 * torch.randn_like(p))
    idx = [i for i, p in enumerate(obj.params) if p is obj.layer_logits]
    assert len(idx) == 1 and obj.extra_param_groups()[0]["lr_scale"] == 10.0
    tok = obj.ctx.tokenizer
    ids, mask = obj.encode(["a b c"])
    want = [t for t in (tok.bos_token_id,) if t is not None] + tok.encode("a b c", add_special_tokens=False) + \
        [tok.eos_token_id]
    assert ids[0, :int(mask[0].sum())].tolist() == want
    mine = _loss_and_grads(obj, lambda: obj.loss(items)[0])
    released = _loss_and_grads(obj, lambda: _released_hidden_ot_loss(obj, items))
    _assert_same(mine, released)
    assert mine[1][idx[0]].abs().sum() > 0                                 # the layer weights learn


def test_hidden_at_matches_hidden_states_at_every_block(clean, tmp_path):
    obj, items = _objective(clean, "afp", tmp_path)
    ids, mask = obj.encode([rec[t] for rec, t in items])
    with torch.no_grad():
        full = obj.forward(ids, mask, hidden_states=True)[0].hidden_states
        for layer in range(obj.ctx.moe.num_layers):
            got = obj.hidden_at(ids, mask, layer)
            m = mask.bool()
            assert torch.allclose(got[m], full[layer + 1][m], atol=1e-5), layer


def test_afp_queue_restarts_with_the_step_after_an_oom(clean, tmp_path):
    """An OOM redoes the whole step: the keys of the aborted attempt must not stay in the negative queue."""
    obj, _ = _objective(clean, "afp", tmp_path)
    real, calls = obj.loss, {"n": 0}

    def flaky(chunk):
        calls["n"] += 1
        if calls["n"] == 2:                                   # second micro-batch of the first attempt
            raise RuntimeError("CUDA out of memory (simulated)")
        return real(chunk)

    obj.loss = flaky
    obj.batches = [torch.arange(6)]
    obj.args.align_micro_batch_size = 3
    obj.step(0)
    assert calls["n"] > 3                                     # the step was redone
    kid = torch.cat([e[1] for e in obj.queue]).tolist()
    assert len(kid) == 6 and len(set(kid)) == 6               # each item of the step queued exactly once
