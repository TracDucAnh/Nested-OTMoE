"""Router-Align baseline (Bandarkar et al., 2026) == the released code's objective.

The reference below transcribes ContrastiveLMTrainer.compute_loss (padded path) and contrastive_loss_fn of
github.com/lucasbandarkar/xl_moe_alignment (contrastive_training/contrastive_trainer.py): one forward over
[target; English] padded together, router logits * mask, dense softmax, token mean over the mask, renormalise,
F.kl_div(log(p_tgt + 1e-9), p_src, 'batchmean'), mean over the layers, total = LM(target) + 200 * alpha * KL.
Ours runs the English sentences separately and stops after the last aligned layer: same loss and gradients."""

import pytest
import torch
import torch.nn.functional as F
from test_align_speed import _assert_same, _count_block_tokens, _loss_and_grads, _objective

from otmoe.align.data import ENGLISH
from otmoe.align.objectives import default_router_align_layers
from otmoe.modeling.moe import RouterTap


def _released_objective(obj, items):
    tok = obj.ctx.tokenizer
    tgt, src = [rec[t] for rec, t in items], [rec[ENGLISH] for rec, _ in items]
    enc = tok(src + tgt, padding=True, truncation=True, max_length=obj.args.align_max_length, return_tensors="pt")
    B = len(items)
    ids_src, mask_src = enc["input_ids"][:B], enc["attention_mask"][:B]
    ids_tgt, mask_tgt = enc["input_ids"][B:], enc["attention_mask"][B:]
    ids, mask = torch.cat([ids_tgt, ids_src]), torch.cat([mask_tgt, mask_src])
    with RouterTap(obj.ctx.gates, obj.ra_layers) as tap:      # the model's own forward (applies logits_scaling)
        logits_tgt = obj.ctx.model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:B].float()
    labels = ids_tgt.clone()
    labels[mask_tgt == 0] = -100
    lm = F.cross_entropy(logits_tgt[:, :-1].reshape(-1, logits_tgt.shape[-1]), labels[:, 1:].reshape(-1),
                         ignore_index=-100)

    def masked_mean(x, m):
        m = m.unsqueeze(-1)
        return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)

    T = ids.shape[1]
    losses = []
    for l in obj.ra_layers:
        r = tap.logits[l].float().reshape(2 * B, T, -1) * mask.unsqueeze(-1)
        p_t = masked_mean(F.softmax(r[:B], dim=-1), mask_tgt)
        p_s = masked_mean(F.softmax(r[B:], dim=-1), mask_src)
        p_t = p_t / (p_t.sum(dim=-1, keepdim=True) + 1e-9)
        p_s = p_s / (p_s.sum(dim=-1, keepdim=True) + 1e-9)
        losses.append(F.kl_div(torch.log(p_t + 1e-9), p_s, reduction="batchmean"))
    kl = torch.stack(losses).mean()
    return lm + 200.0 * obj.args.router_align_alpha * kl, lm, kl


def test_default_layers_follow_the_released_marco_range():
    assert default_router_align_layers(28) == list(range(6, 19))      # Marco-Nano: -y 7 -x 19 (1-indexed)
    assert default_router_align_layers(32) == list(range(7, 22))      # Granite-3.1-3B
    assert default_router_align_layers(24) == list(range(5, 16))      # Qwen1.5-MoE


@pytest.mark.parametrize("checkpointing", [False, True])
def test_matches_released_objective(clean, tmp_path, checkpointing):
    obj, items = _objective(clean, "router_align", tmp_path, checkpointing)
    obj.ra_layers = [l for l in obj.ra_layers if l < max(obj.moe_layers)] or obj.ra_layers[:1]   # early stop used
    obj.lambda_lb = 0.0                       # the released code has no load-balancing term (ours: shared by all arms)
    ref_total, ref_lm, ref_kl = _released_objective(obj, items)
    total, m = obj.loss(items)
    assert torch.allclose(m["lm_loss"], ref_lm.detach(), atol=1e-5)
    assert torch.allclose(m["kl_loss"], ref_kl.detach(), atol=1e-6) and m["kl_loss"] > 0
    with _count_block_tokens(obj) as ref_work:
        ref = _loss_and_grads(obj, lambda: _released_objective(obj, items)[0])
    with _count_block_tokens(obj) as new_work:
        new = _loss_and_grads(obj, lambda: obj.loss(items)[0])
    _assert_same(ref, new)
    assert new_work[0] < ref_work[0]          # the English forward stops after the last aligned layer
    assert any(g.abs().sum() > 0 for g in new[1])


def test_english_side_receives_gradient(clean, tmp_path):
    """As in the released code (no detach): the KL also moves the English routing."""
    obj, items = _objective(clean, "router_align", tmp_path)
    en_ids, en_mask = obj.encode([rec[ENGLISH] for rec, _ in items])
    ids, mask = obj.encode([rec[t] for rec, t in items])
    with torch.no_grad():
        _, tap = obj.forward(ids, mask, obj.moe_layers)
    tap.logits = {l: v.detach() for l, v in tap.logits.items()}
    with RouterTap(obj.ctx.gates, obj.ra_layers, stop_after=max(obj.ra_layers)) as en_tap:
        obj.ctx.decoder(input_ids=en_ids, attention_mask=en_mask, use_cache=False)
    obj.routing_kl(en_tap, en_mask, tap, mask).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in obj.params)


@pytest.mark.parametrize("method", ["cpt", "router_align"])
def test_lm_loss_matches_the_models_causal_lm_loss(clean, tmp_path, method):
    """Granite divides the LM head output by config.logits_scaling (6 here, as granite-3.1-3b): LM terms computed
    from hidden states must equal the model's own causal-LM loss."""
    obj, items = _objective(clean, method, tmp_path)
    assert getattr(obj.ctx.model.get_base_model().config, "logits_scaling", 1.0) == 6.0
    ids, mask = obj.encode([rec[t] for rec, t in items])
    labels = ids.masked_fill(mask == 0, -100)
    with torch.no_grad():
        ref = obj.ctx.model(input_ids=ids, attention_mask=mask, labels=labels).loss
        ours = obj.lm_loss(obj.forward(ids, mask)[0].last_hidden_state, ids, mask)
    assert torch.allclose(ours, ref, atol=1e-5), (ours, ref)
