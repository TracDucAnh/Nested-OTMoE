"""Post-hoc diagnostics of Nested-OTMoE (used by scripts/diagnose_nested.py): token-level routing OT between a
target sentence and its anchor translations, computed exactly as in training (same expert cost C^l, same
Sinkhorn settings), with the alignment adapter OFF (before) and ON (after)."""

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from otmoe.methods.nested_otmoe.ot import entropic_ot, routing_cost, uniform_marginals
from otmoe.modeling.moe import RouterTap, get_decoder


@torch.no_grad()
def routing_probs(model, tokenizer, gates, texts: Sequence[str], layers: Sequence[int], device, max_length: int = 128):
    """-> ({layer: [B, T, E] router softmax}, attention mask [B, T], input ids [B, T])."""
    side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        enc = tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    finally:
        tokenizer.padding_side = side
    ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    with RouterTap(gates, layers) as tap:
        get_decoder(model)(input_ids=ids, attention_mask=mask, use_cache=False)
    B, T = ids.shape
    return {l: F.softmax(tap.logits[l].float(), -1).view(B, T, -1) for l in layers}, mask, ids


@torch.no_grad()
def ot_between(q_t: Dict[int, torch.Tensor], mask_t: torch.Tensor, q_a: Dict[int, torch.Tensor],
               mask_a: torch.Tensor, item_idx: torch.Tensor, cost: torch.Tensor, layers: Sequence[int],
               eps: float, iters: int, keep_plans: bool = False, centered: bool = True):
    """Per (item, anchor) pair and layer: transport plan and OT value <P, kappa>.
    q_t / mask_t: targets [B, Tt]; q_a / mask_a: anchors [Na, Ta]; item_idx [Na] -> target row of each anchor.
    centered: token cost of the run (`micro_cost`; False for v1 runs), see ot.routing_cost.
    Returns values [Na, |layers|] (numpy) and, if keep_plans, plans[li] = [Na, Tt, Ta] (cpu)."""
    a_marg, b_marg = uniform_marginals(mask_t[item_idx]), uniform_marginals(mask_a)
    vals, plans = [], []
    for li, l in enumerate(layers):
        kappa = routing_cost(q_t[l][item_idx], cost[li], q_a[l], centered)   # [Na, Tt, Ta]
        plan, _ = entropic_ot(kappa, a_marg, b_marg, eps, iters)
        vals.append((plan * kappa).sum(dim=(-2, -1)))
        if keep_plans:
            plans.append(plan.cpu())
    return torch.stack(vals, 1).cpu().numpy(), plans


def token_labels(tokenizer, ids: torch.Tensor, mask: torch.Tensor, max_chars: int = 10) -> List[str]:
    out = []
    for t in ids[mask.bool()].tolist():
        s = tokenizer.decode([t]).replace("\ufffd", "·").replace("\n", "\\n").strip() or "␣"
        out.append(s if len(s) <= max_chars else s[:max_chars - 1] + "…")
    return out


def mean_profile(q: Dict[int, torch.Tensor], mask: torch.Tensor, layer: int, rows=None) -> np.ndarray:
    """Token-averaged routing distribution of each row at one layer -> [rows, E]."""
    p, m = q[layer], mask.float()
    if rows is not None:
        p, m = p[rows], m[rows]
    return ((p * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp_min(1)).cpu().numpy()
