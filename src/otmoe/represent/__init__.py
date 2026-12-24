"""Protocol stage 2: task-free representation quality of an (aligned) backbone. No FLORES data is used here
(FLORES is part of the shared alignment set).

Retrieval (XTREME Tatoeba, 36 languages; BUCC-2018 gold pairs, 4 languages)
    sentence embedding = mean-pooled hidden state of a decoder layer (padding excluded), cosine nearest neighbour
    over the gold pairs of one language, both directions (x->en, en->x). The primary number is the middle layer
    (L//2, fixed a priori, same for every arm); accuracies at every layer are kept for analysis.
    NOTE: the HF copy of BUCC only ships the gold pairs, so BUCC here is gold-pair retrieval (like Tatoeba), not
    the original mining-with-distractors F1. Reported as such.

Routing divergence (Bandarkar et al., ICLR 2026, Eq. 1-8)
    q = token-averaged post-softmax routing distribution of a sentence at a MoE layer;
    D = JS(q_en, q_x) / (log E - (H(q_en) + H(q_x)) / 2)  (entropy-normalized JS), averaged over Tatoeba pairs.
"""

from typing import Dict, List, Sequence

import numpy as np
import torch

from otmoe.modeling.moe import RouterTap, get_decoder, get_router_gates

EPS = 1e-12


@torch.no_grad()
def encode(lm, tokenizer, texts: Sequence[str], device, batch_size: int = 32, max_length: int = 128,
           route: bool = False):
    """-> (pooled [L+1, N, H] float32 cpu, routing {layer: [N, E]} float64 or None).
    Longest texts first; a batch that runs out of memory is split in half (run_oom_safe)."""
    from otmoe.evaluation.scoring import run_oom_safe

    decoder = get_decoder(lm)
    gates = get_router_gates(lm) if route else {}
    side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    pooled: Dict[int, torch.Tensor] = {}
    routes: Dict[int, Dict[int, torch.Tensor]] = {l: {} for l in gates}

    def run(idx):
        enc = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length, add_special_tokens=False).to(device)
        m = enc["attention_mask"]
        with RouterTap(gates, gates.keys()) as tap:
            out = decoder(input_ids=enc["input_ids"], attention_mask=m, output_hidden_states=True, use_cache=False)
        w = (m / m.sum(1, keepdim=True).clamp_min(1)).unsqueeze(-1).float()
        hs = torch.stack([(h.float() * w).sum(1) for h in out.hidden_states]).cpu()      # [L+1, B, H]
        rq = {}
        for l in gates:
            p = torch.softmax(tap.logits[l].float(), -1)                                  # [B*T, E]
            p = p.reshape(m.shape[0], m.shape[1], -1) * m.unsqueeze(-1)
            rq[l] = (p.sum(1) / m.sum(1, keepdim=True).clamp_min(1)).double().cpu()
        return [(hs[:, j], {l: rq[l][j] for l in gates}) for j in range(len(idx))]

    try:
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            for i, res in zip(idx, run_oom_safe(idx, run)):
                if res is None:
                    raise RuntimeError(f"text {i} does not fit in memory even alone (max_length={max_length})")
                pooled[i] = res[0]
                for l in gates:
                    routes[l][i] = res[1][l]
    finally:
        tokenizer.padding_side = side
    N = len(texts)
    emb = torch.stack([pooled[i] for i in range(N)], dim=1)                             # [L+1, N, H]
    rout = None
    if route:
        rout = {l: torch.stack([routes[l][i] for i in range(N)]) for l in gates}
    return emb, rout


def retrieval_units(src_emb: torch.Tensor, tgt_emb: torch.Tensor) -> Dict[str, List[int]]:
    """Per-sentence correctness of cosine NN retrieval among the gold pairs (row i of src <-> row i of tgt)."""
    s = torch.nn.functional.normalize(src_emb.float(), dim=-1)
    t = torch.nn.functional.normalize(tgt_emb.float(), dim=-1)
    sim = s @ t.T
    gold = torch.arange(sim.shape[0])
    return {"x2en": (sim.argmax(1) == gold).int().tolist(), "en2x": (sim.argmax(0) == gold).int().tolist()}


def hjs(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Entropy-normalized Jensen-Shannon divergence per row (natural log)."""
    m = 0.5 * (p + q)

    def kl(a, b):
        return (a * (np.log(a + EPS) - np.log(b + EPS))).sum(-1)

    def ent(a):
        return -(a * np.log(a + EPS)).sum(-1)

    js = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    denom = np.log(p.shape[-1]) - 0.5 * (ent(p) + ent(q))
    return js / np.maximum(denom, EPS)


def alignment_uniformity(x: torch.Tensor, y: torch.Tensor, max_uniform: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Wang & Isola (2020) on L2-normalized embeddings (as in AFP, Li et al. 2024):
    align = E ||f(x) - f(x+)||^2 over parallel pairs (lower = better aligned);
    uniform = log E exp(-2 ||f(u) - f(v)||^2) over random pairs of all sentences (lower = more uniform)."""
    x = torch.nn.functional.normalize(x.float(), dim=-1)
    y = torch.nn.functional.normalize(y.float(), dim=-1)
    align = (x - y).pow(2).sum(-1).mean().item()
    allv = torch.cat([x, y])
    g = torch.Generator().manual_seed(seed)
    if len(allv) > max_uniform:
        allv = allv[torch.randperm(len(allv), generator=g)[:max_uniform]]
    d2 = torch.cdist(allv, allv).pow(2)
    iu = torch.triu_indices(len(allv), len(allv), offset=1)
    uniform = torch.log(torch.exp(-2 * d2[iu[0], iu[1]]).mean()).item()
    return {"align": float(align), "uniform": float(uniform)}
