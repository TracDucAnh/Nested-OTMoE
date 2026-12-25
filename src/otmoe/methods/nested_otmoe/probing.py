"""Stage 0 -- competence probing (no gradient, unlabeled text only).

For every language x and middle-band layer l:
    routing signature   p_x^l = E_{u ~ D_x, k ~ u}[ g^l(h_{u,k}) ]            (token-level expectation)
    routing entropy     H_x   = 1/|M| sum_l H(p_x^l)
    perplexity          log PPL_x  next-token NLL summed over the probe sentences, divided by
                          token     : the number of predicted tokens of x (tokenizer-dependent: scripts that the
                                      tokenizer splits into bytes get many easy tokens and look competent)
                          char      : the number of characters of x
                          parallel  : the number of predicted tokens of the PARALLEL reference sentences
                                      (English translations of the same records). All languages encode the same
                                      content, so this is the cost of that content in nats per English token,
                                      comparable across scripts and tokenizations (cf. Mielke et al., 2019);
                                      for English it equals the per-token log PPL.
Expert-geometry cost (fixed per backbone):
    C^l_{e,e'} = 1 - cos(mu_e^l, mu_e'^l)
with mu_e^l the router row of expert e ("router", default) or the routing-weighted mean of the hidden states
sent to e ("centroid", accumulated during probing).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from otmoe.modeling.moe import RouterTap, router_weight
from otmoe.utils.common import get_logger

logger = get_logger(__name__)


@dataclass
class ProbeResult:
    languages: List[str]
    layers: List[int]                 # 0-based middle band M
    signatures: np.ndarray            # [N_lang, |M|, E]
    entropy: np.ndarray               # [N_lang]  H_x (mean over M of H(p_x^l))
    log_ppl: np.ndarray               # [N_lang]
    n_tokens: np.ndarray              # [N_lang]
    centroid_sum: Optional[np.ndarray] = field(default=None, repr=False)   # [|M|, E, H]
    centroid_mass: Optional[np.ndarray] = field(default=None, repr=False)  # [|M|, E]

    @staticmethod
    def merge(parts: Sequence["ProbeResult"]) -> "ProbeResult":
        parts = [p for p in parts if p is not None and p.languages]
        langs = [l for p in parts for l in p.languages]
        cs = [p.centroid_sum for p in parts if p.centroid_sum is not None]
        cm = [p.centroid_mass for p in parts if p.centroid_mass is not None]
        return ProbeResult(
            langs, parts[0].layers,
            np.concatenate([p.signatures for p in parts]), np.concatenate([p.entropy for p in parts]),
            np.concatenate([p.log_ppl for p in parts]), np.concatenate([p.n_tokens for p in parts]),
            np.sum(cs, axis=0) if cs else None, np.sum(cm, axis=0) if cm else None)

    def reorder(self, languages: Sequence[str]) -> "ProbeResult":
        idx = [self.languages.index(l) for l in languages]
        return ProbeResult(list(languages), self.layers, self.signatures[idx], self.entropy[idx], self.log_ppl[idx],
                           self.n_tokens[idx], self.centroid_sum, self.centroid_mass)


def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=axis)


@torch.no_grad()
def probe_languages(model, decoder, lm_head, tokenizer, gates, layers: Sequence[int],
                    texts_by_lang: Dict[str, List[str]], device, batch_size: int = 16, max_length: int = 256,
                    ppl_unit: str = "token", compute_centroids: bool = False, desc: str = "probe",
                    refs_by_lang: Optional[Dict[str, List[str]]] = None) -> ProbeResult:
    """Run every language's probe sentences through the CURRENT model (LoRA included, eval mode).
    refs_by_lang[l][i]: the reference (English) sentence parallel to texts_by_lang[l][i] (ppl_unit="parallel")."""
    if ppl_unit == "parallel" and refs_by_lang is None:
        raise ValueError("ppl_unit='parallel' needs the parallel reference sentences (refs_by_lang)")
    was_training = model.training
    model.eval()
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    layers = sorted(layers)
    E = None
    sigs, ents, lppls, ntoks = [], [], [], []
    c_sum = c_mass = None
    try:
        for lang, texts in tqdm(texts_by_lang.items(), desc=desc):
            sig_sum, nll_sum, n_pred, n_tok, n_char = None, 0.0, 0, 0, 0
            for s in range(0, len(texts), batch_size):
                batch = texts[s:s + batch_size]
                enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
                ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
                with RouterTap(gates, layers, capture_inputs=compute_centroids) as tap:
                    hidden = decoder(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                flat_mask = mask.reshape(-1).bool()
                probs = torch.stack([F.softmax(tap.logits[l].float(), dim=-1)[flat_mask] for l in layers])  # [|M|, N, E]
                E = probs.shape[-1]
                sig_sum = probs.sum(1) if sig_sum is None else sig_sum + probs.sum(1)
                n_tok += int(flat_mask.sum())
                if compute_centroids:
                    h_in = torch.stack([tap.inputs[l].reshape(-1, tap.inputs[l].shape[-1])[flat_mask].float()
                                        for l in layers])  # [|M|, N, H]
                    cs = torch.einsum("lne,lnh->leh", probs, h_in).cpu().numpy()
                    cm = probs.sum(1).cpu().numpy()
                    c_sum = cs if c_sum is None else c_sum + cs
                    c_mass = cm if c_mass is None else c_mass + cm
                # next-token NLL on valid positions only (logits only where needed)
                tgt_mask = (mask[:, 1:] * mask[:, :-1]).bool()
                h = hidden[:, :-1][tgt_mask]
                targets = ids[:, 1:][tgt_mask]
                for c in range(0, h.shape[0], 4096):
                    nll_sum += float(F.cross_entropy(lm_head(h[c:c + 4096]).float(), targets[c:c + 4096],
                                                     reduction="sum"))
                n_pred += int(targets.numel())
                n_char += sum(len(t) for t in batch)
            if ppl_unit == "parallel":   # predicted tokens of the reference sentences, tokenized the same way
                refs = refs_by_lang[lang]
                assert len(refs) == len(texts), f"{lang}: {len(refs)} reference sentences for {len(texts)} probes"
                n_ref = 0
                for s in range(0, len(refs), batch_size):
                    lens = tokenizer(refs[s:s + batch_size], truncation=True, max_length=max_length)["input_ids"]
                    n_ref += sum(max(len(x) - 1, 0) for x in lens)
            p = (sig_sum / max(n_tok, 1)).cpu().numpy()  # [|M|, E]
            p = p / p.sum(-1, keepdims=True)
            sigs.append(p)
            ents.append(float(entropy(p).mean()))
            denom = {"char": n_char, "parallel": n_ref if ppl_unit == "parallel" else 0}.get(ppl_unit, n_pred)
            lppls.append(nll_sum / max(denom, 1))
            ntoks.append(n_tok)
    finally:
        tokenizer.padding_side = prev_side
        model.train(was_training)
    return ProbeResult(list(texts_by_lang), layers,
                       np.stack(sigs) if sigs else np.zeros((0, len(layers), E or 0)),
                       np.asarray(ents), np.asarray(lppls), np.asarray(ntoks), c_sum, c_mass)


def cosine_cost(vectors: torch.Tensor) -> torch.Tensor:
    """[..., E, H] -> [..., E, E] cosine distance 1 - cos, clamped to [0, 2], exact zeros on the diagonal."""
    v = F.normalize(vectors.float(), dim=-1)
    c = (1.0 - v @ v.transpose(-1, -2)).clamp(0.0, 2.0)
    return c * (1 - torch.eye(c.shape[-1], device=c.device))


@torch.no_grad()
def expert_cost(gates, layers: Sequence[int], mode: str = "router", probe: Optional[ProbeResult] = None
                ) -> torch.Tensor:
    """C^l for l in `layers` -> [|M|, E, E] (float32, CPU)."""
    if mode == "router":
        return torch.stack([cosine_cost(router_weight(gates[l]).detach().float().cpu()) for l in sorted(layers)])
    if mode == "centroid":
        if probe is None or probe.centroid_sum is None:
            raise ValueError("expert_repr=centroid needs a probe run with compute_centroids=True")
        mu = probe.centroid_sum / np.clip(probe.centroid_mass[..., None], 1e-8, None)
        return cosine_cost(torch.from_numpy(mu))
    raise ValueError(f"unknown expert representation '{mode}'")
