"""Step 1 -- macro level: language dissimilarity, competence, anchor mixture and role assignment.

    W^l(a, b)   = W^eps_{C^l}(p_a^l, p_b^l)                           (entropic Wasserstein, Sinkhorn distance)
    D(a, b)     = 1/|M| sum_l W^l(a, b) / mean_{a'!=b'} W^l(a', b')    (per-layer normalized, symmetric)
    s_x         = softmax_x( -alpha * H_x - beta * log PPL_x )         (competence)
    tau(t)      = max(tau0 * IQR_{x in A(t)} D(x, t), tau_min)            (D has mean 1: tau_min is a fraction of it)
    w_x(t)      ∝ s_x * exp(-D(x, t) / tau(t)),  x in A(t)
    S(t)        = smallest subset of A(t) with sum w >= 1 - delta       (only these enter Step 2)
    flag(t)     = 1 - elig(t)                                           (target-side guard rail)

Who may teach whom (`anchor_rule`):
    competence (default, v2)
        elig(x) = 1[log PPL_x <= eta],  eta = quantile_q({log PPL_x})   (the least competent 1-q never teach)
        A(t)    = {x != t : elig(x), log PPL_x < log PPL_t}              (a teacher is more competent than t)
        with log PPL in the `parallel` unit (probing.py) and alpha = 0 in the clean protocol. The most competent
        language (English on every backbone so far) has no teacher: it keeps only the LM term.
    entropy (v1, ablation)
        elig(x) = 1[H_x <= eta],  eta = quantile_q({H_x});  A(t) = {x != t : elig(x)}
        Measured on Granite-3.1-3B this rule is inverted: H_x is the entropy of the language-level routing
        distribution, which is HIGHEST for the best-modelled languages (en 3.633, fr, es, it, pt, de, nl, zh: they
        spread over many experts) and lowest for scripts the tokenizer splits into bytes (few experts). Together with
        the per-token perplexity (lowest for byte-split scripts: my 0.94) it excluded all 10 strongest languages,
        English included, from teaching.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List

import numpy as np
import torch

from otmoe.methods.nested_otmoe.ot import entropic_ot
from otmoe.methods.nested_otmoe.probing import ProbeResult


@dataclass
class MacroConfig:
    alpha: float = 1.0           # weight of routing entropy in the competence score
    beta: float = 1.0            # weight of log-perplexity in the competence score
    eta_quantile: float = 0.75   # eligibility threshold eta = this quantile of {log PPL_x} (or {H_x}, rule entropy)
    tau0: float = 1.0            # temperature scale (multiplies the IQR of D(., t))
    tau_min: float = 0.1         # floor of tau(t): IQR is 0 with a single candidate and tiny for tight clusters
    delta: float = 0.1           # S(t) keeps 1 - delta of the mixture mass
    max_anchors: int = 4         # hard cap on |S(t)| (compute budget of Step 2)
    eps: float = 0.05            # Sinkhorn regularization for W^l
    n_iters: int = 200
    debias: bool = False         # Sinkhorn divergence W(a,b) - (W(a,a) + W(b,b)) / 2
    anchor_rule: str = "competence"   # "competence" (v2) or "entropy" (v1, ablation); see the module docstring


def pairwise_wasserstein(signatures: np.ndarray, cost: torch.Tensor, eps: float, n_iters: int,
                         debias: bool = False) -> np.ndarray:
    """signatures [N, |M|, E], cost [|M|, E, E] -> W [|M|, N, N] (symmetric)."""
    p = torch.from_numpy(signatures).double()
    C = cost.double()
    N, L, E = p.shape
    W = torch.zeros(L, N, N, dtype=torch.float64)
    ia, ib = torch.triu_indices(N, N, offset=0 if debias else 1)
    chunk = max(1, int(2e7 // (E * E)))  # bound the [pairs, E, E] kernel to ~160 MB
    for l in range(L):
        for c in range(0, len(ia), chunk):
            ca, cb = ia[c:c + chunk], ib[c:c + chunk]
            _, val = entropic_ot(C[l].expand(len(ca), -1, -1), p[ca, l], p[cb, l], eps, n_iters)
            W[l, ca, cb] = val
            W[l, cb, ca] = val
    if debias:
        diag = torch.diagonal(W, dim1=1, dim2=2)                   # [L, N]
        W = W - 0.5 * (diag.unsqueeze(2) + diag.unsqueeze(1))
        W = W.clamp_min(0.0)
    idx = torch.arange(N)
    W[:, idx, idx] = 0.0
    return W.numpy()


def normalized_dissimilarity(W: np.ndarray) -> np.ndarray:
    """W [|M|, N, N] -> D [N, N]."""
    L, N, _ = W.shape
    off = ~np.eye(N, dtype=bool)
    scale = np.array([W[l][off].mean() if N > 1 else 1.0 for l in range(L)])
    D = (W / np.clip(scale, 1e-12, None)[:, None, None]).mean(0)
    np.fill_diagonal(D, 0.0)
    return D


def competence(entropy: np.ndarray, log_ppl: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    z = -alpha * entropy - beta * log_ppl
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def _iqr(x: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    q75, q25 = np.percentile(x, [75, 25])
    return float(q75 - q25)


@dataclass
class Mixture:
    languages: List[str]
    entropy: List[float]
    log_ppl: List[float]
    competence: List[float]
    eta: float
    eligible: List[bool]
    D: List[List[float]]
    weights: Dict[str, Dict[str, float]]      # target -> {anchor: w_x(t)} over A(t)
    significant: Dict[str, List[str]]         # target -> S(t), sorted by weight
    tau: Dict[str, float]
    config: Dict = field(default_factory=dict)

    # --------------------------------------------------------------------------------- queries
    def flag(self, t: str) -> bool:
        return not self.eligible[self.languages.index(t)]

    def anchors_for(self, t: str, available) -> Dict[str, float]:
        """S(t) restricted to the languages present in an N-way tuple, renormalized. Falls back to the
        best eligible anchor of the tuple when no significant anchor is present."""
        w = self.weights.get(t, {})
        chosen = {x: w[x] for x in self.significant.get(t, []) if x in available}
        if not chosen:
            cands = [(w[x], x) for x in available if x in w]
            if not cands:
                return {}
            best = max(cands)
            chosen = {best[1]: best[0]}
        z = sum(chosen.values())
        return {x: v / z for x, v in chosen.items()} if z > 0 else {x: 1.0 / len(chosen) for x in chosen}

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path: str) -> "Mixture":
        with open(path, encoding="utf-8") as f:
            return Mixture(**json.load(f))

    def summary(self, top: int = 3) -> str:
        lines = []
        for t in self.languages:
            ws = sorted(self.weights.get(t, {}).items(), key=lambda kv: -kv[1])[:top]
            recipe = " + ".join(f"{w:.0%} {x}" for x, w in ws)
            lines.append(f"{t:<10} {'[flag]' if self.flag(t) else '      '} S={len(self.significant.get(t, []))} | {recipe}")
        return "\n".join(lines)


def build_mixture(probe: ProbeResult, D: np.ndarray, cfg: MacroConfig) -> Mixture:
    langs, H, P = probe.languages, probe.entropy, np.asarray(probe.log_ppl, dtype=float)
    s = competence(H, P, cfg.alpha, cfg.beta)
    if cfg.anchor_rule == "competence":
        eta = float(np.quantile(P, cfg.eta_quantile))
        elig = P <= eta
    elif cfg.anchor_rule == "entropy":
        eta = float(np.quantile(H, cfg.eta_quantile))
        elig = H <= eta
    else:
        raise ValueError(f"unknown anchor_rule {cfg.anchor_rule!r} (competence | entropy)")
    weights, significant, taus = {}, {}, {}
    for ti, t in enumerate(langs):
        pool = [xi for xi in range(len(langs)) if xi != ti and elig[xi]
                and (cfg.anchor_rule != "competence" or P[xi] < P[ti])]
        if not pool:
            weights[t], significant[t], taus[t] = {}, [], 0.0
            continue
        d = D[pool, ti]
        tau = max(cfg.tau0 * _iqr(d), cfg.tau_min)
        if tau <= 1e-8:  # tau_min = 0 (legacy) and degenerate spread (<2 anchors or identical distances)
            tau = cfg.tau0 * (float(d.std()) if d.std() > 1e-8 else 1.0)
        logits = np.log(np.clip(s[pool], 1e-300, None)) - d / tau
        logits -= logits.max()
        w = np.exp(logits)
        w /= w.sum()
        order = np.argsort(-w)
        keep, mass = [], 0.0
        for j in order:
            keep.append(langs[pool[j]])
            mass += w[j]
            if mass >= 1 - cfg.delta or len(keep) >= cfg.max_anchors:
                break
        weights[t] = {langs[x]: float(wx) for x, wx in zip(pool, w)}
        significant[t], taus[t] = keep, float(tau)
    return Mixture(languages=list(langs), entropy=H.tolist(), log_ppl=probe.log_ppl.tolist(), competence=s.tolist(),
                   eta=eta, eligible=elig.tolist(), D=D.tolist(), weights=weights, significant=significant, tau=taus,
                   config=asdict(cfg))


def macro_stage(probe: ProbeResult, cost: torch.Tensor, cfg: MacroConfig) -> Mixture:
    W = pairwise_wasserstein(probe.signatures, cost, cfg.eps, cfg.n_iters, cfg.debias)
    return build_mixture(probe, normalized_dissimilarity(W), cfg)
