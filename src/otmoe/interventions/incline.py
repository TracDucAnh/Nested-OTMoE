"""INCLINE (Wang et al., ACL 2025): inference-time cross-lingual intervention.

Fit:   for every decoder layer l, W_l = argmin_W sum_i || h_s(i,l) W - h_t(i,l) ||^2 on the LAST-token hidden states
       of parallel sentences (source = evaluated language, target = English). Closed-form least squares; a tiny
       ridge (1e-4 of the mean eigenvalue) is added only for numerical stability.
Apply: at the last token of the input, at every layer: h <- h + alpha * h W_l   (paper Eq. 3-4).
The parallel sentences come from the shared alignment set (500 per language, as in the paper).
"""

from typing import Dict, List, Optional

import torch

from otmoe.modeling.moe import get_decoder_layers
from otmoe.utils.common import get_logger

logger = get_logger(__name__)


def _hidden(out):
    return out[0] if isinstance(out, (tuple, list)) else out


class Incline:
    def __init__(self, lm):
        self.layers = get_decoder_layers(lm)
        self.W: Dict[int, torch.Tensor] = {}
        self.alpha = 0.0
        self.positions: Optional[torch.Tensor] = None   # [B] token index to intervene on, set before each forward
        self._handles = []

    # ------------------------------------------------------------------------------------- fitting
    @torch.no_grad()
    def _last_token_states(self, decoder, tokenizer, texts: List[str], device, batch_size: int, max_length: int):
        feats = {i: [] for i in range(len(self.layers))}
        handles = []
        cur = {}
        for i, layer in enumerate(self.layers):
            handles.append(layer.register_forward_hook(lambda m, a, o, i=i: cur.__setitem__(i, _hidden(o))))
        side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            for s in range(0, len(texts), batch_size):
                enc = tokenizer(texts[s:s + batch_size], return_tensors="pt", padding=True, truncation=True,
                                max_length=max_length).to(device)
                decoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                last = enc["attention_mask"].sum(1) - 1
                rows = torch.arange(last.shape[0], device=device)
                for i in feats:
                    feats[i].append(cur[i][rows, last].double().cpu())
        finally:
            tokenizer.padding_side = side
            for h in handles:
                h.remove()
        return {i: torch.cat(v) for i, v in feats.items()}

    def fit(self, decoder, tokenizer, src_texts: List[str], tgt_texts: List[str], device, batch_size: int = 16,
            max_length: int = 128, ridge: float = 1e-4) -> None:
        hs = self._last_token_states(decoder, tokenizer, src_texts, device, batch_size, max_length)
        ht = self._last_token_states(decoder, tokenizer, tgt_texts, device, batch_size, max_length)
        self.W = {}
        for i in hs:
            x, y = hs[i], ht[i]
            gram = x.T @ x
            gram += ridge * gram.diagonal().mean().clamp_min(1e-12) * torch.eye(gram.shape[0], dtype=gram.dtype)
            self.W[i] = torch.linalg.solve(gram, x.T @ y).float().to(device)
        logger.info(f"INCLINE: fitted {len(self.W)} layer matrices on {len(src_texts)} parallel sentences")

    # ---------------------------------------------------------------------------------- intervention
    def _hook(self, i):
        def hook(module, args, out):
            if self.positions is None or not self.alpha or i not in self.W:
                return None
            h = _hidden(out)
            rows = torch.arange(h.shape[0], device=h.device)
            pos = self.positions.to(h.device)
            cur = h[rows, pos].float()
            h = h.clone()
            h[rows, pos] = (cur + self.alpha * (cur @ self.W[i])).to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, (tuple, list)) else h
        return hook

    def attach(self) -> None:
        self.remove()
        self._handles = [layer.register_forward_hook(self._hook(i)) for i, layer in enumerate(self.layers)]

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
