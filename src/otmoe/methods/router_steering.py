"""Baseline: Router Steering (Bandarkar et al., "Multilingual Routing in Mixture-of-Experts", ICLR 2026).

Inference-time only, single fixed anchor (English):
  1. Expert identification (Eq. 3): per MoE layer, the relative activation frequency a_i/L_i (fraction of a
     sequence's tokens whose top-K contains the expert) averaged over English in-task prompts minus the same
     average over generic English text (FLORES): Delta in [-1, 1]^{L x E}. Task experts A+ = {Delta > tau}.
  2. Intervention (Eq. 4/5) in the target middle layers, on router logits before the softmax, for every token:
       soft: z_k <- z_k + lambda * std(z)        hard: z_k <- max(z) + eps,  eps ~ N(0, 1e-6)
"""

import argparse
import os
from typing import Callable, Dict, List, Optional

import torch
from tqdm.auto import tqdm

from otmoe.data.parallel import load_probe_texts
from otmoe.modeling.moe import get_decoder, get_router_gates, infer_moe_info
from otmoe.utils.common import get_logger

logger = get_logger(__name__)


def add_steering_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("Router Steering (Bandarkar et al., ICLR 2026)")
    g.add_argument("--steering", default="none", choices=["none", "soft", "hard"])
    g.add_argument("--steer_lambda", type=float, default=0.5)
    g.add_argument("--steer_tau", type=float, default=0.2, help="threshold on Delta (tune per model)")
    g.add_argument("--steer_layers", type=int, nargs=2, default=[4, 19], metavar=("START", "END"),
                   help="1-indexed INCLUSIVE range of steered layers (kept 1-indexed as in the paper)")
    g.add_argument("--steer_identify", default="per_task", choices=["per_task", "mix"],
                   help="per_task: one expert set per benchmark; mix: one set from a balanced mix of all benchmarks")
    g.add_argument("--steer_flores_dir", default="data/processed_alignment")
    g.add_argument("--steer_flores_lang", default="eng_Latn")
    g.add_argument("--steer_id_samples", type=int, default=1000, help="sequences per side for identification")
    g.add_argument("--steer_id_batch_size", type=int, default=8)
    g.add_argument("--steer_id_max_length", type=int, default=1024)
    g.add_argument("--steer_delta_dir", default=None, help="cache dir for Delta (default <output_dir>/steering)")


class MoERouterController:
    """Forward hooks on every router. mode: off | record (activation frequencies) | steer."""

    def __init__(self, model):
        self.model = model
        self.gates = get_router_gates(model)
        info = infer_moe_info(model)
        self.num_layers, self.num_experts, self.top_k = info.num_layers, info.num_experts, info.top_k
        self.mode, self.method, self.lam = "off", "soft", 0.5
        self.selected: Dict[int, torch.Tensor] = {}
        self.steer_calls = 0
        self._mask, self._freq_sum = None, None
        self._handles = [g.register_forward_hook(self._hook(li)) for li, g in self.gates.items()]

    def remove(self):
        for h in self._handles:
            h.remove()

    def _hook(self, li):
        def hook(module, inputs, output):
            if self.mode == "record":
                self._record(li, output)
            elif self.mode == "steer" and li in self.selected:
                return self._steer(li, output)
            return None
        return hook

    @torch.no_grad()
    def _record(self, li, logits):
        B, T = self._mask.shape
        mask = self._mask.to(logits.device)
        idx = logits.float().topk(self.top_k, dim=-1).indices.reshape(B, T * self.top_k)
        w = mask.unsqueeze(-1).expand(B, T, self.top_k).reshape(B, T * self.top_k).float()
        counts = torch.zeros(B, self.num_experts, device=logits.device).scatter_add_(1, idx, w)
        self._freq_sum[li] += (counts / mask.sum(1, keepdim=True).clamp(min=1)).sum(0).double().cpu()

    @torch.no_grad()
    def _steer(self, li, logits):
        idx = self.selected[li]
        if idx.device != logits.device:
            idx = self.selected[li] = idx.to(logits.device)
        z = logits.float().clone()  # float32 so the 1e-6 epsilon of hard mode survives
        if self.method == "soft":
            z[:, idx] = z[:, idx] + self.lam * z.std(dim=-1, keepdim=True, unbiased=False)
        else:
            mx = z.max(dim=-1, keepdim=True).values
            z[:, idx] = mx + torch.randn(z.shape[0], idx.numel(), device=z.device) * 1e-6
        self.steer_calls += 1
        return z

    @torch.no_grad()
    def activation_frequency(self, tokenizer, texts: List[str], batch_size: int, max_length: int, device, desc=""):
        """Mean over sequences of a_i / L_i -> [num_layers, E]."""
        prev_mode, prev_side = self.mode, tokenizer.padding_side
        self.mode, tokenizer.padding_side = "record", "right"
        self._freq_sum = torch.zeros(self.num_layers, self.num_experts, dtype=torch.float64)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        decoder = get_decoder(self.model)
        try:
            for s in tqdm(range(0, len(order), batch_size), desc=desc):
                enc = tokenizer([texts[i] for i in order[s:s + batch_size]], return_tensors="pt", padding=True,
                                truncation=True, max_length=max_length, add_special_tokens=False)
                self._mask = enc["attention_mask"].bool()
                decoder(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device),
                        use_cache=False)
        finally:
            self.mode, tokenizer.padding_side, self._mask = prev_mode, prev_side, None
        return (self._freq_sum / max(1, len(texts))).float()

    def compute_delta(self, tokenizer, task_texts: List[str], base_texts: List[str], args, device) -> torch.Tensor:
        f_task = self.activation_frequency(tokenizer, task_texts, args.steer_id_batch_size,
                                           args.steer_id_max_length, device, "identify[task]")
        f_base = self.activation_frequency(tokenizer, base_texts, args.steer_id_batch_size,
                                           args.steer_id_max_length, device, "identify[flores-en]")
        return f_task - f_base

    def configure(self, delta: torch.Tensor, args) -> Dict:
        """Select A+ = {Delta > tau} in the target layers and switch steering on. Returns a config summary."""
        start, end = args.steer_layers
        if not 1 <= start <= end <= self.num_layers:
            raise ValueError(f"steer_layers {start} {end} invalid for {self.num_layers} layers")
        target = [l for l in range(start - 1, end) if l in self.gates]
        tgt = delta[target]
        for t in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
            logger.info(f"  tau={t:<4}: {int((tgt > t).sum())} experts in target layers")
        selected = {l: (delta[l] > args.steer_tau).nonzero(as_tuple=True)[0].tolist() for l in target}
        selected = {l: ids for l, ids in selected.items() if ids}
        total = sum(len(v) for v in selected.values())
        if total == 0:
            raise RuntimeError(f"no expert has Delta > {args.steer_tau} (max {tgt.max().item():.3f}); lower --steer_tau")
        if args.steering == "hard" and any(len(v) > self.top_k for v in selected.values()):
            logger.warning(f"hard steering forces more than top_k={self.top_k} experts in some layer")
        self.selected = {l: torch.tensor(ids, dtype=torch.long) for l, ids in selected.items()}
        self.method, self.lam, self.mode = args.steering, float(args.steer_lambda), "steer"
        logger.info(f"steering {total} experts: " + ", ".join(f"L{l + 1}:{len(v)}" for l, v in sorted(selected.items())))
        return {"steering": args.steering, "lambda": args.steer_lambda, "tau": args.steer_tau,
                "layers_1idx": list(args.steer_layers), "num_selected_experts": total,
                "selected_experts_1idx": {str(l + 1): v for l, v in sorted(selected.items())}}


def steering_signature(args) -> Dict:
    if args.steering == "none":
        return {"steering": "none"}
    sig = {"steering": args.steering, "tau": args.steer_tau, "layers": list(args.steer_layers),
           "identify": args.steer_identify}
    if args.steering == "soft":
        sig["lambda"] = args.steer_lambda
    return sig


def load_or_compute_delta(controller: MoERouterController, tokenizer, args, tag: str,
                          task_texts_fn: Callable[[], List[str]], device, cache_dir: str,
                          model_id: Optional[str] = None) -> torch.Tensor:
    """Delta for one identification set (`tag` = benchmark name or 'mix'), cached on disk."""
    path = os.path.join(cache_dir, f"delta_{tag}.pt")
    meta = {"model": model_id, "n": args.steer_id_samples, "seed": args.seed, "tag": tag,
            "flores_lang": args.steer_flores_lang}
    if os.path.exists(path):
        blob = torch.load(path, map_location="cpu")
        if blob.get("meta") == meta:
            logger.info(f"cached Delta: {path}")
            return blob["delta"]
    task_texts = task_texts_fn()
    base_texts = load_probe_texts(args.steer_flores_dir, "flores", [args.steer_flores_lang],
                                  args.steer_id_samples, args.seed)[args.steer_flores_lang]
    logger.info(f"identification [{tag}]: {len(task_texts)} English task prompts vs {len(base_texts)} FLORES-en")
    delta = controller.compute_delta(tokenizer, task_texts, base_texts, args, device)
    os.makedirs(cache_dir, exist_ok=True)
    torch.save({"delta": delta, "meta": meta}, path)
    return delta
