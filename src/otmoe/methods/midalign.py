"""Baseline: MidAlign (Liu & Niehues, ACL 2025), adapted to MoE.

Align step = contrastive loss (Eq. 1) between mean-pooled hidden states of English sentences and their
translations at ONE middle layer, negatives = the other pairs of the same mini-batch (paper: 32).
Single fixed anchor (English). Runs alternately with the English task step (see trainer.py).
"""

import argparse
import hashlib
from typing import Dict, List

import torch
import torch.distributed as dist
import torch.nn.functional as F

from otmoe.data.parallel import load_bitext_pairs, source_paths
from otmoe.data.sampler import BalancedStreamPlan, split_sizes
from otmoe.modeling.moe import get_decoder_layers, run_until
from otmoe.training.objective import AlignObjective, TrainContext
from otmoe.utils.common import file_signature, get_logger
from otmoe.utils.dist import cached_build

logger = get_logger(__name__)


def add_midalign_args(parser) -> None:
    g = parser.add_argument_group("MidAlign")
    g.add_argument("--align_data_dir", default="data/processed_alignment")
    g.add_argument("--align_sources", nargs="+", default=["flores", "ntrex", "ted"])
    g.add_argument("--anchor_lang", default="eng_Latn")
    g.add_argument("--align_pairs_per_lang", type=int, default=500,
                   help="random pairs kept per language (paper: a few hundred); <=0 keeps all")
    g.add_argument("--align_batch_size", type=int, default=128, help="pairs per rank per align step")
    g.add_argument("--align_micro_batch_size", type=int, default=32, help="contrastive mini-batch (negatives)")
    g.add_argument("--align_max_length", type=int, default=256)
    g.add_argument("--align_layer", type=int, default=None,
                   help="0-indexed block whose output is aligned (default: middle of the LoRA band)")
    g.add_argument("--align_temperature", type=float, default=1.5, help="paper: 1.5 for Qwen, 0.1 for Llama")
    g.add_argument("--align_loss", default="oneway", choices=["oneway", "symmetric"])
    g.add_argument("--align_global_negatives", action="store_true", default=False,
                   help="all_gather embeddings so negatives span every rank (not in the paper)")
    g.add_argument("--align_lang_balance", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--mask_false_negatives", action=argparse.BooleanOptionalAction, default=True,
                   help="drop in-batch 'negatives' that share the English (or target) sentence with the positive")


def _text_id(text: str) -> int:
    """Rank-independent 56-bit hash of a sentence."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=7).digest(), "big")


def _gather_ids(ids: List[int], device) -> torch.Tensor:
    t = torch.tensor(ids, dtype=torch.int64, device=device)
    if not (dist.is_available() and dist.is_initialized()):
        return t
    out = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(out, t)
    return torch.cat(out)


def _gather_with_grad(x: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return x
    from torch.distributed.nn.functional import all_gather

    return torch.cat(all_gather(x), dim=0)


class MidAlignObjective(AlignObjective):
    name = "midalign"

    def setup(self, ctx: TrainContext) -> None:
        a = ctx.args
        self.ctx, self.args = ctx, a
        if a.align_layer is None:
            a.align_layer = (min(ctx.lora_layers) + max(ctx.lora_layers)) // 2
        if not 0 <= a.align_layer < ctx.moe.num_layers:
            raise ValueError(f"align_layer={a.align_layer} out of range")
        if min(ctx.lora_layers) > a.align_layer:
            logger.warning("every LoRA layer is after align_layer -> the contrastive loss trains nothing")
        self.stop_module = get_decoder_layers(ctx.model)[a.align_layer]

        sig = {"v": 6, "src": a.align_sources, "anchor": a.anchor_lang, "ppl": a.align_pairs_per_lang,
               "seed": a.seed, "files": file_signature(source_paths(a.align_data_dir, a.align_sources))}
        data = cached_build(ctx.cache_path("midalign_pairs", sig), lambda: dict(zip(
            ("pairs", "src"), load_bitext_pairs(a.align_data_dir, a.align_sources, a.anchor_lang,
                                                a.align_pairs_per_lang, a.seed))), ctx.dist)
        self.pairs = data["pairs"]
        if not self.pairs:
            raise RuntimeError("no bitext pair loaded (check align_data_dir / align_sources / anchor_lang)")
        group_ids = None
        if a.align_lang_balance:
            langs = sorted({p[2] for p in self.pairs})
            lmap = {l: i for i, l in enumerate(langs)}
            group_ids = [lmap[p[2]] for p in self.pairs]
        if a.align_batch_size < 2:
            raise ValueError("align_batch_size must be >= 2")
        self.plan = BalancedStreamPlan(len(self.pairs), ctx.dist.world_size, ctx.dist.rank, a.seed,
                                       a.align_batch_size, group_ids)
        logger.info(f"MidAlign: {len(self.pairs)} {a.anchor_lang}-x pairs, layer {a.align_layer} (0-indexed), "
                    f"tau={a.align_temperature}, batch {a.align_batch_size}/rank in mini-batches of "
                    f"{a.align_micro_batch_size}")

    def natural_steps_per_epoch(self) -> int:
        return self.plan.natural_steps_per_epoch()

    def start_epoch(self, epoch: int, n_steps: int) -> None:
        self.batches = self.plan.epoch_batches(epoch, n_steps)

    # ------------------------------------------------------------------------------------- loss
    def _encode(self, texts: List[str]) -> torch.Tensor:
        """Mean-pooled output of block `align_layer` (forward stops right after it)."""
        tok, dev = self.ctx.tokenizer, self.ctx.dist.device
        enc = tok(texts, padding=True, truncation=True, max_length=self.args.align_max_length, return_tensors="pt")
        ids, mask = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        h = run_until(self.ctx.decoder, self.stop_module, input_ids=ids, attention_mask=mask, use_cache=False)
        m = mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1.0)

    def _contrastive(self, eng: List[str], other: List[str]) -> torch.Tensor:
        a = self.args
        n = len(eng)
        pooled = self._encode(list(eng) + list(other))  # one forward for both sides
        a_loc, b_loc = F.normalize(pooled[:n].float(), dim=-1), F.normalize(pooled[n:].float(), dim=-1)
        global_neg = a.align_global_negatives and self.ctx.dist.is_distributed
        if global_neg:
            a_all, b_all, offset = _gather_with_grad(a_loc), _gather_with_grad(b_loc), self.ctx.dist.rank * n
        else:
            a_all, b_all, offset = a_loc, b_loc, 0
        sim_e2o = a_loc @ b_all.t() / a.align_temperature
        sim_o2e = b_loc @ a_all.t() / a.align_temperature if a.align_loss == "symmetric" else None
        target = offset + torch.arange(n, device=sim_e2o.device)
        if a.mask_false_negatives:
            dev = sim_e2o.device
            e_ids, o_ids = [_text_id(t) for t in eng], [_text_id(t) for t in other]
            if global_neg:
                e_all, o_all = _gather_ids(e_ids, dev), _gather_ids(o_ids, dev)
            else:
                e_all, o_all = torch.tensor(e_ids, device=dev), torch.tensor(o_ids, device=dev)
            e_loc, o_loc = e_all[offset:offset + n], o_all[offset:offset + n]
            dup = (e_loc[:, None] == e_all[None, :]) | (o_loc[:, None] == o_all[None, :])
            dup[torch.arange(n, device=dev), target] = False
            sim_e2o = sim_e2o.masked_fill(dup, float("-inf"))
            if sim_o2e is not None:
                sim_o2e = sim_o2e.masked_fill(dup, float("-inf"))
        loss = F.cross_entropy(sim_e2o, target)
        if sim_o2e is not None:
            loss = (loss + F.cross_entropy(sim_o2e, target)) / 2
        return loss

    def step(self, k: int) -> Dict[str, float]:
        batch = [self.pairs[i] for i in self.batches[k].tolist()]
        n, mb = len(batch), self.args.align_micro_batch_size
        n_mb = 1 if (not mb or mb <= 0 or n <= mb) else -(-n // mb)
        total, pos = 0.0, 0
        for size in split_sizes(n, n_mb):
            chunk = batch[pos:pos + size]
            loss = self._contrastive([c[0] for c in chunk], [c[1] for c in chunk])
            (loss * (size / n)).backward()
            total += float(loss.detach()) * size / n
            pos += size
        return {"align_loss": total}

    def describe(self) -> Dict:
        a = self.args
        return {"align_layer": a.align_layer, "temperature": a.align_temperature, "pairs": len(self.pairs)}
