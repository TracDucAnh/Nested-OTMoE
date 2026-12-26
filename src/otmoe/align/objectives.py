"""Alignment objectives of the clean protocol (stage 1).

All arms share `SharedSetObjective`: same alignment items in the same order (same seed), same items per step,
same OOM-safe gradient accumulation, and the same load-balancing term (coefficient --lambda_lb, computed on the
router logits of every MoE layer for the forward pass that contains the target-language sentence). Each subclass
only implements the loss of its paper. Faithfulness notes and deliberate deviations are in docs/CLEAN_PROTOCOL.md.
"""

import argparse
import contextlib
import hashlib
import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from otmoe.align.data import ENGLISH, load_alignment_set
from otmoe.data.sampler import BalancedStreamPlan
from otmoe.methods.nested_otmoe.ot import entropic_ot, uniform_marginals
from otmoe.modeling.moe import (RouterTap, compute_load_balancing_loss, default_middle_band,
                                get_decoder_layers, run_until)
from otmoe.training.objective import AlignObjective, TrainContext, accumulate_with_oom_retry
from otmoe.utils.common import get_logger, parse_layers
from otmoe.xtreme.languages import FLORES_TO_ISO, LANG_NAMES

logger = get_logger(__name__)

PLAN_STREAM_TAG = 7  # identical item order for every arm


def _add(parser: argparse.ArgumentParser, *names, **kw) -> None:
    """add_argument unless an earlier group (e.g. the Nested-OTMoE one) already defines the option."""
    if any(n in parser._option_string_actions for n in names):
        return
    parser.add_argument(*names, **kw)


def add_common_align_args(parser: argparse.ArgumentParser) -> None:
    _add(parser, "--align_set", required=True, help="shared alignment set (scripts/data/prepare_alignment_set.py)")
    _add(parser, "--middle_band", default=None, help="0-indexed middle band M (routing-level methods); default [L/3, 2L/3)")
    _add(parser, "--align_batch_size", type=int, default=64, help="alignment items per rank per step")
    _add(parser, "--align_micro_batch_size", type=int, default=32)
    _add(parser, "--align_min_micro_batch_size", type=int, default=1)
    _add(parser, "--align_max_length", type=int, default=128)
    _add(parser, "--lambda_lb", type=float, default=None, help="load-balancing weight (default --lb_loss_coef)")
    g = parser.add_argument_group("baseline hyper-parameters (paper defaults)")
    g.add_argument("--afp_layer", type=int, default=0, help="block after the embeddings (paper: first layer)")
    g.add_argument("--afp_temperature", type=float, default=0.05)
    g.add_argument("--afp_alpha", type=float, default=1.5, help="weight of cross-lingual instruction following")
    g.add_argument("--afp_pooling", default="last", choices=["last", "mean"],
                   help="sentence representation of L_MCL: last token (released script, POOLER=last-1) or mean")
    g.add_argument("--afp_change_prob", type=float, default=0.5,
                   help="CIF: probability that the pair is reversed (target-language input, answer in English); "
                        "released generate_sup_data.py, change_probability")
    g.add_argument("--afp_negatives", type=int, default=127,
                   help="negatives per anchor of L_MCL = in-batch + a MoCo-style queue of recent keys; paper: in-batch "
                        "over a global batch of 128 (code all-gathers across 8 GPUs) -> 127. 0 = in-batch only")
    g.add_argument("--sara_lambda_js", type=float, default=1.5, help="SARA Sec. 4.3")
    # Dinh et al. (2026), released main configuration (README / optimal_transport/Llama3-8B-OT-eng-reg.py)
    g.add_argument("--hidden_ot_layers", default=None, help="0-indexed blocks (default [L/4, 3L/4) as the paper)")
    g.add_argument("--hidden_ot_eps", type=float, default=0.1)
    g.add_argument("--hidden_ot_iters", type=int, default=100)
    g.add_argument("--hidden_ot_lambda_ot", type=float, default=10.0)
    g.add_argument("--hidden_ot_lambda_reg", type=float, default=50.0, help="English regularization L_Reg")
    g.add_argument("--hidden_ot_lm", type=float, default=1.0, help="LM loss on the target sentence")
    g.add_argument("--hidden_ot_bos_eos", action=argparse.BooleanOptionalAction, default=True,
                   help="encode every sentence as BOS + text + EOS, as the released dataloader (_encode)")
    g.add_argument("--hidden_ot_mean_layer", action=argparse.BooleanOptionalAction, default=False,
                   help="plain mean over layers instead of the learned softmax layer weights")
    g.add_argument("--router_align_layers", default=None,
                   help="0-indexed MoE layers of the routing KL (default: the released Marco-Nano range 6-18 of 28 "
                        "layers, scaled to the backbone's depth)")
    g.add_argument("--router_align_alpha", type=float, default=0.1,
                   help="released Marco-Nano setting (-a 0.1); the KL weight is 200 * alpha as in their trainer")


def _text_id(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=7).digest(), "big")


class SharedSetObjective(AlignObjective):
    METRICS: Tuple[str, ...] = ()

    def setup(self, ctx: TrainContext) -> None:
        a = ctx.args
        self.ctx, self.args, self.info = ctx, a, ctx.dist
        self.params = [p for p in ctx.model.parameters() if p.requires_grad]
        data = load_alignment_set(a.align_set)
        self.records, self.items = data["records"], data["items"]
        self.set_languages = data["manifest"]["languages"]
        L = ctx.moe.num_layers
        self.band = [l for l in (parse_layers(a.middle_band, L) or default_middle_band(L)) if l in ctx.gates]
        self.moe_layers = sorted(ctx.gates)
        self.mid_layer = (L - 1) // 2
        self.lambda_lb = a.lb_loss_coef if a.lambda_lb is None else a.lambda_lb
        self.plan = BalancedStreamPlan(len(self.items), ctx.dist.world_size, ctx.dist.rank, a.seed,
                                       a.align_batch_size, None, stream_tag=PLAN_STREAM_TAG)
        self.setup_method()
        logger.info(f"{self.name}: {len(self.items)} items, band M={self.band}, lambda_lb={self.lambda_lb}")

    def setup_method(self) -> None:
        pass

    def natural_steps_per_epoch(self) -> int:
        return self.plan.natural_steps_per_epoch()

    def start_epoch(self, epoch: int, n_steps: int) -> None:
        self.batches = self.plan.epoch_batches(epoch, n_steps)

    # memory probe (training/objective.py AlignObjective.fit_memory): the longest English + target pairs
    def worst_case_items(self, m):
        from otmoe.training.objective import heaviest_items

        pairs = [(self.records[ri], t) for ri, t in self.items]
        return heaviest_items(pairs, self.ctx.tokenizer, 2 * self.args.align_max_length, m,
                              lambda it: [it[0][ENGLISH], it[0][it[1]]])

    def micro_loss(self, chunk):
        return self.loss(chunk)[0]

    def step(self, k: int) -> Dict[str, float]:
        items = [(self.records[self.items[i][0]], self.items[i][1]) for i in self.batches[k].tolist()]
        m = accumulate_with_oom_retry(items, self.args.align_micro_batch_size, self.params, self.loss,
                                      self.METRICS, self.args.align_min_micro_batch_size, on_retry=self.on_oom_retry)
        if 0 < m["micro_batch_size"] < min(self.args.align_micro_batch_size, len(items)):
            # an OOM happened: keep the smaller micro-batch instead of failing again on every step
            self.args.align_micro_batch_size = int(m["micro_batch_size"])
            logger.warning(f"{self.name}: micro-batch lowered to {self.args.align_micro_batch_size} for the rest of the run")
        return m

    def on_oom_retry(self) -> None:
        """Called when an OOM makes the whole step run again (see accumulate_with_oom_retry)."""

    def loss(self, items: Sequence[Tuple[dict, str]]):
        raise NotImplementedError

    # ---------------------------------------------------------------------------------- helpers
    def encode(self, texts: List[str], max_length: int = None):
        enc = self.ctx.tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True,
                                 max_length=max_length or self.args.align_max_length)
        return enc["input_ids"].to(self.info.device), enc["attention_mask"].to(self.info.device)

    def hidden_at(self, ids, mask, layer: int):
        """= forward(..., hidden_states=True).hidden_states[layer + 1] (output of block `layer`), without running the
        blocks above it: same values and gradients, a fraction of the compute when `layer` is low."""
        if layer >= self.ctx.moe.num_layers - 1:            # the last entry of hidden_states is after the final norm
            return self.forward(ids, mask, hidden_states=True)[0].hidden_states[layer + 1]
        return run_until(self.ctx.decoder, get_decoder_layers(self.ctx.model)[layer],
                         input_ids=ids, attention_mask=mask, use_cache=False)

    def forward(self, ids, mask, tap_layers=(), hidden_states=False):
        with RouterTap(self.ctx.gates, tap_layers) as tap:
            out = self.ctx.decoder(input_ids=ids, attention_mask=mask, use_cache=False,
                                   output_hidden_states=hidden_states)
        return out, tap

    @contextlib.contextmanager
    def reference(self):
        """The frozen model of this stage (alignment adapters disabled), without gradient."""
        model = self.ctx.model
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad(), model.disable_adapter():
                yield
        finally:
            model.train(was_training)

    def lm_loss(self, hidden, ids, mask, label_mask=None):
        tmask = (mask[:, 1:] * mask[:, :-1]).bool()
        if label_mask is not None:
            tmask = tmask & label_mask[:, 1:].bool()
        if not tmask.any():
            return torch.zeros((), device=self.info.device)
        logits = self.ctx.lm_head(hidden[:, :-1][tmask]).float()
        return F.cross_entropy(logits, ids[:, 1:][tmask].to(logits.device))

    def lb_loss(self, tap, mask):
        if not self.lambda_lb:
            return torch.zeros((), device=self.info.device)
        return compute_load_balancing_loss([tap.logits[l] for l in self.moe_layers], mask,
                                           self.ctx.moe.num_experts, self.ctx.moe.top_k).to(self.info.device)

    @staticmethod
    def mean_pool(h, mask):
        m = mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1.0)

    @staticmethod
    def last_pool(h, mask):
        """State of the last non-padding token (any padding side)."""
        pos = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
        last = torch.where(mask.bool(), pos, torch.full_like(pos, -1)).max(dim=1).values.clamp(min=0)
        return h[torch.arange(h.shape[0], device=h.device), last]

    def pool(self, h, mask):
        return self.last_pool(h, mask) if getattr(self, "pooling", "mean") == "last" else self.mean_pool(h, mask)

    def info_nce(self, query, key, q_texts, k_texts, temperature, queue=None, return_extra=False):
        """One-way InfoNCE (query i vs every key of the micro-batch, plus the keys of `queue` if given); negatives
        that share the query or the key sentence with the positive are masked (the shared set reuses records across
        targets: a queued key of the same English record is a translation of the query, not a negative).

        queue = (keys [K, d] L2-normalised and detached, key text ids [K], query text ids [K])."""
        q, k = F.normalize(query.float(), dim=-1), F.normalize(key.float(), dim=-1)
        sim = q @ k.t() / temperature
        n = sim.shape[0]
        dev = sim.device
        qi = torch.tensor([_text_id(t) for t in q_texts], device=dev)
        ki = torch.tensor([_text_id(t) for t in k_texts], device=dev)
        dup = (qi[:, None] == qi[None, :]) | (ki[:, None] == ki[None, :])
        dup[torch.arange(n, device=dev), torch.arange(n, device=dev)] = False
        logits = sim.masked_fill(dup, float("-inf"))
        if queue is not None and queue[0].shape[0]:
            qk, qki, qqi = queue
            bad = (qki[None, :] == ki[:, None]) | (qqi[None, :] == qi[:, None])
            logits = torch.cat([logits, (q @ qk.t() / temperature).masked_fill(bad, float("-inf"))], dim=1)
        loss = F.cross_entropy(logits, torch.arange(n, device=dev))
        if return_extra:
            return loss, {"keys": k.detach(), "key_ids": ki, "query_ids": qi,
                          "negatives": float(torch.isfinite(logits).sum(1).float().mean()) - 1.0}
        return loss


# ------------------------------------------------------------------------------------------------ arms
class CPTObjective(SharedSetObjective):
    """Reference arm: causal LM on the same target-language sentences (no alignment term)."""
    name = "cpt"
    METRICS = ("lm_loss", "lb_loss")

    def loss(self, items):
        ids, mask = self.encode([rec[t] for rec, t in items])
        out, tap = self.forward(ids, mask, self.moe_layers)
        lm, lb = self.lm_loss(out.last_hidden_state, ids, mask), self.lb_loss(tap, mask)
        return lm + self.lambda_lb * lb, {"lm_loss": lm.detach(), "lb_loss": lb.detach()}


class _PairContrastive(SharedSetObjective):
    """Contrastive term (AFP's L_MCL): InfoNCE between mean-pooled states of block `layer` of the English and the
    target sentences; LB on the routing of the target sentences.

    The target sentences need a full forward (the LB term uses every MoE layer). The English sentences only enter
    the loss through block `layer`, so their forward stops there (AFP: block 0 -> ~1/L of a full forward + backward).
    Same loss and gradients as one full forward over [English; target]
    (tests/test_align_speed.py), much less compute."""
    METRICS = ("align_loss", "lb_loss")
    layer: int = 0
    temperature: float = 1.0
    n_negatives: int = 0                     # 0: in-batch negatives only; else in-batch + queue, fixed in total
    enqueue: bool = True                     # off during the memory probe (its items must not enter the queue)

    def setup_queue(self, n_negatives: int):
        self.n_negatives = max(0, int(n_negatives))
        self.queue = []                      # FIFO of (keys, key ids, query ids), newest last

    def step(self, k: int) -> Dict[str, float]:
        self._queue_at_step_start = list(getattr(self, "queue", []))
        return super().step(k)

    def on_oom_retry(self) -> None:
        """The redone step starts from the queue of the start of the step: the keys of the aborted attempt are
        neither queued twice nor used as negatives of their own step."""
        if getattr(self, "n_negatives", 0):
            self.queue = list(self._queue_at_step_start)

    def queued(self, n_in_batch: int):
        """The most recent max(0, n_negatives - (n - 1)) keys: negatives per anchor stay n_negatives whatever the
        micro-batch (an OOM-lowered micro-batch no longer changes the number of negatives)."""
        want = self.n_negatives - (n_in_batch - 1)
        if not self.n_negatives or want <= 0 or not getattr(self, "queue", None):
            return None
        keys, kid, qid = (torch.cat([e[i] for e in self.queue]) for i in range(3))
        return keys[-want:], kid[-want:], qid[-want:]

    def push(self, extra):
        if not self.n_negatives or not self.enqueue:
            return
        self.queue.append((extra["keys"], extra["key_ids"], extra["query_ids"]))
        while sum(e[0].shape[0] for e in self.queue) - self.queue[0][0].shape[0] >= self.n_negatives:
            self.queue.pop(0)                # keep just enough recent keys for any micro-batch size

    def contrastive(self, items):
        en, xs = [rec[ENGLISH] for rec, _ in items], [rec[t] for rec, t in items]
        x_ids, x_mask = self.encode(xs)
        out, tap = self.forward(x_ids, x_mask, self.moe_layers, hidden_states=True)
        h_x = out.hidden_states[self.layer + 1]                             # hidden_states[i+1] = block i output
        en_ids, en_mask = self.encode(en)
        h_en = self.hidden_at(en_ids, en_mask, self.layer)
        loss, extra = self.info_nce(self.pool(h_en, en_mask), self.pool(h_x, x_mask), en, xs,
                                    self.temperature, queue=self.queued(len(items)), return_extra=True)
        self.push(extra)                                                    # after use: never its own negative
        self.last_negatives = extra["negatives"]
        return loss, self.lb_loss(tap, x_mask)                              # LB on the target sentences

    def micro_loss(self, chunk):
        self.enqueue = False
        try:
            return self.loss(chunk)[0]
        finally:
            self.enqueue = True


class AFPObjective(_PairContrastive):
    """Li et al. (NAACL 2024): L_MCL (InfoNCE on the first layer after the embeddings, cosine, tau=0.05, one way
    English -> target, sentence = its LAST token, the released script's POOLER="last-1") + alpha * L_CIF
    ("<input> Answer in <language>: <output>", the released CIF_NOIN format, loss on the output only; the pair is
    reversed -- target-language input, answer in English -- with probability 0.5, `change_probability`).
    The shared set has no instruction data, so the CIF "instruction" is the parallel sentence itself and the
    same-language case (p_src, a copy task here) is not used: docs/CLEAN_PROTOCOL.md section 11.

    Negatives: the paper's batch is 128 and its code (github.com/chongli17/CrossLingualAlignment, cl_forward)
    all-gathers the embeddings of every GPU, i.e. 127 negatives per anchor. Our micro-batch is 32 (protocol), so
    the missing negatives come from a MoCo-style FIFO queue of the target keys of the latest micro-batches (detached;
    at most ~2 optimizer steps old, so no momentum encoder is needed). In-batch keys keep their gradient, as in AFP."""
    name = "afp"
    METRICS = ("align_loss", "cif_loss", "lb_loss", "mcl_negatives")

    def setup_method(self):
        self.layer, self.temperature = self.args.afp_layer, self.args.afp_temperature
        self.pooling = self.args.afp_pooling
        self.setup_queue(self.args.afp_negatives)

    def reversed_pair(self, rec, t) -> bool:
        """Fixed per (record, target, seed): the same item gets the same direction in every epoch and run."""
        key = f"{self.args.seed}|{t}|{rec[ENGLISH]}".encode("utf-8")
        return int(hashlib.sha1(key).hexdigest()[:8], 16) / 2 ** 32 < self.args.afp_change_prob

    def loss(self, items):
        mcl, lb = self.contrastive(items)
        tok = self.ctx.tokenizer
        prompts, full = [], []
        for rec, t in items:
            src, out_lang = (t, ENGLISH) if self.reversed_pair(rec, t) else (ENGLISH, t)
            name = LANG_NAMES.get(FLORES_TO_ISO.get(out_lang, ""), out_lang)
            prompts.append(f"{rec[src]} Answer in {name}:")
            full.append(f"{prompts[-1]} {rec[out_lang]}{tok.eos_token or ''}")
        ids, mask = self.encode(full, max_length=2 * self.args.align_max_length)
        p_len = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        label = torch.zeros_like(mask)
        for i, pl in enumerate(p_len):
            label[i, pl:] = 1
        out, _ = self.forward(ids, mask)
        cif = self.lm_loss(out.last_hidden_state, ids, mask, label * mask)
        total = mcl + self.args.afp_alpha * cif + self.lambda_lb * lb
        return total, {"align_loss": mcl.detach(), "cif_loss": cif.detach(), "lb_loss": lb.detach(),
                       "mcl_negatives": torch.tensor(self.last_negatives)}


class SARAObjective(SharedSetObjective):
    """Dong et al. (Findings ACL 2026): L = CE + lambda_LB L_LB + lambda_JS L_JS, where L_JS is the JS divergence
    between the English routing prior (dense softmax, token-averaged with the padding mask, computed by the frozen
    model = 'offline') and the target-language routing profile, averaged over the middle layers."""
    name = "sara"
    METRICS = ("lm_loss", "js_loss", "lb_loss")

    @staticmethod
    def profile(tap, layers, mask):
        B, T = mask.shape
        m = mask.unsqueeze(-1).float()
        out = {}
        for l in layers:
            p = F.softmax(tap.logits[l].float(), dim=-1).view(B, T, -1)
            out[l] = (p * m).sum(1) / m.sum(1).clamp(min=1.0)
        return out

    def loss(self, items):
        en_ids, en_mask = self.encode([rec[ENGLISH] for rec, _ in items])
        with self.reference():
            _, en_tap = self.forward(en_ids, en_mask, self.band)
            prior = self.profile(en_tap, self.band, en_mask)
        ids, mask = self.encode([rec[t] for rec, t in items])
        out, tap = self.forward(ids, mask, self.moe_layers)
        q = self.profile(tap, self.band, mask)
        js = 0.0
        for l in self.band:
            p, ql = prior[l].clamp_min(1e-12), q[l].clamp_min(1e-12)
            m = 0.5 * (p + ql)
            js = js + 0.5 * (p * (p / m).log()).sum(-1) + 0.5 * (ql * (ql / m).log()).sum(-1)
        js = (js / len(self.band)).mean()
        lm, lb = self.lm_loss(out.last_hidden_state, ids, mask), self.lb_loss(tap, mask)
        total = lm + self.lambda_lb * lb + self.args.sara_lambda_js * js
        return total, {"lm_loss": lm.detach(), "js_loss": js.detach(), "lb_loss": lb.detach()}


def hidden_ot_sinkhorn(C: torch.Tensor, eps: float, n_iters: int) -> torch.Tensor:
    """Log-domain Sinkhorn of Dinh et al. (2026), released code (optimal_transport/Llama3-8B-OT-eng-reg.py,
    `_sinkhorn_log_batched_inner`), verbatim: uniform marginals over the PADDED lengths (padding pairs cost 2, so
    padding absorbs mass at the maximal cost), fp32, and the plan keeps its gradient (it is not detached)."""
    C = C.float()
    B, m, n = C.shape
    log_a = torch.full((B, m), -math.log(m), dtype=C.dtype, device=C.device)
    log_b = torch.full((B, n), -math.log(n), dtype=C.dtype, device=C.device)
    f = torch.zeros(B, m, dtype=C.dtype, device=C.device)
    g = torch.zeros(B, n, dtype=C.dtype, device=C.device)
    for _ in range(n_iters):
        f = eps * log_a - eps * torch.logsumexp((g.unsqueeze(1) - C) / eps, dim=2)
        g = eps * log_b - eps * torch.logsumexp((f.unsqueeze(2) - C) / eps, dim=1)
    return torch.exp((f.unsqueeze(2) + g.unsqueeze(1) - C) / eps)


def default_hidden_ot_layers(num_layers: int) -> List[int]:
    """[floor(L/4), floor(3L/4)) of the released code (`--middle_layers auto`): 32 layers -> 8..23."""
    return list(range(num_layers // 4, (3 * num_layers) // 4))


class HiddenOTObjective(SharedSetObjective):
    """Dinh et al. (EMNLP 2026), "Transporting Concepts Across Languages: Optimal Transport Toward English-Level
    Performance in Multilingual LLMs"; code github.com/TracDucAnh/Multilingual-Optimal-Transport, main Stage-2 script
    optimal_transport/Llama3-8B-OT-eng-reg.py (its README configuration), reproduced term by term:

        L = L_LM + lambda_OT * L_OT + lambda_Reg * L_Reg   (+ lambda_LB * LB: MoE backbone, as every arm)

    Three forwards per step: English with the alignment adapter OFF (frozen anchor h_en_frz, no gradient), English
    with it ON (h_en_lora), target with it ON (h_tgt, logits, routing).
      L_LM   causal LM loss on the target sentence (every token).
      L_OT   per layer l of M = [L/4, 3L/4): cost C = clamp(1 - cos(h_tgt_i, h_en_frz_j), 0, 2) (the released
             "attention-weighted pooling" scales each token and then L2-normalises it per token, so the cost is the
             plain cosine cost on the valid tokens), padding pairs cost 2; Sinkhorn eps = 0.1, 100 iterations,
             plan with gradient; value sum_ij C_ij T_ij over valid pairs, mean over the batch.
      L_Reg  per layer: sum over hidden dims of (h_en_lora - h_en_frz)^2, mean over the valid English tokens and the
             batch (Alqahtani et al., 2021, eq. 2).
      Layers are combined by learnable softmax weights shared by L_OT and L_Reg (`--mean_layer false`, the main
      configuration), trained with 10x the learning rate and no weight decay.
      Sentences are encoded as BOS + text + EOS whatever the tokenizer adds by default, truncated in the text, right
      padding (released dataloader/alignment_dataloader.py, `_encode`): BOS and EOS enter L_LM, L_OT and L_Reg.
    lambda_OT = 10, lambda_Reg = 50 (README). Protocol deviations (docs/CLEAN_PROTOCOL.md section 11): align BEFORE
    the task fine-tuning (the paper fine-tunes first), the shared LoRA / budget / data of every arm."""
    name = "hidden_ot"
    METRICS = ("lm_loss", "ot_loss", "reg_loss", "lb_loss", "layer_weight_max")

    def setup_method(self):
        a = self.args
        L = self.ctx.moe.num_layers
        self.ot_layers = parse_layers(a.hidden_ot_layers, L) or default_hidden_ot_layers(L)
        self.layer_logits = torch.nn.Parameter(torch.zeros(len(self.ot_layers), device=self.info.device))
        if a.hidden_ot_mean_layer:
            self.layer_logits.requires_grad_(False)
        else:
            self.params = self.params + [self.layer_logits]     # zeroed / accumulated with the model's grads
        logger.info(f"hidden_ot: layers {self.ot_layers}, lambda_OT {a.hidden_ot_lambda_ot:g}, lambda_Reg "
                    f"{a.hidden_ot_lambda_reg:g}, lambda_LM {a.hidden_ot_lm:g}, eps {a.hidden_ot_eps:g}, "
                    f"{a.hidden_ot_iters} iterations, layer weights {'mean' if a.hidden_ot_mean_layer else 'learned'}")

    def extra_param_groups(self):
        if self.args.hidden_ot_mean_layer:
            return []
        return [{"params": [self.layer_logits], "lr_scale": 10.0, "weight_decay": 0.0}]

    def extra_state(self):
        return {"layer_logits": self.layer_logits.detach().cpu()}

    def load_extra_state(self, state):
        if state and "layer_logits" in state:
            with torch.no_grad():
                self.layer_logits.copy_(state["layer_logits"].to(self.layer_logits.device))

    def encode(self, texts: List[str], max_length: int = None):
        if not self.args.hidden_ot_bos_eos:
            return super().encode(texts, max_length)
        tok = self.ctx.tokenizer
        bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
        eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
        keep = (max_length or self.args.align_max_length) - len(bos) - len(eos)
        seqs = [bos + tok.encode(t, add_special_tokens=False)[:keep] + eos for t in texts]
        pad = tok.pad_token_id if tok.pad_token_id is not None else (eos[0] if eos else 0)
        ids = torch.full((len(seqs), max(map(len, seqs))), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, seq in enumerate(seqs):
            ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, :len(seq)] = 1
        return ids.to(self.info.device), mask.to(self.info.device)

    def combine(self, per_layer: List[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(per_layer)
        if self.args.hidden_ot_mean_layer:
            return stacked.mean()
        return (F.softmax(self.layer_logits, dim=0) * stacked).sum()

    def loss(self, items):
        a = self.args
        en_ids, en_mask = self.encode([rec[ENGLISH] for rec, _ in items])
        with self.reference():                                   # pass 1: English, adapter off, no gradient
            out = self.forward(en_ids, en_mask, hidden_states=True)[0]
            en_frz = {l: out.hidden_states[l + 1].float() for l in self.ot_layers}
            del out
        out_en = self.forward(en_ids, en_mask, hidden_states=True)[0]          # pass 2: English, adapter on
        ids, mask = self.encode([rec[t] for rec, t in items])
        out, tap = self.forward(ids, mask, self.moe_layers, hidden_states=True)  # pass 3: target, adapter on

        tm, em = mask.float(), en_mask.float()
        valid = tm.unsqueeze(2) * em.unsqueeze(1)
        ot_l, reg_l = [], []
        for l in self.ot_layers:
            h_t = F.normalize(out.hidden_states[l + 1].float() * tm.unsqueeze(-1), dim=-1)
            h_e = F.normalize(en_frz[l] * em.unsqueeze(-1), dim=-1)
            C = (1.0 - h_t @ h_e.transpose(1, 2)).clamp(0.0, 2.0)
            T = hidden_ot_sinkhorn(C * valid + (1.0 - valid) * 2.0, a.hidden_ot_eps, a.hidden_ot_iters)
            ot_l.append((C * T * valid).sum(dim=(1, 2)).mean())
            d = ((out_en.hidden_states[l + 1].float() - en_frz[l]) ** 2).sum(-1)          # [B, Ten]
            reg_l.append(((d * em).sum(1) / em.sum(1).clamp(min=1.0)).mean())
        ot, reg = self.combine(ot_l), self.combine(reg_l)
        lm, lb = self.lm_loss(out.last_hidden_state, ids, mask), self.lb_loss(tap, mask)
        total = a.hidden_ot_lm * lm + a.hidden_ot_lambda_ot * ot + a.hidden_ot_lambda_reg * reg + self.lambda_lb * lb
        wmax = F.softmax(self.layer_logits.detach(), dim=0).max()
        return total, {"lm_loss": lm.detach(), "ot_loss": ot.detach(), "reg_loss": reg.detach(),
                       "lb_loss": lb.detach(), "layer_weight_max": wmax}


def default_router_align_layers(num_layers: int) -> List[int]:
    """The layer range released by Bandarkar et al. (2026) for Marco-Nano (`-y 7 -x 19`, 1-indexed inclusive ->
    0-indexed 6..18 of 28 layers), scaled to the backbone depth: 28 -> 6..18, 32 -> 7..21, 24 -> 5..15."""
    lo, hi = round(6 * num_layers / 28), round(18 * num_layers / 28)
    return list(range(lo, hi + 1))


class RouterAlignObjective(SharedSetObjective):
    """Bandarkar et al. (2026), "Cross-Lingual Alignment for Decoder-Only Models using MoE Routers" (arXiv
    2610.01921; code github.com/lucasbandarkar/xl_moe_alignment, contrastive_training/contrastive_trainer.py).

        L = LM(target) + 200 * alpha * mean_{l in M} KL(p_en,l || p_t,l)   (+ lambda_LB * LB, shared by every arm)

    p_.,l = mean over the non-padding tokens of the dense softmax of the router logits of layer l, renormalised;
    KL as F.kl_div(log(p_t + 1e-9), p_en, reduction="batchmean"), averaged over the layers of M. As in the released
    code, gradients flow through BOTH sentences, and the English forward stops after the last layer of M (their
    split forward drops the source tokens there): same loss, less compute."""
    name = "router_align"
    METRICS = ("lm_loss", "kl_loss", "lb_loss")

    def setup_method(self):
        a = self.args
        L = self.ctx.moe.num_layers
        layers = parse_layers(a.router_align_layers, L) or default_router_align_layers(L)
        self.ra_layers = [l for l in layers if l in self.ctx.gates]
        if not self.ra_layers:
            raise ValueError(f"router_align: no MoE layer in {layers}")
        self.coef = 200.0 * a.router_align_alpha
        logger.info(f"router_align: layers {self.ra_layers}, KL weight {self.coef:g}")

    @staticmethod
    def profile(tap, layer, mask):
        """[B, E]: token mean (padding masked) of the dense router softmax, renormalised (released code)."""
        B, T = mask.shape
        p = F.softmax(tap.logits[layer].float(), dim=-1).view(B, T, -1)
        m = mask.unsqueeze(-1).float()
        agg = (p * m).sum(1) / m.sum(1).clamp(min=1.0)
        return agg / (agg.sum(-1, keepdim=True) + 1e-9)

    def routing_kl(self, en_tap, en_mask, tap, mask):
        per_layer = [F.kl_div(torch.log(self.profile(tap, l, mask) + 1e-9), self.profile(en_tap, l, en_mask),
                              reduction="batchmean") for l in self.ra_layers]
        return torch.stack(per_layer).mean()

    def loss(self, items):
        ids, mask = self.encode([rec[t] for rec, t in items])
        out, tap = self.forward(ids, mask, self.moe_layers)           # LM + LB + routing of the target sentences
        en_ids, en_mask = self.encode([rec[ENGLISH] for rec, _ in items])
        with RouterTap(self.ctx.gates, self.ra_layers, stop_after=max(self.ra_layers)) as en_tap:
            self.ctx.decoder(input_ids=en_ids, attention_mask=en_mask, use_cache=False)
        kl = self.routing_kl(en_tap, en_mask, tap, mask)
        lm, lb = self.lm_loss(out.last_hidden_state, ids, mask), self.lb_loss(tap, mask)
        total = lm + self.coef * kl + self.lambda_lb * lb
        return total, {"lm_loss": lm.detach(), "kl_loss": kl.detach(), "lb_loss": lb.detach()}


def build_align_objective(method: str):
    if method == "nested_otmoe":
        from otmoe.methods.nested_otmoe import NestedOTMoEObjective

        obj = NestedOTMoEObjective()
        obj.name = method
        return obj
    return {"cpt": CPTObjective, "afp": AFPObjective, "sara": SARAObjective, "router_align": RouterAlignObjective,
            "hidden_ot": HiddenOTObjective}[method]()
