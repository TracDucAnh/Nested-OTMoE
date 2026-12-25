"""Nested-OTMoE align step (Step 2, micro level) + the Step 0/1 discovery it depends on.

N-way role rotation: the align pool is every (tuple, target language t) pair of the N-way corpus, so each
language of a tuple takes the target role in turn and the other languages of the same tuple are candidate
anchors. Per item, only the significant anchors S(t) present in the tuple are used (renormalized w_x(t)).

For a target sentence u^t and anchor sentence u^x, at every layer l in M:
    q_k = g^l(h_{u^t,k}),  q'_k' = g^l(h_{u^x,k'})        (router softmax, E-dim)
    kappa^l(k, k') = q_k^T C^l q'_k' - 1/2 q_k^T C^l q_k - 1/2 q'_k'^T C^l q'_k'      (micro_cost centered)
                   = 1/2 || mu(q_k) - mu(q'_k') ||^2,   mu(q) = sum_e q_e r_e / ||r_e||  (C^l = 1 - cos of the rows r_e)
    It is 0 iff the two routing decisions coincide (up to the router geometry). The raw expected cost q^T C q'
    (micro_cost raw, v1) is linear in q, so its minimum is a one-hot routing, not q = q': it rewards collapsing
    onto the expert closest to the teacher instead of matching the teacher. The subtracted terms only depend on
    k or on k', so the OT plan is the same; only the value (and the gradient w.r.t. q) changes.
    gamma* = argmin_gamma <kappa^l, gamma> - eps H(gamma) + rho KL(gamma || gamma0)   (uniform token marginals)
    L^l_OT(t, x) = <kappa^l, gamma*>
gamma* is computed without gradient (envelope theorem: d/dkappa of the OT value is gamma*); anchors are the
teacher (no gradient through q', `--detach_anchor`). Per item:
    L_OT(t) = trust(t) * sum_{l in M} sum_{x in S(t)} w_x(t) L^l_OT(t, x)
and the align-step loss is  lambda_lm * L_LM(target side) + lambda_lb * L_LB + lambda_ot * mean_items L_OT(t).
w(t), A(t), S(t) are constants (stop-gradient), recomputed every `--refresh_every` optimizer steps.
"""

import argparse
import contextlib
import os
from dataclasses import asdict
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from otmoe.data.parallel import canonical_lang, load_nway_records, load_probe_texts, probe_texts_from_records, source_paths
from otmoe.data.sampler import BalancedStreamPlan
from otmoe.methods.nested_otmoe.macro import MacroConfig, Mixture, macro_stage
from otmoe.methods.nested_otmoe.ot import diagonal_log_prior, entropic_ot, uniform_marginals
from otmoe.methods.nested_otmoe.probing import ProbeResult, expert_cost, probe_languages
from otmoe.modeling.moe import RouterTap, compute_load_balancing_loss
from otmoe.training.objective import AlignObjective, TrainContext, accumulate_with_oom_retry
from otmoe.utils.common import file_signature, get_logger, parse_layers
from otmoe.utils.dist import DistInfo, all_gather_objects, cached_build

logger = get_logger(__name__)
ENGLISH = "eng_Latn"   # reference language of the parallel-normalized perplexity (ppl_unit parallel)

DEFAULT_LANGUAGES = [
    "eng_Latn", "zho_Hans", "fra_Latn", "deu_Latn", "spa_Latn", "rus_Cyrl", "arb_Arab", "hin_Deva", "vie_Latn",
    "tha_Thai", "tur_Latn", "ell_Grek", "bul_Cyrl", "swh_Latn", "urd_Arab", "ron_Latn", "jpn_Jpan", "kor_Hang",
    "ind_Latn", "ita_Latn", "por_Latn", "ben_Beng", "yor_Latn", "nld_Latn",
]


def add_discovery_args(parser: argparse.ArgumentParser) -> None:
    """Step 0 + 1 (shared by scripts/train.py and scripts/probe.py)."""
    g = parser.add_argument_group("Nested-OTMoE: Step 0/1 (probing, dissimilarity, mixture)")
    g.add_argument("--languages", nargs="+", default=DEFAULT_LANGUAGES, help="language set Lambda (FLORES codes)")
    g.add_argument("--ot_layers", default=None, help="0-indexed middle band M for OT (default: the LoRA band)")
    g.add_argument("--align_data_dir", default="data/processed_alignment")
    g.add_argument("--probe_source", default="flores", help="N-way source of the unlabeled probe sentences")
    g.add_argument("--probe_samples", type=int, default=200, help="probe sentences per language")
    g.add_argument("--probe_batch_size", type=int, default=16)
    g.add_argument("--probe_max_length", type=int, default=256)
    g.add_argument("--anchor_rule", default="competence", choices=["competence", "entropy"],
                   help="who may teach whom (macro.py): competence = least competent quarter never teaches and a "
                        "teacher is more competent than its target (v2); entropy = low routing entropy (v1)")
    g.add_argument("--ppl_unit", default="parallel", choices=["parallel", "token", "char"],
                   help="log PPL per English token of the parallel content (parallel), per token, or per character")
    g.add_argument("--expert_repr", default="router", choices=["router", "centroid"],
                   help="mu_e for C^l: router weight rows, or routing-weighted mean hidden state of expert e")
    g.add_argument("--alpha", type=float, default=0.0, help="weight of routing entropy in the competence score")
    g.add_argument("--beta", type=float, default=1.0)
    g.add_argument("--eta_quantile", type=float, default=0.75)
    g.add_argument("--tau0", type=float, default=1.0)
    g.add_argument("--tau_min", type=float, default=0.1, help="floor of tau(t) (D has mean 1); 0 = v1 (no floor)")
    g.add_argument("--delta", type=float, default=0.1)
    g.add_argument("--max_anchors", type=int, default=4)
    g.add_argument("--macro_eps", type=float, default=0.05)
    g.add_argument("--macro_iters", type=int, default=200)
    g.add_argument("--debias", action="store_true", default=False, help="Sinkhorn divergence instead of W^eps")


def add_nested_otmoe_args(parser: argparse.ArgumentParser) -> None:
    add_discovery_args(parser)
    g = parser.add_argument_group("Nested-OTMoE: Step 2 (token-level OT alignment)")
    g.add_argument("--align_sources", nargs="+", default=["flores", "ntrex", "ted"])
    g.add_argument("--max_records", nargs="*", default=["ted=20000"], help="per-source caps, e.g. ted=20000")
    g.add_argument("--target_languages", nargs="*", default=None, help="languages taking the target role (default Lambda)")
    g.add_argument("--mixture_path", default=None, help="reuse a mixture.json from scripts/probe.py (skip Step 0/1)")
    g.add_argument("--refresh_every", type=int, default=0, help="recompute Step 0/1 every K optimizer steps (0: never)")
    g.add_argument("--refresh_probe_samples", type=int, default=64)
    g.add_argument("--align_batch_size", type=int, default=32, help="(tuple, target) items per rank per align step")
    g.add_argument("--align_micro_batch_size", type=int, default=8,
                   help="items per forward; halved automatically (with exact accumulation) on OOM")
    g.add_argument("--align_min_micro_batch_size", type=int, default=1,
                   help="items that still OOM at this micro-batch size are skipped")
    g.add_argument("--align_max_length", type=int, default=128)
    g.add_argument("--target_balance", action=argparse.BooleanOptionalAction, default=True,
                   help="each target language gets the same share of align items")
    g.add_argument("--micro_eps", type=float, default=0.1)
    g.add_argument("--micro_cost", default="centered", choices=["centered", "raw"],
                   help="token cost: centered = 1/2 ||mu(q) - mu(q')||^2 (0 iff the routings match); raw = q^T C q' (v1)")
    g.add_argument("--micro_iters", type=int, default=20)
    g.add_argument("--prior", default="none", choices=["none", "diagonal"], help="KL prior gamma0 (fast_align-style)")
    g.add_argument("--prior_rho", type=float, default=0.0)
    g.add_argument("--prior_tension", type=float, default=4.0)
    g.add_argument("--detach_anchor", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--lambda_ot", type=float, default=0.1, help="per-layer OT value is in [0, 2], summed over M")
    g.add_argument("--lambda_lm", type=float, default=1.0, help="causal LM loss on the target sentence")
    g.add_argument("--lambda_lb", type=float, default=None, help="default: --lb_loss_coef")
    g.add_argument("--fixed_anchors", nargs="*", default=None,
                   help="ablation: replace the discovered mixture by these anchors (e.g. eng_Latn), equal weights")
    g.add_argument("--trusted_target_weight", type=float, default=1.0,
                   help="OT weight of targets with flag(t)=0 (already competent); 1.0 disables the guard rail")


def routing_cost(q_t: torch.Tensor, cost: torch.Tensor, q_a: torch.Tensor, centered: bool = True) -> torch.Tensor:
    """q_t [N, T, E], cost C^l [E, E], q_a [N, T', E] -> kappa [N, T, T'] (module docstring)."""
    kappa = q_t @ cost @ q_a.transpose(1, 2)
    if not centered:
        return kappa
    self_t = 0.5 * ((q_t @ cost) * q_t).sum(-1)    # [N, T]
    self_a = 0.5 * ((q_a @ cost) * q_a).sum(-1)    # [N, T']
    return (kappa - self_t.unsqueeze(2) - self_a.unsqueeze(1)).clamp_min(0.0)


def macro_config(args) -> MacroConfig:
    return MacroConfig(alpha=args.alpha, beta=args.beta, eta_quantile=args.eta_quantile, tau0=args.tau0,
                       delta=args.delta, max_anchors=args.max_anchors, eps=args.macro_eps, n_iters=args.macro_iters,
                       debias=args.debias, anchor_rule=getattr(args, "anchor_rule", "entropy"),
                       tau_min=getattr(args, "tau_min", 0.0))


def discover_mixture(model, decoder, lm_head, tokenizer, gates, ot_layers: Sequence[int], languages: Sequence[str],
                     args, info: DistInfo, n_probe: int, cost: Optional[torch.Tensor] = None,
                     records: Optional[Sequence[Dict[str, str]]] = None):
    """Step 0 (sharded over ranks) + Step 1. Returns (probe, cost, mixture), identical on every rank.
    `records` (clean protocol: the shared alignment set) replaces the probe source on disk."""
    ref = ENGLISH if args.ppl_unit == "parallel" else None   # parallel unit: English sentence of each record
    got = probe_texts_from_records(records, languages, n_probe, args.seed, reference=ref) if records is not None \
        else load_probe_texts(args.align_data_dir, args.probe_source, languages, n_probe, args.seed, reference=ref)
    texts, refs = got if ref else (got, None)
    mine = {l: texts[l] for i, l in enumerate(texts) if i % info.world_size == info.rank}
    centroids = cost is None and args.expert_repr == "centroid"
    part = probe_languages(model, decoder, lm_head, tokenizer, gates, ot_layers, mine, info.device,
                           args.probe_batch_size, args.probe_max_length, args.ppl_unit, centroids,
                           desc=f"step0 probe [rank {info.rank}]",
                           refs_by_lang={l: refs[l] for l in mine} if refs else None) if mine else None
    probe = ProbeResult.merge(all_gather_objects(part, info)).reorder(list(texts))
    if cost is None:
        cost = expert_cost(gates, ot_layers, args.expert_repr, probe)
    return probe, cost, macro_stage(probe, cost, macro_config(args))


class NestedOTMoEObjective(AlignObjective):
    name = "nested_otmoe"
    METRICS = ("ot_loss", "bitext_lm_loss", "lb_loss", "anchors_per_item")

    # ------------------------------------------------------------------------------------ setup
    def setup(self, ctx: TrainContext) -> None:
        a = ctx.args
        self.ctx, self.args, self.info = ctx, a, ctx.dist
        self.params = [p for p in ctx.model.parameters() if p.requires_grad]
        self.shared = None
        if getattr(a, "align_set", None):  # clean protocol: the alignment set shared by every arm
            from otmoe.align.data import load_alignment_set

            self.shared = load_alignment_set(a.align_set)
            a.languages = self.shared["manifest"]["languages"]
        self.languages = [canonical_lang(l) for l in a.languages]
        L = ctx.moe.num_layers
        band = parse_layers(a.ot_layers, L) or parse_layers(getattr(a, "middle_band", None), L)
        if band is None and self.shared is not None:
            from otmoe.modeling.moe import default_middle_band

            band = default_middle_band(L)
        self.ot_layers = [l for l in (band or ctx.lora_layers) if l in ctx.gates]
        # clean protocol: load balancing over every MoE layer, like the other arms
        self.lb_layers = sorted(ctx.gates) if self.shared is not None else [l for l in ctx.lora_layers if l in ctx.gates]
        self.lambda_lb = a.lb_loss_coef if a.lambda_lb is None else a.lambda_lb
        self.mixture_dir = os.path.join(ctx.output_dir, "mixture")
        os.makedirs(self.mixture_dir, exist_ok=True)

        # Step 0/1. The mixture is a property of the BACKBONE: discovery runs with the adapter disabled (identical
        # to a fresh run, where LoRA B = 0), and a resumed run reloads the mixture it trained with instead of
        # re-discovering it on the half-trained model.
        resumed = self._resumed_mixture()
        if resumed:
            self.mixture = Mixture.load(resumed)
            self.cost = expert_cost(ctx.gates, self.ot_layers, "router") if a.expert_repr == "router" else None
            if self.cost is None:
                _, self.cost, _ = self._discover(a.probe_samples)
            logger.info(f"resume: reusing the anchor mixture of the interrupted run ({resumed})")
        elif a.mixture_path:
            self.mixture = Mixture.load(a.mixture_path)
            self.cost = expert_cost(ctx.gates, self.ot_layers, "router") if a.expert_repr == "router" else None
            if self.cost is None:
                _, self.cost, _ = self._discover(a.probe_samples)
            missing = [l for l in self.languages if l not in self.mixture.languages]
            if missing:
                raise ValueError(f"{a.mixture_path} has no entry for {missing}")
            logger.info(f"loaded mixture from {a.mixture_path}")
        else:
            _, self.cost, self.mixture = self._discover(a.probe_samples)
        if not resumed:
            self._save_mixture("initial")
        self.cost_dev = self.cost.to(ctx.dist.device)

        if self.shared is not None:
            from otmoe.align.objectives import PLAN_STREAM_TAG

            self.records = self.shared["records"]
            lang_index = {l: i for i, l in enumerate(self.languages)}
            self.item_rec = np.asarray([ri for ri, _ in self.shared["items"]], dtype=np.int64)
            self.item_tgt = np.asarray([lang_index[t] for _, t in self.shared["items"]], dtype=np.int32)
            self.plan = BalancedStreamPlan(len(self.item_rec), ctx.dist.world_size, ctx.dist.rank, a.seed,
                                           a.align_batch_size, None, stream_tag=PLAN_STREAM_TAG)
            logger.info(f"{self.name}: shared set, {len(self.item_rec)} items, M={self.ot_layers}, "
                        f"anchors={'fixed ' + str(a.fixed_anchors) if a.fixed_anchors else 'mixture'}")
            logger.info("anchor mixtures (top-3 of w(t)):\n" + self.mixture.summary())
            return

        # N-way pool
        caps = {}
        for item in a.max_records or []:
            src, n = item.split("=")
            caps[src] = int(n)
        sig = {"v": 1, "src": a.align_sources, "langs": sorted(self.languages), "caps": caps, "seed": a.seed,
               "files": file_signature(source_paths(a.align_data_dir, a.align_sources))}
        self.records: List[Dict[str, str]] = cached_build(
            ctx.cache_path("nway", sig),
            lambda: load_nway_records(a.align_data_dir, a.align_sources, self.languages, 2, caps, a.seed), ctx.dist)

        targets = set(canonical_lang(l) for l in (a.target_languages or self.languages))
        rec_ids, tgt_ids = [], []
        lang_index = {l: i for i, l in enumerate(self.languages)}
        for ri, rec in enumerate(self.records):
            for t in rec:
                if t in targets and self.mixture.anchors_for(t, rec.keys()):
                    rec_ids.append(ri)
                    tgt_ids.append(lang_index[t])
        if not rec_ids:
            raise RuntimeError("no (tuple, target) item has an eligible anchor -- check languages / eta_quantile")
        self.item_rec = np.asarray(rec_ids, dtype=np.int64)
        self.item_tgt = np.asarray(tgt_ids, dtype=np.int32)
        self.plan = BalancedStreamPlan(len(self.item_rec), ctx.dist.world_size, ctx.dist.rank, a.seed,
                                       a.align_batch_size, self.item_tgt if a.target_balance else None, stream_tag=3)
        counts = np.bincount(self.item_tgt, minlength=len(self.languages))
        logger.info(f"Nested-OTMoE: |Lambda|={len(self.languages)}, M={self.ot_layers}, {len(self.records)} N-way tuples, "
                    f"{len(self.item_rec)} (tuple, target) items (per target: min {counts.min()}, max {counts.max()})")
        logger.info("anchor mixtures (top-3 of w(t)):\n" + self.mixture.summary())

    def _anchors(self, t: str, rec: dict) -> Dict[str, float]:
        fixed = getattr(self.args, "fixed_anchors", None)
        if fixed:
            xs = [canonical_lang(x) for x in fixed if canonical_lang(x) in rec and canonical_lang(x) != t]
            return {x: 1.0 / len(xs) for x in xs}
        return self.mixture.anchors_for(t, rec.keys())

    def _discover(self, n_probe: int, base: bool = True):
        """base=True: on the backbone alone (adapter disabled); base=False: on the current model (--refresh_every)."""
        c = self.ctx
        cost = getattr(self, "cost", None)
        off = c.model.disable_adapter() if base and hasattr(c.model, "disable_adapter") else contextlib.nullcontext()
        with off:
            return discover_mixture(c.model, c.decoder, c.lm_head, c.tokenizer, c.gates, self.ot_layers,
                                    self.languages, self.args, self.info, n_probe, cost,
                                    self.shared["records"] if self.shared is not None else None)

    def _resumed_mixture(self) -> Optional[str]:
        """Mixture file in force at the checkpoint a resumed run starts from (None if not resuming)."""
        from otmoe.training.trainer import find_resume_checkpoint

        a = self.args
        ckpt = find_resume_checkpoint(self.ctx.output_dir, getattr(a, "resume_from_checkpoint", None))
        init = os.path.join(self.mixture_dir, "mixture_initial.json")
        if not ckpt or not os.path.exists(init):
            return None
        if not a.refresh_every:
            return init
        state = torch.load(os.path.join(ckpt, "trainer_state.pt"), map_location="cpu", weights_only=False)
        step = int(state["global_step"])
        best, path = 0, init
        for name in os.listdir(self.mixture_dir):
            if name.startswith("mixture_step") and name.endswith(".json"):
                k = int(name[len("mixture_step"):-5])
                if best < k <= step:
                    best, path = k, os.path.join(self.mixture_dir, name)
        return path

    def _save_mixture(self, tag: str) -> None:
        if self.info.is_main:
            self.mixture.save(os.path.join(self.mixture_dir, f"mixture_{tag}.json"))
            self.mixture.save(os.path.join(self.mixture_dir, "mixture.json"))

    def natural_steps_per_epoch(self) -> int:
        return self.plan.natural_steps_per_epoch()

    def start_epoch(self, epoch: int, n_steps: int) -> None:
        self.batches = self.plan.epoch_batches(epoch, n_steps)

    def after_step(self, global_step: int) -> None:
        if self.args.refresh_every and global_step % self.args.refresh_every == 0:
            _, _, self.mixture = self._discover(self.args.refresh_probe_samples, base=False)
            self._save_mixture(f"step{global_step}")
            logger.info(f"[step {global_step}] mixture refreshed")

    # ------------------------------------------------------------------------------------ loss
    def _encode(self, texts: List[str]):
        enc = self.ctx.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                                 max_length=self.args.align_max_length)
        dev = self.info.device
        return enc["input_ids"].to(dev), enc["attention_mask"].to(dev)

    def _anchor_routing(self, texts: List[str]):
        """Router probabilities of the anchors at every OT layer: {l: [Na, Ta, E]}, mask [Na, Ta]."""
        ids, mask = self._encode(texts)
        model = self.ctx.model
        detach = self.args.detach_anchor
        was_training = model.training
        if detach:
            model.eval()  # deterministic teacher (no LoRA dropout)
        try:
            with (torch.no_grad() if detach else contextlib.nullcontext()):
                with RouterTap(self.ctx.gates, self.ot_layers, stop_after=max(self.ot_layers)) as tap:
                    self.ctx.decoder(input_ids=ids, attention_mask=mask, use_cache=False)
        finally:
            model.train(was_training)
        B, T = ids.shape
        return {l: F.softmax(tap.logits[l].float(), dim=-1).view(B, T, -1) for l in self.ot_layers}, mask

    def _micro_batch(self, items: List[tuple]) -> Dict[str, torch.Tensor]:
        a, ctx = self.args, self.ctx
        tgt_texts, anc_texts, anc_item, anc_w, trust = [], [], [], [], []
        for i, (rec, t) in enumerate(items):
            tgt_texts.append(rec[t])
            trust.append(1.0 if self.mixture.flag(t) else a.trusted_target_weight)
            for x, w in self._anchors(t, rec).items():
                anc_texts.append(rec[x])
                anc_item.append(i)
                anc_w.append(w)
        dev = self.info.device

        ids, mask = self._encode(tgt_texts)
        tap_layers = sorted(set(self.ot_layers) | set(self.lb_layers))
        with RouterTap(ctx.gates, tap_layers) as tap:
            hidden = ctx.decoder(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state

        # causal LM loss on the target sentence
        lm = torch.zeros((), device=dev)
        if a.lambda_lm:
            tmask = (mask[:, 1:] * mask[:, :-1]).bool()
            logits = ctx.lm_head(hidden[:, :-1][tmask]).float()
            lm = F.cross_entropy(logits, ids[:, 1:][tmask].to(logits.device)).to(dev)
        lb = torch.zeros((), device=dev)
        if self.lambda_lb and self.lb_layers:
            lb = compute_load_balancing_loss([tap.logits[l] for l in self.lb_layers], mask,
                                             ctx.moe.num_experts, ctx.moe.top_k).to(dev)

        ot = torch.zeros((), device=dev)
        if anc_texts:
            q_anc, amask = self._anchor_routing(anc_texts)
            item_idx = torch.tensor(anc_item, device=dev)
            w = torch.tensor(anc_w, device=dev, dtype=torch.float32)
            B, T = ids.shape
            a_marg = uniform_marginals(mask[item_idx])           # [Na, Tt]
            b_marg = uniform_marginals(amask)                     # [Na, Ta]
            log_prior = diagonal_log_prior(mask[item_idx], amask, a.prior_tension) if a.prior == "diagonal" else None
            per_item = torch.zeros(B, device=dev)
            for li, l in enumerate(self.ot_layers):
                q_t = F.softmax(tap.logits[l].float(), dim=-1).view(B, T, -1)[item_idx]  # [Na, Tt, E]
                kappa = routing_cost(q_t, self.cost_dev[li], q_anc[l], a.micro_cost == "centered")  # [Na, Tt, Ta]
                with torch.no_grad():
                    plan, _ = entropic_ot(kappa.detach(), a_marg, b_marg, a.micro_eps, a.micro_iters,
                                          log_prior, a.prior_rho)
                per_anchor = (plan * kappa).sum(dim=(-2, -1))                            # [Na]
                per_item = per_item.index_add(0, item_idx, w * per_anchor)
            ot = (torch.tensor(trust, device=dev) * per_item).mean()

        total = a.lambda_lm * lm + self.lambda_lb * lb + a.lambda_ot * ot
        return {"loss": total, "ot_loss": ot.detach(), "bitext_lm_loss": lm.detach(), "lb_loss": lb.detach(),
                "anchors_per_item": torch.tensor(len(anc_texts) / max(len(items), 1))}

    def step(self, k: int) -> Dict[str, float]:
        ids = self.batches[k].tolist()
        items = [(self.records[self.item_rec[i]], self.languages[self.item_tgt[i]]) for i in ids]

        def run(chunk):
            out = self._micro_batch(chunk)
            return out.pop("loss"), out

        m = accumulate_with_oom_retry(items, self.args.align_micro_batch_size, self.params, run,
                                      self.METRICS, self.args.align_min_micro_batch_size)
        if 0 < m["micro_batch_size"] < min(self.args.align_micro_batch_size, len(items)):
            # an OOM happened: keep the smaller micro-batch instead of failing again on every step
            self.args.align_micro_batch_size = int(m["micro_batch_size"])
            logger.warning(f"{self.name}: micro-batch lowered to {self.args.align_micro_batch_size} for the rest of the run")
        return m

    # memory probe: target + English + every anchor sentence of the item is forwarded
    def worst_case_items(self, m):
        from otmoe.training.objective import heaviest_items

        items = [(self.records[self.item_rec[i]], self.languages[self.item_tgt[i]]) for i in range(len(self.item_rec))]

        def texts(it):
            rec, t = it
            return [rec[t]] + [rec[a] for a in self._anchors(t, rec) if a in rec]
        return heaviest_items(items, self.ctx.tokenizer, self.args.align_max_length, m, texts)

    def micro_loss(self, chunk):
        return self._micro_batch(chunk)["loss"]

    def describe(self) -> Dict:
        return {"languages": self.languages, "ot_layers": self.ot_layers, "macro": asdict(macro_config(self.args))}
