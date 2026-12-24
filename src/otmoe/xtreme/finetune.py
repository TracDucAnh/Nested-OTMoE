"""Fine-tuning and prediction for the XTREME heads (one GPU per job; the scheduler runs jobs in parallel).

Training: AdamW over LoRA + head, linear warmup/decay, effective batch `batch_size` built from OOM-safe
micro-batches (a micro-batch that OOMs is halved and the step redone, gradients accumulated exactly; the halved
size is then kept for the rest of the run, so an OOM costs one redone step, not one per step).
Batches are length-grouped (`group_by_length`, as in HF Trainer): the shuffled training set is cut into
mega-batches of 50 batches, each sorted by length before being split, and the batch order is shuffled again;
batch composition stays random, but padding (and so time) drops several-fold on tasks with varied lengths.
Model selection: the English dev score after each epoch; the best state is kept (XTREME zero-shot protocol:
no target-language data is used for selection).
"""

import math
import random
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from otmoe.evaluation.scoring import run_oom_safe
from otmoe.training.objective import accumulate_with_oom_retry
from otmoe.utils.common import get_logger
from otmoe.xtreme.metrics import aggregate, ner_unit, qa_unit
from otmoe.xtreme.model import HeadModel, collate

logger = get_logger(__name__)

KEYS = {"seqcls": ("label",), "tokcls": ("labels",), "qa": ("start",)}


def _loss(model: HeadModel, feats, pad_id, device):
    b = collate(feats, pad_id, device, KEYS[model.kind])
    out = model(b["input_ids"], b["attention_mask"])
    if model.kind == "seqcls":
        loss = F.cross_entropy(out, b["label"])
    elif model.kind == "tokcls":
        loss = F.cross_entropy(out.reshape(-1, out.shape[-1]), b["labels"].reshape(-1), ignore_index=-100)
    else:
        neg = torch.finfo(out.dtype).min
        logits = out.masked_fill(b["attention_mask"].unsqueeze(-1) == 0, neg)
        loss = 0.5 * (F.cross_entropy(logits[..., 0], b["start"]) + F.cross_entropy(logits[..., 1], b["end"]))
    return loss, {"loss": loss.detach()}


def _loss_weight(kind: str):
    """Denominator of the loss of a chunk, so OOM-split accumulation equals the full-batch loss exactly:
    labelled tokens for token classification (mean over tokens), examples otherwise (mean over examples)."""
    if kind == "tokcls":
        return lambda chunk: sum(sum(1 for y in f["labels"] if y != -100) for f in chunk)
    return len


def length_grouped_batches(lengths: List[int], bs: int, rng: random.Random, mega: int = 50,
                           group: bool = True) -> List[List[int]]:
    """Indices of one epoch split into batches of `bs` (the last may be shorter); see the module docstring."""
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    if not group:
        return [idx[k:k + bs] for k in range(0, len(idx), bs)]
    batches = []
    for m in range(0, len(idx), bs * mega):
        chunk = sorted(idx[m:m + bs * mega], key=lambda i: -lengths[i])
        batches += [chunk[k:k + bs] for k in range(0, len(chunk), bs)]
    rng.shuffle(batches)
    return batches


def train(model: HeadModel, train_feats: List[dict], dev_eval, cfg: dict, pad_id: int, device, seed: int) -> Dict:
    """dev_eval() -> English dev score (higher is better). Returns the training log."""
    params = [p for p in model.parameters() if p.requires_grad]
    head = [p for p in model.head.parameters()]
    head_ids = {id(p) for p in head}
    groups = [{"params": [p for p in params if id(p) not in head_ids], "lr": cfg["lr"]},
              {"params": head, "lr": cfg.get("head_lr", cfg["lr"])}]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.get("weight_decay", 0.0))
    bs = cfg["batch_size"]
    steps_per_epoch = math.ceil(len(train_feats) / bs)
    total = steps_per_epoch * cfg["epochs"]
    from transformers import get_linear_schedule_with_warmup

    sched = get_linear_schedule_with_warmup(opt, int(cfg.get("warmup_ratio", 0.1) * total), total)
    rng = random.Random(seed)
    lengths = [len(f["input_ids"]) for f in train_feats]
    mbs = int(cfg.get("micro_batch_size") or bs)
    cuda = torch.device(device).type == "cuda"
    fit = None
    if cfg.get("memory_probe", True):
        # worst-case micro-batch (the longest features) forward + backward before training: halve the micro-batch
        # (exact accumulation) until it fits the job's GPU share, gradient checkpointing only below bs/8
        from otmoe.utils.memory import fit_micro_batch

        model.train()
        longest = sorted(train_feats, key=lambda f: -len(f["input_ids"]))[:mbs]

        def make_step(m):
            return lambda: _loss(model, longest[:m], pad_id, device)[0].backward()
        fit = fit_micro_batch(make_step, mbs, params, device, model, exact_micro=True, min_micro=max(1, mbs // 8))
        mbs = fit["micro"]
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    best, best_state, log, bad = -1.0, None, [], 0
    for epoch in range(cfg["epochs"]):
        model.train()
        batches = length_grouped_batches(lengths, bs, rng, group=cfg.get("group_by_length", True))
        bar = tqdm(batches, desc=f"ft epoch {epoch + 1}/{cfg['epochs']}")
        running = []
        for s, idx in enumerate(bar):
            batch = [train_feats[i] for i in idx]
            m = accumulate_with_oom_retry(batch, mbs, params,
                                          lambda chunk: _loss(model, chunk, pad_id, device), ("loss",),
                                          weight_fn=_loss_weight(model.kind))
            if 0 < m["micro_batch_size"] < min(mbs, len(batch)):   # OOM happened: keep the smaller size
                mbs = int(m["micro_batch_size"])
                logger.warning(f"micro-batch lowered to {mbs} for the rest of the run")
            torch.nn.utils.clip_grad_norm_(params, cfg.get("max_grad_norm", 1.0))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            running.append(m["loss"])
            if s % 50 == 0:
                bar.set_postfix(loss=f"{np.mean(running[-50:]):.4f}", mbs=mbs)
        score = dev_eval()
        log.append({"epoch": epoch + 1, "train_loss": float(np.mean(running)), "dev_en": score})
        logger.info(f"epoch {epoch + 1}: train loss {np.mean(running):.4f}, English dev {score:.2f}")
        if score > best:
            best, best_state, bad = score, model.trainable_state(), 0
        else:
            bad += 1
            if cfg.get("patience") and bad >= cfg["patience"]:
                logger.info(f"early stop after epoch {epoch + 1} (no English-dev gain for {bad} epochs)")
                break
    model.load_trainable_state(best_state)
    best_epoch = max(log, key=lambda r: r["dev_en"])["epoch"]
    peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if cuda else None
    return {"epochs": log, "best_dev_en": best, "best_epoch": best_epoch, "stopped_early": len(log) < cfg["epochs"],
            "batch_size": bs, "micro_batch_size_final": mbs, "train_seconds": round(time.time() - t0, 1),
            "peak_mem_gb": None if peak is None else round(peak, 1), "memory_fit": fit}


# ------------------------------------------------------------------------------------------ prediction
@torch.no_grad()
def _forward_batches(model: HeadModel, feats, pad_id, device, batch_size, before_forward=None):
    model.eval()
    outs: List[Optional[torch.Tensor]] = [None] * len(feats)
    # longest first: the heaviest batch runs (and, if needed, is split by run_oom_safe) at the very start
    order = sorted(range(len(feats)), key=lambda i: -len(feats[i]["input_ids"]))

    def run(idx):
        b = collate([feats[i] for i in idx], pad_id, device, ())
        if before_forward is not None:
            before_forward(b)
        o = model(b["input_ids"], b["attention_mask"]).float().cpu()
        return [o[j, :len(feats[i]["input_ids"])] if model.kind != "seqcls" else o[j] for j, i in enumerate(idx)]

    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        for i, o in zip(idx, run_oom_safe(idx, run)):
            outs[i] = o
    return outs


def predict_units(model: HeadModel, kind: str, rows: List[dict], feats: List[dict], lang: str, labels, pad_id,
                  device, batch_size: int, before_forward=None, max_answer_tokens: int = 30) -> List[dict]:
    outs = _forward_batches(model, feats, pad_id, device, batch_size, before_forward)
    units = []
    if kind == "seqcls":
        for r, o in zip(rows, outs):
            pred = None if o is None else int(o.argmax())
            units.append({"correct": int(pred == int(r["label"])), "pred": pred})
        return units
    if kind == "tokcls":
        for f, o in zip(feats, outs):
            gold = f["gold"]
            pred = [0] * len(gold)
            if o is not None:
                for pos, wi in enumerate(f["word_ids"]):
                    if wi >= 0:
                        pred[wi] = int(o[pos].argmax())
            if labels and labels[0] == "O" and "B-PER" in labels:   # NER
                u = ner_unit([labels[g] for g in gold], [labels[p] for p in pred])
            else:
                u = {"correct": sum(int(a == b) for a, b in zip(gold, pred)), "total": len(gold)}
            units.append(u)
        return units
    # QA: best span over all windows of an example
    best: Dict[int, tuple] = defaultdict(lambda: (-1e30, ""))
    for f, o in zip(feats, outs):
        if o is None:
            continue
        r = rows[f["example"]]
        cs, n = f["ctx_start"], len(f["offsets"])
        s_log, e_log = o[cs:cs + n, 0], o[cs:cs + n, 1]
        top_s = torch.topk(s_log, min(20, n)).indices.tolist()
        top_e = torch.topk(e_log, min(20, n)).indices.tolist()
        for si in top_s:
            for ei in top_e:
                if ei < si or ei - si + 1 > max_answer_tokens:
                    continue
                score = float(s_log[si] + e_log[ei])
                if score > best[f["example"]][0]:
                    a, b = f["offsets"][si][0], f["offsets"][ei][1]
                    best[f["example"]] = (score, r["context"][a:b].strip())
    for ei, r in enumerate(rows):
        pred = best[ei][1]
        units.append({**qa_unit(pred, r["answers"]["text"], lang), "pred": pred})
    return units


def summarize(units: List[dict], metric: str) -> Dict[str, float]:
    return aggregate([{k: v for k, v in u.items() if k != "pred"} for u in units], metric)
