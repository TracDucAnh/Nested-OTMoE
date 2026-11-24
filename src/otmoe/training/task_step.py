"""English task step: causal-LM loss on answer tokens only + load balancing.

loss = sum CE(answer tokens of this chunk) / (answer tokens of the WHOLE step over all ranks)
       + lb_coef * L_LB * chunk_share / world_size
so summing gradients over chunks and ranks gives the gradient of the token-averaged loss.
Logits are computed only at labelled positions (~50x less memory than full-vocabulary logits).
"""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from otmoe.modeling.moe import RouterTap, compute_load_balancing_loss
from otmoe.utils.common import clear_memory, get_logger, is_oom_error

logger = get_logger(__name__)

# stats layout: [ce_sum, n_label_tok, n_correct, lb_sum, n_samples, n_skipped] + per task [ce]*T [tok]*T [correct]*T
N_BASE_STATS = 6


def collate_examples(examples: List[Dict], pad_id: int, device, pad_multiple: int = 8):
    """-> input_ids [n,T], attention_mask [n,T], target_mask [n,T-1] (True where token t+1 is a label), task ids."""
    n = len(examples)
    lens = np.fromiter((len(e["input_ids"]) for e in examples), dtype=np.int64, count=n)
    plens = np.fromiter((e["prompt_len"] for e in examples), dtype=np.int64, count=n)
    tasks = np.fromiter((e["task"] for e in examples), dtype=np.int64, count=n)
    T = -(-int(lens.max()) // pad_multiple) * pad_multiple
    ids = np.full((n, T), pad_id, dtype=np.int64)
    for i, e in enumerate(examples):
        ids[i, :lens[i]] = e["input_ids"]
    pos = np.arange(T)[None, :]
    attn = pos < lens[:, None]
    label = (pos >= plens[:, None]) & attn

    def t(a):
        return torch.from_numpy(a).to(device)

    return t(ids), t(attn.astype(np.int64)), t(label[:, 1:]), t(tasks)


@dataclass
class TaskStepRunner:
    decoder: torch.nn.Module
    lm_head: torch.nn.Module
    gates: Dict[int, torch.nn.Module]
    lb_layers: List[int]
    num_experts: int
    top_k: int
    lb_coef: float
    pad_id: int
    device: torch.device
    task_names: List[str]
    world_size: int
    min_batch_size: int = 1
    stats: torch.Tensor = field(init=False)

    def __post_init__(self):
        self.stats = torch.zeros(N_BASE_STATS + 3 * len(self.task_names), dtype=torch.float32, device=self.device)

    def _forward_backward(self, chunk: List[Dict], global_tokens: float, lb_weight: float) -> None:
        ids, attn, tgt_mask, task_ids = collate_examples(chunk, self.pad_id, self.device)
        with RouterTap(self.gates, self.lb_layers) as tap:
            hidden = self.decoder(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
        h = hidden[:, :-1][tgt_mask.to(hidden.device)]
        targets = ids[:, 1:][tgt_mask]
        logits = self.lm_head(h).float()
        targets = targets.to(logits.device)
        ce = F.cross_entropy(logits, targets, reduction="none")
        if tap.logits and self.lb_coef:
            lb = compute_load_balancing_loss(list(tap.logits.values()), attn, self.num_experts, self.top_k)
        else:
            lb = torch.zeros((), device=ce.device)
        lb = lb.to(ce.device)
        (ce.sum() / global_tokens + self.lb_coef * lb * lb_weight).backward()

        with torch.no_grad():
            st, T = self.stats, len(self.task_names)
            tok_task = torch.repeat_interleave(task_ids.to(st.device), tgt_mask.sum(dim=1).to(st.device),
                                               output_size=int(targets.numel()))
            ce_d = ce.detach().to(st.device)
            correct = (logits.argmax(dim=-1) == targets).float().to(st.device)
            st[0] += ce_d.sum()
            st[1] += float(targets.numel())
            st[2] += correct.sum()
            st[3] += lb.detach().to(st.device) * len(chunk)
            st[4] += float(len(chunk))
            st[N_BASE_STATS:N_BASE_STATS + T].index_add_(0, tok_task, ce_d)
            st[N_BASE_STATS + T:N_BASE_STATS + 2 * T].index_add_(0, tok_task, torch.ones_like(ce_d))
            st[N_BASE_STATS + 2 * T:N_BASE_STATS + 3 * T].index_add_(0, tok_task, correct)

    def run(self, batch: List[Dict], global_tokens: float, optimizer) -> None:
        """Forward/backward one batch. On OOM: drop the partial gradient, halve the chunk size and redo the whole
        batch; examples that OOM at <= min_batch_size are skipped. No collective inside (ranks recover independently)."""
        live, cap, n_skipped = list(batch), max(len(batch), 1), 0
        while True:
            optimizer.zero_grad(set_to_none=False)
            self.stats.zero_()
            self.stats[5] = float(n_skipped)
            if not live:
                return
            failed = None
            try:
                for i in range(0, len(live), cap):
                    chunk = live[i:i + cap]
                    failed = chunk
                    self._forward_backward(chunk, global_tokens, (len(chunk) / len(live)) / self.world_size)
                return
            except RuntimeError as e:
                if not is_oom_error(e):
                    raise
            clear_memory()
            if len(failed) <= max(self.min_batch_size, 1):
                logger.warning(f"OOM with chunk of {len(failed)} examples -> skipping them")
                ids = {id(x) for x in failed}
                live = [x for x in live if id(x) not in ids]
                n_skipped += len(failed)
            else:
                cap = max(len(failed) // 2, 1)
                logger.warning(f"OOM with chunk of {len(failed)} -> retrying the batch with chunks of {cap}")

    def metrics(self, stats: List[float]) -> Dict:
        ce, ntok, correct, lb_sum, ns, nskip = stats[:N_BASE_STATS]
        T = len(self.task_names)
        out = {
            "lm_loss": ce / max(ntok, 1.0),
            "lb_loss": lb_sum / max(ns, 1.0),
            "token_acc": correct / max(ntok, 1.0),
            "n_samples": int(ns),
            "n_skipped": int(nskip),
        }
        out["total_loss"] = out["lm_loss"] + self.lb_coef * out["lb_loss"]
        for i, name in enumerate(self.task_names):
            tok = stats[N_BASE_STATS + T + i]
            if tok > 0:
                out[f"lm_loss/{name}"] = stats[N_BASE_STATS + i] / tok
        return out
