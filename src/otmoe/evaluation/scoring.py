"""Model-facing primitives of the evaluation: candidate log-likelihood scoring and greedy generation, both
behind an OOM-safe batcher (a chunk that OOMs is split in half recursively; a single example that still
OOMs is reported as None instead of crashing the run)."""

from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from otmoe.utils.common import clear_memory, get_logger, is_oom_error

logger = get_logger(__name__)


def run_oom_safe(items: Sequence, fn: Callable[[Sequence], List], min_batch_size: int = 1) -> List[Optional[object]]:
    oom = False
    try:
        return list(fn(items))
    except RuntimeError as e:
        if not is_oom_error(e):
            raise
        oom = True
    if oom:
        clear_memory()
        if len(items) <= max(min_batch_size, 1):
            logger.warning(f"OOM on {len(items)} example(s) -> skipped")
            return [None] * len(items)
        mid = len(items) // 2
        return run_oom_safe(items[:mid], fn, min_batch_size) + run_oom_safe(items[mid:], fn, min_batch_size)


@torch.no_grad()
def score_candidates(model, tokenizer, prompts: Sequence[str], candidates: Sequence[str], device) -> np.ndarray:
    """Length-normalized log-likelihood of every candidate continuation given each prompt -> [len(prompts), C].

    Each row is `prompt + candidate` tokenized jointly (no special tokens, right padding); the continuation
    starts at len(tokenize(prompt)). Log-softmax is taken only at continuation positions."""
    tokenizer.padding_side = "right"
    texts, ctx_lens = [], []
    for p in prompts:
        n_ctx = len(tokenizer(p, add_special_tokens=False)["input_ids"])
        for c in candidates:
            texts.append(p + c)
            ctx_lens.append(n_ctx)
    enc = tokenizer(texts, add_special_tokens=False, return_tensors="pt", padding=True)
    ids, attn = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    logits = model(input_ids=ids, attention_mask=attn).logits                      # [N, T, V]
    N, T = ids.shape
    real = attn.sum(1)
    pos = torch.arange(T - 1, device=ids.device)[None, :]                           # predicts token pos+1
    ctx = torch.tensor(ctx_lens, device=ids.device)[:, None]
    sel = (pos >= ctx - 1) & (pos < real[:, None] - 1)                              # continuation positions
    lp = F.log_softmax(logits[:, :-1][sel].float(), dim=-1)
    tok_lp = lp.gather(1, ids[:, 1:][sel].unsqueeze(1)).squeeze(1)
    row = torch.arange(N, device=ids.device)[:, None].expand(N, T - 1)[sel]
    sums = torch.zeros(N, device=ids.device).index_add_(0, row, tok_lp)
    counts = torch.zeros(N, device=ids.device).index_add_(0, row, torch.ones_like(tok_lp))
    scores = torch.where(counts > 0, sums / counts.clamp_min(1), torch.full_like(sums, float("-inf")))
    return scores.view(len(prompts), len(candidates)).cpu().numpy()


@torch.no_grad()
def generate(model, tokenizer, prompts: Sequence[str], device, max_new_tokens: int = 32, max_input_length: int = 4096,
             **gen_kwargs) -> List[str]:
    tokenizer.padding_side = "left"
    enc = tokenizer(list(prompts), return_tensors="pt", padding=True, truncation=True, max_length=max_input_length)
    ids, attn = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    out = model.generate(input_ids=ids, attention_mask=attn, max_new_tokens=max_new_tokens, do_sample=False,
                         num_beams=1, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                         **gen_kwargs)
    return tokenizer.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)


def length_sorted_batches(n: int, lengths: Sequence[int], batch_size: int) -> List[List[int]]:
    order = sorted(range(n), key=lambda i: lengths[i])
    return [order[s:s + batch_size] for s in range(0, n, batch_size)]
