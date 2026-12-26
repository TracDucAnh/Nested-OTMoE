"""Interface between the generic trainer and a cross-lingual alignment method."""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from otmoe.data.sampler import split_sizes
from otmoe.modeling.moe import MoEInfo
from otmoe.utils.common import clear_memory, get_logger, is_oom_error
from otmoe.utils.dist import DistInfo

logger = get_logger(__name__)


def accumulate_with_oom_retry(items: Sequence, micro_batch_size: int, params: List[torch.Tensor],
                              fn: Callable[[Sequence], Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
                              metric_names: Sequence[str], min_micro_batch_size: int = 1,
                              weight_fn: Optional[Callable[[Sequence], float]] = None,
                              on_retry: Optional[Callable[[], None]] = None) -> Dict[str, float]:
    """Gradient accumulation over micro-batches of `items` with OOM recovery.

    `fn(chunk)` returns (loss averaged over the chunk, metrics); each chunk's loss is scaled by w(chunk)/w(all) with
    w = `weight_fn` (default: number of items). With w = the loss's own denominator (e.g. the number of labelled
    tokens of a token-averaged loss) the accumulated gradient equals the full-batch one for ANY micro-batch size;
    with the default it does so for item-averaged losses. Losses defined per micro-batch (in-batch negatives,
    mixtures of item- and token-means) are by definition micro-batch dependent: the alignment protocol fixes the
    micro-batch, and a reduced one is reported (micro_batch_size in the metrics). On OOM the partial gradient of the step is dropped, the
    micro-batch size is halved and the WHOLE step is redone (so the gradient stays exact); items that still OOM
    at `min_micro_batch_size` are skipped. `on_retry()` is called before the step is redone (state the loss keeps
    across micro-batches, e.g. a negative queue, goes back to the start of the step). No collective inside: every
    rank recovers on its own.
    The result always has exactly `metric_names` + n_skipped + micro_batch_size (ranks all-reduce it by key)."""
    live = list(items)
    cap = max(1, min(micro_batch_size or len(live), len(live)))
    n_skipped = 0
    while True:
        for p in params:
            p.grad = None
        sums: Dict[str, float] = {k: 0.0 for k in metric_names}
        if not live:
            return {**sums, "n_skipped": float(n_skipped), "micro_batch_size": 0.0}
        n, pos, failed = len(live), 0, None
        wf = weight_fn or len
        total = float(wf(live)) or 1.0
        try:
            for size in split_sizes(n, -(-n // cap)):
                chunk = live[pos:pos + size]
                failed = chunk
                w = float(wf(chunk)) / total
                if w == 0.0:          # nothing to learn from (e.g. no labelled token): skip, avoids a NaN loss
                    pos += size
                    continue
                loss, metrics = fn(chunk)
                (loss * w).backward()
                for key in metric_names:
                    sums[key] += float(metrics[key]) * w
                pos += size
            sums["n_skipped"] = float(n_skipped)
            sums["micro_batch_size"] = float(cap)
            return sums
        except RuntimeError as e:
            if not is_oom_error(e):
                raise
        clear_memory()  # outside the except block, so the failed graph is already freed
        if on_retry is not None:
            on_retry()
        if len(failed) <= max(min_micro_batch_size, 1):
            logger.warning(f"align step: OOM on {len(failed)} item(s) at the minimum micro-batch -> skipped")
            ids = {id(x) for x in failed}
            live = [x for x in live if id(x) not in ids]
            n_skipped += len(failed)
        else:
            cap = max(len(failed) // 2, 1)
            logger.warning(f"align step: OOM with micro-batch {len(failed)} -> redoing the step with micro-batch {cap}")


@dataclass
class TrainContext:
    """Everything an align objective may need, built once by the trainer."""
    args: object
    model: torch.nn.Module            # PeftModel (LoRA on the middle band)
    tokenizer: object
    decoder: torch.nn.Module          # decoder stack (no LM head) of `model`
    lm_head: torch.nn.Module
    gates: Dict[int, torch.nn.Module]  # 0-based layer -> router (LoRA-wrapped where trained)
    moe: MoEInfo
    lora_layers: List[int]            # the middle band M
    dist: DistInfo
    output_dir: str
    cache_path: Callable[[str, dict], Optional[str]]  # (prefix, signature) -> pickle path or None


class AlignObjective:
    """An align step = forward + backward of the method's loss on one batch (gradients are accumulated,
    the trainer all-reduces them with MEAN over ranks and takes the optimizer step).

    Life cycle: setup(ctx) -> for every epoch: start_epoch(epoch, n_steps) -> step(k) for k < n_steps,
    with after_step(global_step) after every optimizer step (align or task).
    """

    name = "align"

    def add_args(self, parser) -> None:  # noqa: D401 - static hook, called before parsing
        pass

    def setup(self, ctx: TrainContext) -> None:
        raise NotImplementedError

    def natural_steps_per_epoch(self) -> int:
        """Align steps per epoch when there is no task step to pace the schedule."""
        raise NotImplementedError

    def start_epoch(self, epoch: int, n_steps: int) -> None:
        raise NotImplementedError

    def step(self, k: int) -> Dict[str, float]:
        """k-th align step of the current epoch. Returns local (this rank) metrics, averaged over ranks by the
        trainer. Must call backward itself."""
        raise NotImplementedError

    def extra_param_groups(self) -> List[Dict]:
        """Trainable tensors of the objective itself (not of the model), as optimizer groups
        {"params": [...], "lr_scale": x, "weight_decay": w}. Default: none (the optimizer holds only the model's
        parameters, exactly as before)."""
        return []

    def extra_state(self) -> Optional[Dict]:
        """Values of the extra parameters, saved in every checkpoint (resume)."""
        return None

    def load_extra_state(self, state: Optional[Dict]) -> None:
        pass

    def after_step(self, global_step: int) -> None:
        pass

    # ---------------------------------------------------------------------------- memory (utils/memory.py)
    def worst_case_items(self, m: int) -> Optional[list]:
        """The m items of the heaviest micro-batch this objective can see (None: no probe)."""
        return None

    def micro_loss(self, chunk) -> torch.Tensor:
        raise NotImplementedError

    def fit_memory(self, model, device) -> Optional[Dict]:
        """Probe the worst-case micro-batch before training. The alignment micro-batch is part of the objective
        (in-batch negatives, per-micro-batch means): gradient checkpointing (exact) is tried first; only if that is
        not enough is the micro-batch lowered (a protocol deviation, visible as micro_batch_size in the logs)."""
        from otmoe.utils.memory import fit_micro_batch

        micro = int(self.args.align_micro_batch_size)
        items = self.worst_case_items(micro)
        if not items:
            return None

        def make_step(m):
            return lambda: self.micro_loss(items[:m]).backward()

        res = fit_micro_batch(make_step, micro, self.params, device, model, exact_micro=False)
        self.args.align_micro_batch_size = res["micro"]
        return res

    def describe(self) -> Dict:
        return {}


def heaviest_items(items, tokenizer, max_length: int, m: int, texts_of) -> list:
    """The m items whose micro-batch is heaviest: score = summed token length (capped at max_length) of the texts
    the loss forwards for the item (`texts_of(item)` -> list of texts). A character pre-filter keeps it cheap."""
    if not items:
        return []
    chars = [sum(len(t) for t in texts_of(it)) for it in items]
    pool = sorted(range(len(items)), key=lambda i: -chars[i])[:max(8 * m, m)]
    scores = []
    for i in pool:
        ts = texts_of(items[i])
        ids = tokenizer(list(ts), add_special_tokens=False)["input_ids"] if ts else []
        scores.append(sum(min(max_length, len(x)) for x in ids))
    top = [pool[j] for j in sorted(range(len(pool)), key=lambda j: -scores[j])[:m]]
    return [items[i] for i in top]
