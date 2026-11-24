"""Deterministic batch plans (identical on every rank, fully defined by seed + epoch, so resuming in the
middle of an epoch replays exactly the same batches)."""

import random
from typing import List, Optional, Sequence, Tuple

import numpy as np


def split_sizes(total: int, parts: int) -> List[int]:
    base, rem = divmod(total, parts)
    return [base + 1 if i < rem else base for i in range(parts)]


class TokenBudgetBatchSampler:
    """Task-step batches.

    Per epoch: shuffle all examples, cut into pools of `pool_size`, sort each pool by length and cut it into
    batches of `batch_size` examples (or, if `max_tokens > 0`, greedily up to `max_tokens` padded tokens),
    then shuffle all batches. Step s gives rank r the batch s*W + r. `steps_per_epoch` is the minimum over
    epochs so the LR schedule and resume are stable. `plan(epoch)` -> [(example_ids, global_label_tokens)].
    """

    def __init__(self, lengths, label_tokens, world_size: int, rank: int, seed: int, num_epochs: int,
                 batch_size: int = 8, max_tokens: int = 0, max_batch_size: int = 512, pool_size: int = 20000,
                 pad_multiple: int = 8):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.label_tokens = np.asarray(label_tokens, dtype=np.int64)
        self._padded = (((self.lengths + pad_multiple - 1) // pad_multiple) * pad_multiple).tolist()
        self.batch_size, self.max_tokens, self.max_batch_size = max(int(batch_size), 1), max_tokens, max_batch_size
        self.world_size, self.rank, self.seed = max(world_size, 1), rank, seed
        self.pool_size = max(pool_size, 1)
        counts = [len(self._global_batches(e)) // self.world_size for e in range(max(num_epochs, 1))]
        self.steps_per_epoch = min(counts)
        if self.steps_per_epoch <= 0:
            raise RuntimeError("not enough task data for a single step (lower batch_size)")
        first = self._global_batches(0)
        padded_total = sum(len(b) * max(self._padded[i] for i in b) for b in first)
        self.padding_efficiency = float(self.lengths.sum()) / max(padded_total, 1)
        self.mean_batch_size = len(self.lengths) / max(len(first), 1)

    def _global_batches(self, epoch: int) -> List[List[int]]:
        rng = random.Random(self.seed + epoch)
        idx = list(range(len(self.lengths)))
        rng.shuffle(idx)
        batches = []
        for ps in range(0, len(idx), self.pool_size):
            pool = sorted(idx[ps:ps + self.pool_size], key=self._padded.__getitem__)
            cur: List[int] = []
            for i in pool:
                if self.max_tokens > 0:
                    flush = bool(cur) and ((len(cur) + 1) * self._padded[i] > self.max_tokens
                                           or len(cur) >= self.max_batch_size)
                else:
                    flush = len(cur) >= self.batch_size
                if flush:
                    batches.append(cur)
                    cur = []
                cur.append(i)
            if cur and (self.max_tokens > 0 or len(cur) >= self.batch_size):
                batches.append(cur)
        rng.shuffle(batches)
        return batches

    def plan(self, epoch: int) -> List[Tuple[List[int], int]]:
        batches, W = self._global_batches(epoch), self.world_size
        steps = []
        for s in range(self.steps_per_epoch):
            group = batches[s * W:(s + 1) * W]
            steps.append((group[self.rank], max(int(sum(int(self.label_tokens[b].sum()) for b in group)), 1)))
        return steps


class BalancedStreamPlan:
    """Align-step batches drawn from a (small) pool of `n_items`, repeated as needed.

    Every align step consumes `per_rank * world_size` items. With `group_ids` (e.g. language of each item),
    each group gets ~the same share per epoch (cycling through permutations of its items); otherwise the
    whole pool is cycled. `epoch_batches(epoch, n_steps)` -> per step, the item ids of this rank.
    """

    def __init__(self, n_items: int, world_size: int, rank: int, seed: int, per_rank: int,
                 group_ids: Optional[Sequence[int]] = None, stream_tag: int = 2):
        if n_items <= 0:
            raise RuntimeError("empty align pool")
        self.n_items, self.W, self.rank, self.seed, self.per_rank = n_items, world_size, rank, seed, per_rank
        self.tag = stream_tag
        self._groups = None
        if group_ids is not None:
            gid = np.asarray(group_ids)
            order = np.argsort(gid, kind="stable")
            _, starts = np.unique(gid[order], return_index=True)
            self._groups = np.split(order, starts[1:])

    def natural_steps_per_epoch(self) -> int:
        return max(self.n_items // (self.per_rank * self.W), 1)

    def _stream(self, epoch: int, total: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, epoch, self.tag])
        if self._groups is None:
            reps = -(-total // self.n_items)
            return np.concatenate([rng.permutation(self.n_items) for _ in range(reps)])[:total]
        quota = split_sizes(total, len(self._groups))
        rng.shuffle(quota)
        parts = []
        for g, q in zip(self._groups, quota):
            if q == 0:
                continue
            reps = -(-q // len(g))
            parts.append(np.concatenate([rng.permutation(g) for _ in range(reps)])[:q])
        return rng.permutation(np.concatenate(parts))

    def epoch_batches(self, epoch: int, n_steps: int) -> List[np.ndarray]:
        per_step = self.per_rank * self.W
        stream = self._stream(epoch, per_step * n_steps)
        return [stream[k * per_step:(k + 1) * per_step][self.rank::self.W] for k in range(n_steps)]
