"""AFP L_MCL with a MoCo-style queue: 127 negatives per anchor as in the paper (batch 128, embeddings all-gathered
across GPUs) whatever our micro-batch; queued keys are detached; keys of the same English record (translations of
the query in other languages) or of the same target sentence are never negatives."""

import torch
from test_align_speed import _objective

from otmoe.align.data import ENGLISH


def _batches(obj, k):
    items = [(obj.records[ri], t) for ri, t in obj.items]
    return [items[i:i + k] for i in range(0, len(items) - k + 1, k)]


def test_number_of_negatives_is_fixed_by_the_queue(clean, tmp_path):
    obj, _ = _objective(clean, "afp", tmp_path)
    assert obj.n_negatives == 127                                   # default = paper (global batch 128)
    obj.setup_queue(9)
    seen = []
    for chunk in _batches(obj, 2)[:12]:
        obj.loss(chunk)
        seen.append(obj.last_negatives)
        assert sum(e[0].shape[0] for e in obj.queue) - obj.queue[0][0].shape[0] < 9   # bounded FIFO
    assert seen[0] == 1                                             # empty queue: in-batch only (n - 1)
    assert max(seen) <= 9 and seen[-1] > 5                          # filled: ~9 minus masked same-record keys
    # a smaller micro-batch takes more keys from the queue: the total stays the same
    q4 = obj.queued(4)
    q2 = obj.queued(2)
    assert q2[0].shape[0] == 8 and q4[0].shape[0] == 6


def test_queue_masks_translations_and_carries_no_gradient(clean, tmp_path):
    obj, _ = _objective(clean, "afp", tmp_path)
    obj.setup_queue(50)
    a, b = _batches(obj, 2)[:2]
    obj.loss(a)
    keys, kid, qid = obj.queued(2)
    assert not keys.requires_grad
    q = torch.randn(2, keys.shape[1])
    k = torch.randn(2, keys.shape[1])
    en = [rec[ENGLISH] for rec, _ in a]                             # same English records as the queued keys
    xs = ["other sentence one", "other sentence two"]
    K = keys.shape[0]
    assert K == 2
    # row i: 1 in-batch negative + the K queued keys, minus the one of its own English record (a translation)
    _, extra = obj.info_nce(q, k, en, xs, 0.05, queue=obj.queued(2), return_extra=True)
    assert extra["negatives"] == 1 + (K - 1)
    en2 = [rec[ENGLISH] for rec, _ in b]
    if set(en2).isdisjoint(en):                                     # unrelated records: every queued key counts
        _, extra = obj.info_nce(q, k, en2, xs, 0.05, queue=obj.queued(2), return_extra=True)
        assert extra["negatives"] == 1 + K
    # same target sentence as a queued key -> masked as well
    xs_same = [rec[t] for rec, t in a]
    _, extra = obj.info_nce(q, k, en2, xs_same, 0.05, queue=obj.queued(2), return_extra=True)
    assert extra["negatives"] <= 1 + (K - 1)


def test_queue_off_equals_in_batch_and_probe_does_not_enqueue(clean, tmp_path):
    obj, _ = _objective(clean, "afp", tmp_path)
    chunk = _batches(obj, 2)[0]
    obj.setup_queue(0)
    l0 = obj.loss(chunk)[0].detach()
    obj.setup_queue(127)
    l1 = obj.loss(chunk)[0].detach()                                # empty queue -> same loss as in-batch only
    assert torch.allclose(l0, l1)
    obj.setup_queue(127)
    obj.micro_loss(chunk)                                           # memory probe path
    assert obj.queue == []
