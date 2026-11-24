import torch

from otmoe.evaluation.runner import assign_shard
from otmoe.training.objective import accumulate_with_oom_retry


def _setup():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(4))
    xs = [torch.randn(4) for _ in range(10)]
    return w, xs


def _fn(w, oom_above=None):
    def fn(chunk):
        if oom_above is not None and len(chunk) > oom_above:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        loss = torch.stack([(w * x).sum() ** 2 for x in chunk]).mean()
        return loss, {"loss_metric": loss.detach()}
    return fn


def test_oom_retry_gives_the_same_gradient():
    w, xs = _setup()
    ref = accumulate_with_oom_retry(xs, 8, [w], _fn(w), ["loss_metric"])
    g_ref = w.grad.clone()
    out = accumulate_with_oom_retry(xs, 8, [w], _fn(w, oom_above=2), ["loss_metric"])  # 8 -> 4 -> 2
    assert torch.allclose(w.grad, g_ref, atol=1e-6)
    assert abs(out["loss_metric"] - ref["loss_metric"]) < 1e-6
    assert out["micro_batch_size"] == 2 and out["n_skipped"] == 0


def test_oom_retry_skips_and_keeps_metric_keys():
    w, xs = _setup()
    out = accumulate_with_oom_retry(xs, 4, [w], _fn(w, oom_above=0), ["loss_metric"], min_micro_batch_size=1)
    assert out == {"loss_metric": 0.0, "n_skipped": 10.0, "micro_batch_size": 0.0}  # same keys on every rank


def test_shards_partition_the_work():
    work = [(b, l) for b in ("xnli", "xquad", "mmmlu") for l in ("a", "b", "c", "d", "e")]
    parts = [assign_shard(work, 3, i) for i in range(3)]
    assert set().union(*parts) == set(work) and sum(len(p) for p in parts) == len(work)
