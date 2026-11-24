"""torch.distributed helpers.

Training does NOT use DDP: gradients are all-reduced by hand (`sync_grads`) because task steps and
align steps need different reductions (SUM of token-normalized losses vs. MEAN). Single-process runs
(no torchrun) work unchanged.
"""

import os
import pickle
from dataclasses import dataclass
from datetime import timedelta
from typing import Callable, Dict, List, Optional

import torch
import torch.distributed as dist

from otmoe.utils.common import get_logger

logger = get_logger(__name__)


@dataclass
class DistInfo:
    is_distributed: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def setup_distributed(device: Optional[str] = None, timeout_minutes: int = 30) -> DistInfo:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://", timeout=timedelta(minutes=timeout_minutes))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dev = torch.device(f"cuda:{local_rank}")
        else:
            dev = torch.device("cpu")
        info = DistInfo(True, dist.get_rank(), local_rank, world_size, dev)
        logger.info(f"process group: backend={backend} rank={info.rank}/{world_size} local_rank={local_rank}")
        return info
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return DistInfo(False, 0, 0, 1, dev)


def cleanup_distributed(info: DistInfo) -> None:
    if info.is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def barrier(info: DistInfo) -> None:
    if info.is_distributed:
        dist.barrier()


def sync_grads(params: List[torch.Tensor], world_size: int, average: bool) -> None:
    """All-reduce gradients (flattened per dtype). Params without grad (e.g. LoRA of an expert that got no
    token on this rank) are zero-filled first so every rank reduces buffers of identical layout."""
    from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    by_dtype: Dict[torch.dtype, List[torch.Tensor]] = {}
    for p in params:
        by_dtype.setdefault(p.grad.dtype, []).append(p.grad)
    for grads in by_dtype.values():
        flat = _flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        if average:
            flat.div_(world_size)
        for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
            g.copy_(synced)


def broadcast_params(params: List[torch.Tensor], src: int = 0) -> None:
    """Make the (random) LoRA init identical on every rank."""
    from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

    by_dtype: Dict[torch.dtype, List[torch.Tensor]] = {}
    for p in params:
        by_dtype.setdefault(p.dtype, []).append(p)
    for ps in by_dtype.values():
        datas = [p.data for p in ps]
        flat = _flatten_dense_tensors(datas)
        dist.broadcast(flat, src=src)
        for d, synced in zip(datas, _unflatten_dense_tensors(flat, datas)):
            d.copy_(synced)


def all_reduce_sum(values: List[float], info: DistInfo) -> List[float]:
    t = torch.tensor(values, dtype=torch.float64, device=info.device)
    if info.is_distributed:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def all_gather_objects(obj, info: DistInfo) -> list:
    if not info.is_distributed:
        return [obj]
    out = [None] * info.world_size
    dist.all_gather_object(out, obj)
    return out


def broadcast_object(obj, info: DistInfo, src: int = 0):
    if not info.is_distributed:
        return obj
    box = [obj if info.rank == src else None]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def cached_build(cache_path: Optional[str], build_fn: Callable, info: DistInfo):
    """Rank 0 builds (or loads) the object and pickles it; the other ranks read the pickle.
    `cache_path=None` disables caching (every rank builds)."""

    def _load():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    if cache_path is None:
        return build_fn()
    if os.path.exists(cache_path):
        if info.is_main:
            logger.info(f"cache hit: {cache_path}")
        return _load()

    obj, err = None, None
    if info.is_main:
        try:
            obj = build_fn()
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            tmp = cache_path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, cache_path)
            logger.info(f"cache written: {cache_path}")
        except BaseException as e:  # still reach the barrier so the other ranks do not hang
            err = e
    barrier(info)
    if err is not None:
        raise err
    if not info.is_main:
        if not os.path.exists(cache_path):
            raise RuntimeError(f"rank 0 failed to build {cache_path}")
        obj = _load()
    return obj
