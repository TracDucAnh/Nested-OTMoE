"""Fit every job into its share of one GPU (80 GB by default), measured instead of guessed.

    share = OTMOE_GPU_SHARE (set by the scheduler: 1.0 for a whole-GPU job, 1/slots_per_gpu otherwise)

* `apply_gpu_share` caps this process' CUDA caching allocator at `share` of the device
  (torch.cuda.set_per_process_memory_fraction), so jobs sharing a GPU never eat each other's memory: a job that
  needs more gets an OOM inside its own cap, which the OOM handlers below turn into smaller micro-batches.
* `probe` runs one worst-case step (forward + backward of the largest micro-batch the job will see) and reports
  whether its peak stays under HEADROOM x budget (room for fragmentation, variable lengths, optimizer state).
* `fit_micro_batch` lowers a micro-batch (or turns on gradient checkpointing first, when the micro-batch is part of
  the objective) until the probe fits, BEFORE training starts, so a run does not discover its memory limit mid-way.
"""

import os
from typing import Callable, Dict, Optional, Sequence

import torch

from otmoe.utils.common import clear_memory, get_logger, is_oom_error

logger = get_logger(__name__)

HEADROOM = 0.90          # a probed step may use at most 90% of the job's budget


def gpu_share() -> float:
    try:
        return min(1.0, max(0.05, float(os.environ.get("OTMOE_GPU_SHARE", "1"))))
    except ValueError:
        return 1.0


def apply_gpu_share(device) -> Optional[int]:
    """Cap the allocator at this job's share of the GPU. Returns the budget in bytes (None on CPU)."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    share = gpu_share()
    # a co-located job's CUDA context (~0.5-1 GB) lives outside the allocator: leave 2% when sharing
    frac = share if share >= 0.999 else max(0.05, share - 0.02)
    torch.cuda.set_per_process_memory_fraction(frac, idx)
    total = torch.cuda.get_device_properties(idx).total_memory
    budget = int(frac * total)
    logger.info(f"GPU {idx}: {total / 2 ** 30:.0f} GB, job share {share:.2f} -> budget {budget / 2 ** 30:.1f} GB")
    return budget


def budget_bytes(device) -> Optional[int]:
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    frac = gpu_share() if gpu_share() >= 0.999 else max(0.05, gpu_share() - 0.02)
    return int(frac * torch.cuda.get_device_properties(idx).total_memory)


def optimizer_state_bytes(params: Sequence[torch.Tensor]) -> int:
    """AdamW keeps exp_avg + exp_avg_sq per trainable parameter (allocated at the first step, after the probe)."""
    return sum(2 * p.numel() * p.element_size() for p in params if p.requires_grad)


def probe(step: Callable[[], None], params: Sequence[torch.Tensor], device, budget: Optional[int],
          extra_bytes: int = 0) -> Dict:
    """Run `step()` (forward + backward of a worst-case micro-batch) once; gradients are discarded.
    `extra_bytes` = memory the real run adds later (optimizer state). -> {"ok", "peak_gb", "oom"}.
    On CPU (no budget) only OOM counts."""
    cuda = torch.device(device).type == "cuda" and torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    oom = False
    try:
        step()
    except RuntimeError as e:
        if not is_oom_error(e):
            raise
        oom = True
    for p in params:
        p.grad = None
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    clear_memory()
    ok = not oom and (budget is None or peak is None or peak + extra_bytes <= HEADROOM * budget)
    return {"ok": ok, "oom": oom, "peak_gb": None if peak is None else round(peak / 2 ** 30, 2)}


def enable_gradient_checkpointing(model) -> bool:
    """Non-reentrant activation checkpointing on the HF model under `model` (exact: same loss and gradients)."""
    target = model
    for _ in range(4):                       # HeadModel.lm -> PeftModel -> LoraModel -> PreTrainedModel
        if hasattr(target, "gradient_checkpointing_enable") and hasattr(target, "is_gradient_checkpointing"):
            break
        target = getattr(target, "lm", None) or getattr(target, "base_model", None) or getattr(target, "model", None)
        if target is None:
            return False
    try:
        target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(target, "config"):
            target.config.use_cache = False
        return True
    except (ValueError, AttributeError, TypeError) as e:
        logger.warning(f"gradient checkpointing not available: {e}")
        return False


def fit_micro_batch(make_step: Callable[[int], Callable[[], None]], micro: int, params, device, model,
                    exact_micro: bool, min_micro: int = 1, budget: Optional[int] = None,
                    extra_bytes: Optional[int] = None) -> Dict:
    """Largest safe configuration for the worst-case micro-batch, decided before training.

    exact_micro=True  (fine-tuning: accumulation is exact for any micro-batch) -> halve the micro-batch first, turn on
                      gradient checkpointing only below `min_micro`;
    exact_micro=False (alignment: the micro-batch is part of the objective)     -> gradient checkpointing first, then
                      halve (a protocol deviation, reported by the caller).
    -> {"micro": int, "checkpointing": bool, "probes": [...]}"""
    budget = budget if budget is not None else budget_bytes(device)
    extra = optimizer_state_bytes(params) if extra_bytes is None else extra_bytes
    probes, ckpt, m = [], False, micro
    while True:
        r = probe(make_step(m), params, device, budget, extra)
        probes.append({"micro": m, "checkpointing": ckpt, **r})
        if r["ok"]:
            break
        if not exact_micro and not ckpt:
            ckpt = enable_gradient_checkpointing(model)
            if ckpt:
                continue
        if exact_micro and m > min_micro:
            m = max(min_micro, m // 2)
            continue
        if exact_micro and not ckpt:
            ckpt = enable_gradient_checkpointing(model)
            if ckpt:
                continue
        if m > 1:
            m //= 2
            continue
        logger.warning("memory probe: even micro-batch 1 exceeds the budget; continuing (OOM handlers active)")
        break
    logger.info("memory probe: " + "; ".join(
        f"micro {p['micro']}{' +ckpt' if p['checkpointing'] else ''}: "
        f"{'OOM' if p['oom'] else str(p['peak_gb']) + ' GB'}{' ok' if p['ok'] else ''}" for p in probes))
    return {"micro": m, "checkpointing": ckpt, "budget_gb": None if budget is None else round(budget / 2 ** 30, 1),
            "optimizer_state_gb": round(extra / 2 ** 30, 2), "probes": probes}
