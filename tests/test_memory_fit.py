"""Fitting jobs into one GPU share: probe-based micro-batch choice, exact gradient checkpointing for every arm."""

import json
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


class _Ckpt(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.enabled = False
        self.is_gradient_checkpointing = False

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.enabled = True


def _oom_above(limit, model):
    def make_step(m):
        def step():
            cap = limit * (2 if model.enabled else 1)          # checkpointing doubles what fits
            if m > cap:
                raise RuntimeError("CUDA out of memory (simulated)")
            (model.w * m).sum().backward()
        return step
    return make_step


def test_fit_policy_finetune_vs_alignment():
    from otmoe.utils.memory import fit_micro_batch

    m = _Ckpt()   # fine-tuning: halve first (exact accumulation), checkpointing only below min_micro
    r = fit_micro_batch(_oom_above(8, m), 64, [m.w], "cpu", m, exact_micro=True, min_micro=8)
    assert r["micro"] == 8 and not r["checkpointing"]
    m = _Ckpt()   # alignment: the micro-batch is part of the objective -> checkpointing first
    r = fit_micro_batch(_oom_above(20, m), 32, [m.w], "cpu", m, exact_micro=False)
    assert r["micro"] == 32 and r["checkpointing"] and m.enabled
    m = _Ckpt()   # alignment, checkpointing not enough -> smaller micro-batch (reported as a deviation)
    r = fit_micro_batch(_oom_above(5, m), 32, [m.w], "cpu", m, exact_micro=False)
    assert r["micro"] == 8 and r["checkpointing"]


def test_gpu_share_is_a_noop_on_cpu(monkeypatch):
    from otmoe.utils.memory import apply_gpu_share, gpu_share

    monkeypatch.setenv("OTMOE_GPU_SHARE", "0.5")
    assert gpu_share() == 0.5 and apply_gpu_share("cpu") is None


@pytest.mark.parametrize("method", ["cpt", "afp", "sara", "router_align", "hidden_ot", "nested_otmoe"])
def test_gradient_checkpointing_is_exact(clean, method):
    """Same alignment run with and without activation checkpointing -> the same adapter (every arm)."""
    import align
    from safetensors.torch import load_file

    outs = []
    for ckpt in (False, True):
        out = os.path.join(clean["root"], "ckpt_exact", f"{method}_{int(ckpt)}")
        args = ["--config", clean["align_cfg"], "--method", method, "--model_name_or_path", clean["model"],
                "--align_set", clean["align_set"], "--output_dir", out, "--device", "cpu"]
        align.main(args + (["--gradient_checkpointing"] if ckpt else []))
        outs.append(load_file(os.path.join(out, "final", "adapter_model.safetensors")))
        fit = json.load(open(os.path.join(out, "diagnostics", "memory_fit.json")))
        assert fit["micro"] == 2                                   # CPU: no budget, the configured micro-batch
    assert outs[0].keys() == outs[1].keys()
    for k in outs[0]:
        torch.testing.assert_close(outs[0][k], outs[1][k], rtol=1e-4, atol=1e-5)
