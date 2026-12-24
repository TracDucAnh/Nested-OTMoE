"""MoE introspection shared by all methods.

Supported router layouts (the module whose output is the router logits [B*T, E]):
    layers[i].mlp.gate                       Qwen1.5-MoE / Qwen2-MoE, Qwen3-MoE (Marco-Nano, Marco-Mini), OLMoE
    layers[i].block_sparse_moe.router.layer  GraniteMoE (Granite-3.x MoE)
If PEFT wraps a router with LoRA, the hooked module is the LoRA wrapper, so hooks see adapted logits.

Layer indices are 0-based decoder blocks everywhere in this package.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn.functional as F

from otmoe.utils.common import get_logger

logger = get_logger(__name__)


def get_num_layers(config) -> int:
    for attr in ("num_hidden_layers", "num_layers", "n_layer", "n_layers"):
        if hasattr(config, attr):
            return int(getattr(config, attr))
    raise ValueError("cannot find the number of layers in model.config")


def get_decoder(model):
    """Decoder stack (embeddings + blocks + final norm, no LM head) of a (possibly PEFT-wrapped) causal LM."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    decoder = getattr(inner, "model", None)
    if decoder is None and hasattr(inner, "get_decoder"):
        decoder = inner.get_decoder()
    if decoder is None:
        raise RuntimeError(f"no decoder found in {type(inner).__name__}")
    return decoder


class ScaledLMHead(torch.nn.Module):
    """LM head + the output scaling the model's own forward applies (GraniteMoE: logits / config.logits_scaling).
    Holds no parameters of its own: `head` stays the model's module (not registered here as a child)."""

    def __init__(self, head: torch.nn.Module, divide_by: float):
        super().__init__()
        object.__setattr__(self, "head", head)
        self.divide_by = float(divide_by)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.head(hidden) / self.divide_by


def get_lm_head(model):
    """Hidden states -> the SAME logits as model(...).logits (so LM losses computed from hidden states match the
    model's causal-LM loss). Granite MoE divides the head output by config.logits_scaling (6.0 for
    granite-3.1-3b-a800m); without it every LM term and NLL computed from hidden states would be 6x too sharp."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = inner.get_output_embeddings()
    scale = getattr(inner.config, "logits_scaling", None)
    if scale not in (None, 1, 1.0):
        return ScaledLMHead(head, scale)
    for attr in ("final_logit_softcapping", "logit_scale"):
        if getattr(inner.config, attr, None) not in (None, 1, 1.0):
            raise NotImplementedError(f"{type(inner).__name__}: {attr} is not applied by get_lm_head")
    return head


def get_decoder_layers(model) -> torch.nn.ModuleList:
    layers = getattr(get_decoder(model), "layers", None)
    if not isinstance(layers, torch.nn.ModuleList):
        raise RuntimeError("decoder has no `layers` ModuleList")
    return layers


def router_out_features(gate) -> int:
    n = getattr(gate, "out_features", None)
    if n is None and hasattr(gate, "base_layer"):
        n = getattr(gate.base_layer, "out_features", None)
    if n is None and hasattr(gate, "weight"):
        n = gate.weight.shape[0]
    if n is None:
        raise RuntimeError(f"cannot infer the number of experts from router {type(gate).__name__}")
    return int(n)


def router_weight(gate) -> torch.Tensor:
    """Base (non-LoRA) router weight [E, H]."""
    base = getattr(gate, "base_layer", gate)
    return base.weight


ROUTER_PATHS = (("mlp", "gate"), ("block_sparse_moe", "router", "layer"))


def _router_of(layer):
    for path in ROUTER_PATHS:
        mod = layer
        for attr in path:
            mod = getattr(mod, attr, None)
            if mod is None:
                break
        if mod is not None and (hasattr(mod, "weight") or hasattr(mod, "base_layer")):
            return mod
    return None


def get_router_gates(model) -> Dict[int, torch.nn.Module]:
    gates = {}
    for li, layer in enumerate(get_decoder_layers(model)):
        gate = _router_of(layer)
        if gate is not None:
            gates[li] = gate
    if not gates:
        raise RuntimeError(f"no MoE router found (looked for {['.'.join(p) for p in ROUTER_PATHS]})")
    return gates


@dataclass
class MoEInfo:
    num_layers: int
    moe_layers: List[int]
    num_experts: int
    top_k: int


def infer_moe_info(model, num_experts: Optional[int] = None, top_k: Optional[int] = None) -> MoEInfo:
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    config = inner.config
    gates = get_router_gates(model)
    if num_experts is None:
        num_experts = router_out_features(gates[min(gates)])
    if top_k is None:
        for attr in ("num_experts_per_tok", "moe_top_k", "top_k", "num_selected_experts"):
            if hasattr(config, attr):
                top_k = int(getattr(config, attr))
                break
    if top_k is None:
        raise RuntimeError("cannot infer top_k from model.config; pass it explicitly")
    return MoEInfo(get_num_layers(config), sorted(gates), int(num_experts), int(top_k))


def default_middle_band(num_layers: int) -> List[int]:
    """[L/3, 2L/3) -- the default middle band M when no `layers` is configured."""
    return list(range(num_layers // 3, (2 * num_layers) // 3))


class RouterTap:
    """Context manager that records the router logits ([B*T, E], autograd kept) of selected layers.

        with RouterTap(gates, layers=[8, 9]) as tap:
            decoder(input_ids=..., attention_mask=...)
        tap.logits[8]   # [B*T, E]

    `stop_after` (0-based block) aborts the forward right after that block's router fired
    (cheap forward when only routing of the first layers is needed).
    """

    def __init__(self, gates: Dict[int, torch.nn.Module], layers: Iterable[int], stop_after: Optional[int] = None,
                 capture_inputs: bool = False):
        self.gates = gates
        self.layers = sorted(set(layers))
        missing = [l for l in self.layers if l not in gates]
        if missing:
            raise ValueError(f"layers {missing} have no MoE router")
        self.stop_after = stop_after
        self.capture_inputs = capture_inputs
        self.logits: Dict[int, torch.Tensor] = {}
        self.inputs: Dict[int, torch.Tensor] = {}
        self._handles = []

    def _hook(self, li):
        def hook(module, inputs, output):
            self.logits[li] = output
            if self.capture_inputs:
                self.inputs[li] = inputs[0]
            if self.stop_after is not None and li == self.stop_after:
                raise StopForward()
        return hook

    def __enter__(self):
        self.logits, self.inputs = {}, {}
        self._handles = [self.gates[l].register_forward_hook(self._hook(l)) for l in self.layers]
        return self

    def __exit__(self, exc_type, exc, tb):
        for h in self._handles:
            h.remove()
        self._handles = []
        return exc_type is StopForward  # swallow the early-exit signal


class StopForward(Exception):
    """Raised from a hook to stop a forward pass early (caught by RouterTap / run_until)."""


def run_until(module, stop_layer_module: torch.nn.Module, **forward_kwargs) -> torch.Tensor:
    """Run `module(**forward_kwargs)` and return the output of `stop_layer_module`, aborting right after it."""
    captured = {}

    def grab(mod, inp, out):
        captured["h"] = out[0] if isinstance(out, (tuple, list)) else out
        raise StopForward()

    handle = stop_layer_module.register_forward_hook(grab)
    try:
        module(**forward_kwargs)
    except StopForward:
        pass
    finally:
        handle.remove()
    if "h" not in captured:
        raise RuntimeError("stop layer was never reached")
    return captured["h"]


def compute_load_balancing_loss(router_logits: List[torch.Tensor], attention_mask: torch.Tensor,
                                num_experts: int, top_k: int) -> torch.Tensor:
    """Switch-style load-balancing loss E * sum_e f_e * P_e over the non-padding tokens of every given
    router layer, concatenated (same as HF `load_balancing_loss_func`)."""
    mask = attention_mask.reshape(-1).bool()
    valid = []
    for logits in router_logits:
        logits = logits.reshape(-1, logits.shape[-1])
        if logits.shape[0] == mask.shape[0]:
            logits = logits[mask.to(logits.device)]
        if logits.shape[0] > 0:
            valid.append(logits)
    if not valid:
        return torch.zeros((), device=attention_mask.device)
    probs = F.softmax(torch.cat(valid, dim=0).float(), dim=-1)
    _, selected = torch.topk(probs, top_k, dim=-1)
    f = F.one_hot(selected, num_experts).float().sum(dim=1).mean(dim=0)
    p = probs.mean(dim=0)
    return num_experts * torch.sum(f * p)
