"""LoRA restricted to the middle band M: attention, router and routed experts of the chosen blocks,
with one rank per module group (router / attention / experts)."""

import argparse
import re
from typing import Dict, List, Sequence, Tuple

import torch

from otmoe.utils.common import get_logger

logger = get_logger(__name__)

LAYER_IDX_PATTERN = re.compile(r"\.(?:layers|h|blocks|block)\.(\d+)\.")
ATTN_PATTERN = re.compile(r"(self_attn|attention|attn)\.")


def is_routed_expert(name: str) -> bool:
    return ".experts." in name or ".expert." in name


def is_shared_expert(name: str) -> bool:
    return ".shared_expert." in name or ".shared_experts." in name


def is_router(name: str) -> bool:
    return name.split(".")[-1] in ("gate", "router", "gating") and not is_routed_expert(name) and not is_shared_expert(name)


def is_expert(name: str, include_shared: bool) -> bool:
    return is_routed_expert(name) or (include_shared and is_shared_expert(name))


def find_lora_targets(model, layers: Sequence[int], include_shared_expert: bool = False
                      ) -> Tuple[List[str], List[str], List[str]]:
    """-> (attention, expert, router) Linear module names inside the given blocks."""
    layer_set = set(layers)
    attn, experts, routers = [], [], []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        m = LAYER_IDX_PATTERN.search("." + name)
        if not m or int(m.group(1)) not in layer_set:
            continue
        if is_router(name):
            routers.append(name)
        elif is_expert(name, include_shared_expert):
            experts.append(name)
        elif ATTN_PATTERN.search(name):
            attn.append(name)
    return attn, experts, routers


def build_rank_pattern(attn, experts, routers, r_attn: int, r_expert: int, r_router: int) -> Dict[str, int]:
    """Compact regex rank_pattern ('layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.gate_proj' ...) instead of one key per
    module: PEFT matches every module against every key, so ~1.5k literal keys take minutes to initialise."""
    def pattern(name: str) -> str:
        parts = (name.split(".", 1)[1] if "." in name else name).split(".")
        return r"\.".join(r"\d+" if p.isdigit() else re.escape(p) for p in parts)

    rp: Dict[str, int] = {}
    for names, r in ((routers, r_router), (attn, r_attn), (experts, r_expert)):
        for n in names:
            rp[pattern(n)] = r
    return rp


def add_lora_args(parser) -> None:
    g = parser.add_argument_group("LoRA (middle band)")
    g.add_argument("--layers", type=str, default=None,
                   help="0-indexed blocks that get LoRA = the middle band M, e.g. '8-15'. Default [L/3, 2L/3).")
    g.add_argument("--lora_r", type=int, default=16, help="fallback rank")
    g.add_argument("--lora_r_router", type=int, default=4)
    g.add_argument("--lora_r_attn", type=int, default=16)
    g.add_argument("--lora_r_expert", type=int, default=16)
    g.add_argument("--lora_alpha", type=int, default=32)
    g.add_argument("--lora_dropout", type=float, default=0.05)
    g.add_argument("--include_shared_expert", action="store_true", default=False)
    g.add_argument("--lora_router", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-lora_router keeps the routers frozen (routing still adapts through the attention / "
                        "expert LoRA of the band, which changes the router inputs)")


def attach_lora(model, args, layers: Sequence[int], resume_dir: str = None):
    """Wrap `model` with LoRA on `layers` (or load the adapter of `resume_dir`). Returns the PeftModel."""
    from peft import LoraConfig, PeftModel, get_peft_model

    attn, experts, routers = find_lora_targets(model, layers, args.include_shared_expert)
    if not getattr(args, "lora_router", True):
        routers = []
    targets = attn + experts + routers
    if not targets:
        raise RuntimeError(f"no attention/router/expert Linear found in layers {list(layers)}")
    logger.info(f"LoRA targets: {len(attn)} attention (r={args.lora_r_attn}), {len(experts)} experts "
                f"(r={args.lora_r_expert}), {len(routers)} routers (r={args.lora_r_router})")
    if resume_dir:
        return PeftModel.from_pretrained(model, resume_dir, is_trainable=True)
    config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
        task_type="CAUSAL_LM", target_modules=targets,
        rank_pattern=build_rank_pattern(attn, experts, routers, args.lora_r_attn, args.lora_r_expert,
                                        args.lora_r_router),
    )
    return get_peft_model(model, config)
