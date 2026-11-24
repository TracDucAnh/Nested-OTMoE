"""Methods.

Baselines
    midalign          trained: English task step + contrastive middle-layer alignment, English anchor
    router_steering   inference-time: steer routers toward English task experts (no training)
Main method
    nested_otmoe      trained: English task step + multi-anchor token-level OT alignment of routing
Ablation
    sft               trained: English task step only (= MidAlign / Nested-OTMoE without the align step)
"""

TRAINED_METHODS = ("sft", "midalign", "nested_otmoe")


def build_objective(method: str):
    if method == "sft":
        return None
    if method == "midalign":
        from otmoe.methods.midalign import MidAlignObjective

        return MidAlignObjective()
    if method == "nested_otmoe":
        from otmoe.methods.nested_otmoe import NestedOTMoEObjective

        return NestedOTMoEObjective()
    raise ValueError(f"unknown trained method '{method}' (choose from {TRAINED_METHODS})")


def add_method_args(parser, method: str) -> None:
    if method == "midalign":
        from otmoe.methods.midalign import add_midalign_args

        add_midalign_args(parser)
    elif method == "nested_otmoe":
        from otmoe.methods.nested_otmoe import add_nested_otmoe_args

        add_nested_otmoe_args(parser)
