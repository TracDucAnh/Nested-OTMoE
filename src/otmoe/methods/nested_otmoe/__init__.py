"""Main method: Nested-OTMoE.

    Step 0  probing.py     routing signatures p_x^l, entropy H_x, perplexity -> competence s_x; expert cost C^l
    Step 1  macro.py         D(a, b) from entropic Wasserstein between signatures; anchor mixture w(t),
                           eligibility / flag, significant anchors S(t)
    Step 2  objective.py  token-level OT between router distributions of parallel sentences, weighted by w(t),
                           with N-way role rotation; plugs into the generic trainer as an align objective
             ot.py         batched log-domain Sinkhorn (+ optional KL prior)
"""

from otmoe.methods.nested_otmoe.macro import MacroConfig, Mixture, build_mixture, macro_stage
from otmoe.methods.nested_otmoe.objective import NestedOTMoEObjective, add_nested_otmoe_args, discover_mixture
from otmoe.methods.nested_otmoe.ot import entropic_ot, sinkhorn_log
from otmoe.methods.nested_otmoe.probing import ProbeResult, expert_cost, probe_languages

__all__ = [
    "MacroConfig",
    "Mixture",
    "NestedOTMoEObjective",
    "ProbeResult",
    "add_nested_otmoe_args",
    "build_mixture",
    "discover_mixture",
    "entropic_ot",
    "expert_cost",
    "macro_stage",
    "probe_languages",
    "sinkhorn_log",
]
