#!/usr/bin/env python3
"""How sharp is the Nested-OTMoE token plan (Step 2) on the real backbone, per eps setting?

Base model (adapter-free = the start of training), FLORES-200 dev (public tarball), the anchor mixture of
modal_runs/diag_anchors.py (/vol/diag/anchors/mixture.json; run `modal run modal_runs/app.py::anchors` first). For each setting it reports,
over (target sentence, anchor sentence, layer of M):
  row_entropy   mean over target tokens of H(P_i. / a_i) / log(#anchor tokens): 1 = uniform row, 0 = one-to-one
  kl_indep      KL(P || a (x) b): 0 = the plan is the independent coupling (the loss then only matches mean routings)
  value_ratio   <P, kappa> / <a (x) b, kappa>: 1 = no alignment gain over the independent coupling
  marg_err      L1 error of the row + column marginals after the Sinkhorn iterations (convergence)
  sink_share    share of <P, kappa> carried by the first token of the target (settings that keep it)

    python modal_runs/diag_micro.py --out /vol/diag/micro.json
"""

import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from diag_anchors import LANGS, flores_records  # noqa: E402
from otmoe.methods.nested_otmoe.diagnostics import routing_probs  # noqa: E402
from otmoe.methods.nested_otmoe.macro import Mixture  # noqa: E402
from otmoe.methods.nested_otmoe.ot import drop_first_token, micro_plan, routing_cost, uniform_marginals  # noqa: E402
from otmoe.methods.nested_otmoe.probing import expert_cost  # noqa: E402
from otmoe.modeling.loading import load_model, load_tokenizer  # noqa: E402
from otmoe.modeling.moe import default_middle_band, get_router_gates, infer_moe_info  # noqa: E402

TARGETS = ["deu_Latn", "fra_Latn", "spa_Latn", "zho_Hans", "jpn_Jpan", "vie_Latn", "ind_Latn", "rus_Cyrl",
           "hin_Deva", "swh_Latn", "tha_Thai", "afr_Latn"]
# (name, eps_scale, eps, iters, skip_first); the first is the setting of the run analysed on 2026-12-25
SETTINGS = [("absolute eps=0.1, 20 it, with sink (trained)", "absolute", 0.1, 20, False),
            ("absolute eps=0.1, 50 it, no sink", "absolute", 0.1, 50, True),
            ("absolute eps=0.01, 50 it, no sink", "absolute", 0.01, 50, True)] + \
           [(f"relative eps={r}, 50 it, no sink", "relative", r, 50, True) for r in (0.02, 0.05, 0.1, 0.2, 0.5)] + \
           [("relative eps=0.05, 100 it, no sink", "relative", 0.05, 100, True)]


def stats(plan, kappa, mask_t, mask_a, skip_first):
    mt, ma = (drop_first_token(mask_t), drop_first_token(mask_a)) if skip_first else (mask_t.float(), mask_a.float())
    a, b = uniform_marginals(mt), uniform_marginals(ma)
    indep = a.unsqueeze(-1) * b.unsqueeze(-2)
    row = plan / a.clamp_min(1e-30).unsqueeze(-1)
    h = -(row * row.clamp_min(1e-30).log()).sum(-1)                               # [N, Tt]
    n_b = ma.sum(-1).clamp_min(2)
    row_ent = ((h / n_b.log().unsqueeze(-1)) * mt).sum(-1) / mt.sum(-1).clamp_min(1)
    kl = (plan * (plan.clamp_min(1e-30) / indep.clamp_min(1e-30)).log()).sum(dim=(-2, -1))
    val = (plan * kappa).sum(dim=(-2, -1))
    ratio = val / (indep * kappa).sum(dim=(-2, -1)).clamp_min(1e-12)
    err = (plan.sum(-1) - a).abs().sum(-1) + (plan.sum(-2) - b).abs().sum(-1)
    first = mask_t.float().argmax(-1)
    sink = (plan * kappa)[torch.arange(plan.shape[0]), first].sum(-1) / val.clamp_min(1e-12)
    return {"row_entropy": row_ent, "kl_indep": kl, "value_ratio": ratio, "marg_err": err, "sink_share": sink}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="ibm-granite/granite-3.1-3b-a800m-base")
    p.add_argument("--out", required=True)
    p.add_argument("--data_root", default="/vol/data/flores200")
    p.add_argument("--mixture", default="/vol/diag/anchors/mixture.json")
    p.add_argument("--n", type=int, default=48, help="sentences per target")
    a = p.parse_args()

    records = flores_records(a.data_root)
    random.Random(0).shuffle(records)
    mix = Mixture.load(a.mixture)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(a.model, padding_side="right")
    model = load_model(a.model, "bfloat16", device=device).eval()
    L = infer_moe_info(model).num_layers
    gates = get_router_gates(model)
    layers = [l for l in default_middle_band(L) if l in gates]
    cost = expert_cost(gates, layers, "router").to(device)
    acc = {s[0]: {k: [] for k in ("row_entropy", "kl_indep", "value_ratio", "marg_err", "sink_share")}
           for s in SETTINGS}
    kstats = {"mean": [], "row_std": [], "row_range": []}
    per_target = {}
    for t in TARGETS:
        anc = mix.anchors_for(t, LANGS)                     # S(t), weights renormalized, as in training
        if not anc:
            continue
        recs = records[:a.n]
        tgt = [r[t] for r in recs]
        anc_txt, item = [], []
        for i, r in enumerate(recs):
            for x in anc:
                anc_txt.append(r[x])
                item.append(i)
        q_t, m_t, _ = routing_probs(model, tok, gates, tgt, layers, device, 128)
        q_a, m_a, _ = routing_probs(model, tok, gates, anc_txt, layers, device, 128)
        idx = torch.tensor(item, device=device)
        per_target[t] = {"anchors": anc}
        for li, l in enumerate(layers):
            kappa = routing_cost(q_t[l][idx], cost[li], q_a[l])
            mt, ma = m_t[idx], m_a
            valid = (drop_first_token(mt).unsqueeze(-1) > 0) & (drop_first_token(ma).unsqueeze(-2) > 0)
            for n in range(kappa.shape[0]):
                k = kappa[n][valid[n].any(-1)][:, valid[n].any(0)]
                kstats["mean"].append(float(k.mean()))
                kstats["row_std"].append(float(k.std(-1).mean()))
                kstats["row_range"].append(float((k.max(-1).values - k.min(-1).values).mean()))
            for name, scale, eps, iters, skip in SETTINGS:
                plan = micro_plan(kappa, mt, ma, eps, iters, scale, skip)
                for k, v in stats(plan, kappa, mt, ma, skip).items():
                    acc[name][k] += v.float().cpu().tolist()
        print(f"{t}: {len(anc)} anchors, {len(recs)} sentences", flush=True)
    out = {"model": a.model, "layers": layers, "targets": per_target,
           "kappa": {k: float(np.median(v)) for k, v in kstats.items()},
           "settings": {name: {k: float(np.nanmean(v)) for k, v in d.items()} for name, d in acc.items()}}
    print(f"\nkappa (median over pairs): {out['kappa']}")
    for name, d in out["settings"].items():
        print(f"{name:42s} " + "  ".join(f"{k} {v:.3f}" for k, v in d.items()))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
