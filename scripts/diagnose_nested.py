#!/usr/bin/env python3
"""Diagnostics and visual samples of Nested-OTMoE after the alignment stage (prints + figures).

    python scripts/diagnose_nested.py --model ibm-granite/granite-3.1-3b-a800m-base \
        --adapter <ns>/otmoe-granite3b-nested_otmoe-s42 --align_dir runs/small_granite3b/align/nested_otmoe/s42 \
        --out_dir runs/small_granite3b/diag/nested_otmoe/s42

Figures (PNG + PDF, project style) in <out_dir>/figures/:
  macro_anchor_weights        w_x(t): target languages x anchor languages, significant anchors S(t) ringed
  macro_language_distance     normalized routing-Wasserstein dissimilarity D, hierarchical-cluster order
  macro_competence            eligibility signal with its threshold eta (log-PPL for anchor_rule competence, routing
                              entropy H for the v1 rule entropy), the other signal, competence s
  macro_anchor_usage          |S(t)| per target and how often each language serves as an anchor
  micro_ot_per_language       token-level routing OT to the anchor mixture, adapter off vs on, per target language
  micro_ot_per_layer          the same per MoE layer of the band M
  sample_ot_plan_<lang>       transport plan between a target sentence and its top anchor, before vs after (tokens)
  sample_routing_<lang>       expert distribution of the target (before / after) vs its anchors, one layer
Also writes diag.json and prints the mixture recipe and the per-language OT table.
OT is computed exactly as in training (expert cost C^l from the frozen routers, uniform token marginals,
Sinkhorn eps/iters of the run); items come from the shared alignment set (training data), seeded.
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from otmoe.align.data import ENGLISH, load_alignment_set  # noqa: E402
from otmoe.methods.nested_otmoe.diagnostics import mean_profile, ot_between, routing_probs, token_labels  # noqa: E402
from otmoe.methods.nested_otmoe.macro import Mixture  # noqa: E402
from otmoe.methods.nested_otmoe.probing import expert_cost  # noqa: E402
from otmoe.modeling import attach_adapter, default_middle_band, get_router_gates, infer_moe_info  # noqa: E402
from otmoe.modeling import load_model, load_tokenizer  # noqa: E402
from otmoe.utils.common import atomic_write_json, get_logger, parse_layers, set_seed  # noqa: E402
from otmoe.viz import (NEUTRAL_DARK, NEUTRAL_LIGHT, SLOTS, TEXT_2, bar_kw, heatmap, legend_below, save,  # noqa: E402
                       setup_style)
from otmoe.xtreme.languages import FLORES_TO_ISO  # noqa: E402

logger = get_logger("diagnose_nested")


def iso(code: str) -> str:
    return FLORES_TO_ISO.get(code, code.split("_")[0])


# ------------------------------------------------------------------------------------------- macro figures
def macro_figures(mix: Mixture, fig_dir: str, ppl_unit: str = None):
    plt = setup_style()
    langs = mix.languages
    rule = (mix.config or {}).get("anchor_rule", "entropy")
    # MacroConfig does not store the perplexity unit: take it from the run config (protocol default per rule)
    unit = ppl_unit or (mix.config or {}).get("ppl_unit") or ("parallel" if rule == "competence" else "token")
    elig = [l for l, e in zip(langs, mix.eligible) if e]
    targets = [t for t in langs if mix.weights.get(t)]
    # 1. anchor weights
    M = np.array([[mix.weights[t].get(x, np.nan) for x in elig] for t in targets])
    fig, ax = plt.subplots(figsize=(max(7, 0.55 * len(elig) + 3), max(6, 0.32 * len(targets) + 2)))
    heatmap(ax, np.nan_to_num(M, nan=0.0), [iso(x) for x in elig], [iso(t) for t in targets], vmin=0, vmax=1,
            cbar_label="anchor weight $w_x(t)$", fontsize=12)
    for i, t in enumerate(targets):
        for x in mix.significant.get(t, []):
            if x in elig:
                ax.scatter(elig.index(x), i, s=60, facecolors="none", edgecolors="#ffffff", linewidths=1.8)
    ax.set_xlabel("anchor language $x$ (eligible: " + ("log-PPL$_x \\leq \\eta$, more competent than $t$)"
                  if rule == "competence" else "$H_x \\leq \\eta$)"))
    ax.set_ylabel("target language $t$")
    ax.set_title("Anchor mixtures (ringed = significant set $S(t)$)")
    save(fig, os.path.join(fig_dir, "macro_anchor_weights"))

    # 2. language dissimilarity (cluster order)
    D = np.asarray(mix.D, dtype=float)
    order = list(range(len(langs)))
    try:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        Ds = (D + D.T) / 2
        np.fill_diagonal(Ds, 0)
        order = leaves_list(linkage(squareform(np.clip(Ds, 0, None), checks=False), "average")).tolist()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"no clustering ({e}); alphabetical order")
    lab = [iso(langs[i]) for i in order]
    fig, ax = plt.subplots(figsize=(max(8, 0.34 * len(langs) + 3), max(7, 0.34 * len(langs) + 2)))
    heatmap(ax, D[np.ix_(order, order)], lab, lab, cbar_label="routing-Wasserstein dissimilarity $D$", fontsize=11)
    ax.set_title("Language distance in routing space (Step 1)")
    save(fig, os.path.join(fig_dir, "macro_language_distance"))

    # 3. competence: eligibility signal (eligible / not, threshold eta), the other signal, competence
    ppl_label = "log-PPL (nats / English token)" if unit == "parallel" else f"log-PPL ({unit or 'token'})"
    sig, other = (np.array(mix.log_ppl), np.array(mix.entropy)) if rule == "competence" else \
        (np.array(mix.entropy), np.array(mix.log_ppl))
    sig_label, other_label = (ppl_label, "routing entropy $H$") if rule == "competence" else \
        ("routing entropy $H$", ppl_label)
    idx = np.argsort(sig)
    x = np.arange(len(langs))
    fig, axes = plt.subplots(3, 1, figsize=(max(10, 0.38 * len(langs)), 11), sharex=True)
    H = sig[idx]
    eligible = np.array(mix.eligible)[idx]
    axes[0].bar(x[eligible], H[eligible], label="eligible anchor", **bar_kw(SLOTS[0]))
    axes[0].bar(x[~eligible], H[~eligible], label="not eligible", **bar_kw(NEUTRAL_LIGHT))
    axes[0].axhline(mix.eta, color=TEXT_2, ls="--", lw=1.5)
    axes[0].text(-0.45, mix.eta, f"$\\eta$ = {mix.eta:.3f}", va="bottom", ha="left", color=TEXT_2, fontsize=14,
                 bbox={"facecolor": "#ffffff", "edgecolor": "none", "pad": 1.5})
    axes[0].set_ylabel(sig_label)
    if rule != "competence":
        axes[0].set_ylim(min(H) * 0.98, max(H) * 1.01)
    axes[0].legend(loc="upper left" if rule == "competence" else "upper right", ncol=2)
    axes[1].bar(x, other[idx], **bar_kw(NEUTRAL_DARK))
    axes[1].set_ylabel(other_label)
    if rule == "competence":
        axes[1].set_ylim(min(other) * 0.98, max(other) * 1.01)
    axes[2].bar(x, np.array(mix.competence)[idx], **bar_kw(SLOTS[0]))
    axes[2].set_ylabel("competence $s$")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([iso(langs[i]) for i in idx], rotation=90, fontsize=13)
    axes[0].set_title("Step 0 probing: who can serve as an anchor")
    fig.align_ylabels(axes)
    save(fig, os.path.join(fig_dir, "macro_competence"))

    # 4. anchor usage
    sizes = [len(mix.significant.get(t, [])) for t in targets]
    usage = {x: sum(x in mix.significant.get(t, []) for t in targets) for x in elig}
    us = sorted(usage.items(), key=lambda kv: -kv[1])
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1, 2.2]})
    vals, counts = np.unique(sizes, return_counts=True)
    axes[0].bar(vals, counts, width=0.7, **bar_kw(SLOTS[0]))
    axes[0].set_xlabel("$|S(t)|$ (anchors per target)")
    axes[0].set_ylabel("# target languages")
    axes[0].set_xticks(vals)
    axes[1].bar(range(len(us)), [c for _, c in us], **bar_kw(SLOTS[0]))
    axes[1].set_xticks(range(len(us)))
    axes[1].set_xticklabels([iso(x) for x, _ in us], rotation=90, fontsize=13)
    axes[1].set_ylabel("# targets using it as anchor")
    axes[1].set_title("Anchor usage")
    save(fig, os.path.join(fig_dir, "macro_anchor_usage"))


# ------------------------------------------------------------------------------------------- micro diagnostics
def build_items(aset, mix, fixed, n_per_lang, seed):
    by_lang = {}
    for ri, t in aset["items"]:
        by_lang.setdefault(t, []).append(ri)
    rng = random.Random(seed)
    items = []
    for t in sorted(by_lang):
        ris = by_lang[t][:]
        rng.shuffle(ris)
        for ri in ris[:n_per_lang]:
            rec = aset["records"][ri]
            if fixed:
                anc = {x: 1.0 / len(fixed) for x in fixed if x in rec and x != t}
            else:
                anc = mix.anchors_for(t, rec.keys()) if mix is not None else {ENGLISH: 1.0}
            if anc:
                items.append((t, rec, anc))
    return items


def run_ot(model, tok, gates, layers, cost, items, device, eps, iters, max_length, batch_size, adapter_on: bool,
           centered: bool = True):
    """Mean OT value per item (weighted over its anchors) for every layer -> [N, |layers|]."""
    ctx = model.disable_adapter() if not adapter_on else _null()
    out = []
    with ctx:
        for s in range(0, len(items), batch_size):
            chunk = items[s:s + batch_size]
            q_t, m_t, _ = routing_probs(model, tok, gates, [rec[t] for t, rec, _ in chunk], layers, device, max_length)
            anc_txt, anc_item, anc_w = [], [], []
            for i, (_, rec, anc) in enumerate(chunk):
                for x, w in anc.items():
                    anc_txt.append(rec[x])
                    anc_item.append(i)
                    anc_w.append(w)
            q_a, m_a, _ = routing_probs(model, tok, gates, anc_txt, layers, device, max_length)
            vals, _ = ot_between(q_t, m_t, q_a, m_a, torch.tensor(anc_item, device=device), cost, layers, eps, iters,
                                  centered=centered)
            per = np.zeros((len(chunk), len(layers)))
            np.add.at(per, np.array(anc_item), vals * np.array(anc_w)[:, None])
            out.append(per)
    return np.concatenate(out)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def sample_figures(model, tok, gates, layers, cost, items, langs, plot_layer, device, eps, iters, fig_dir,
                   centered: bool = True):
    plt = setup_style()
    li = layers.index(plot_layer)
    samples = {}
    for lang in langs:
        cands = [it for it in items if iso(it[0]) == lang and len(it[1][it[0]].split()) <= 14]
        cands = sorted(cands, key=lambda it: -len(it[2]))[:1] or [it for it in items if iso(it[0]) == lang][:1]
        if not cands:
            continue
        t, rec, anc = cands[0]
        x = max(anc, key=anc.get)
        res = {}
        for on in (False, True):
            ctx = model.disable_adapter() if not on else _null()
            with ctx:
                q_t, m_t, ids_t = routing_probs(model, tok, gates, [rec[t]], layers, device, 32)
                q_a, m_a, ids_a = routing_probs(model, tok, gates, [rec[y] for y in anc], layers, device, 32)
                vals, plans = ot_between(q_t, m_t, q_a, m_a, torch.zeros(len(anc), dtype=torch.long, device=device),
                                         cost, layers, eps, iters, keep_plans=True, centered=centered)
            j = list(anc).index(x)
            nt, na = int(m_t[0].sum()), int(m_a[j].sum())
            P = plans[li][j, :nt, :na].numpy()
            P = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)      # row-normalized: P(anchor token | target token)
            res[on] = {"plan": P, "value": float(vals[j, li]),
                       "prof_t": mean_profile(q_t, m_t, plot_layer)[0],
                       "prof_a": (mean_profile(q_a, m_a, plot_layer) * np.array([anc[y] for y in anc])[:, None]).sum(0)}
            res["tok_t"], res["tok_a"] = token_labels(tok, ids_t[0], m_t[0]), token_labels(tok, ids_a[j], m_a[j])
        # transport plan, before | after
        nt, na = res[True]["plan"].shape
        fig, axes = plt.subplots(1, 2, figsize=(max(12, 0.5 * na * 2 + 4), max(5, 0.42 * nt + 2.5)))
        vmax = max(res[False]["plan"].max(), res[True]["plan"].max())
        for ax, on, name in ((axes[0], False, "before alignment"), (axes[1], True, "after Nested-OTMoE")):
            heatmap(ax, res[on]["plan"], res["tok_a"], res["tok_t"], vmin=0, vmax=vmax,
                    cbar_label="P(anchor token | target token)", fontsize=12)
            ax.set_title(f"{name}\nOT cost = {res[on]['value']:.3f}", fontsize=16)
            ax.set_xlabel(f"anchor tokens ({iso(x)}, $w$={anc[x]:.2f})")
        axes[0].set_ylabel(f"target tokens ({iso(t)})")
        fig.suptitle(f"Token-level routing OT, layer {plot_layer}: {iso(t)} vs anchor {iso(x)}", y=1.02)
        save(fig, os.path.join(fig_dir, f"sample_ot_plan_{lang}"))
        # routing profile: top experts of the anchors
        top = np.argsort(-res[True]["prof_a"])[:16]
        fig, ax = plt.subplots(figsize=(13, 5))
        w = 0.27
        pos = np.arange(len(top))
        ax.bar(pos - w, res[False]["prof_t"][top], w, label=f"{iso(t)} before", **bar_kw(NEUTRAL_LIGHT))
        ax.bar(pos, res[True]["prof_t"][top], w, label=f"{iso(t)} after", **bar_kw(SLOTS[0]))
        ax.bar(pos + w, res[True]["prof_a"][top], w, label="anchor mixture " + "+".join(iso(y) for y in anc),
               **bar_kw(SLOTS[1]))
        ax.set_xticks(pos)
        ax.set_xticklabels([f"e{e}" for e in top], fontsize=13)
        ax.set_xlabel(f"experts of layer {plot_layer} (16 most used by the anchors)")
        ax.set_ylabel("routing probability")
        ax.set_title(f"Routing profile of a {iso(t)} sentence vs its anchors")
        legend_below(ax, ncol=3)
        save(fig, os.path.join(fig_dir, f"sample_routing_{lang}"))
        samples[lang] = {"target": rec[t], "anchors": {iso(y): rec[y] for y in anc}, "top_anchor": iso(x),
                         "weights": {iso(y): w_ for y, w_ in anc.items()},
                         "ot_before": res[False]["value"], "ot_after": res[True]["value"]}
    return samples


def summary_figures(before, after, items, layers, fig_dir):
    plt = setup_style()
    langs = sorted({iso(t) for t, _, _ in items})
    lab = np.array([iso(t) for t, _, _ in items])
    b = {l: before[lab == l].mean() for l in langs}
    a = {l: after[lab == l].mean() for l in langs}
    order = sorted(langs, key=lambda l: (a[l] - b[l]) / max(b[l], 1e-12))
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9, max(6, 0.36 * len(order) + 2)))
    for i, l in enumerate(order):
        ax.plot([b[l], a[l]], [i, i], color=NEUTRAL_LIGHT, lw=2, zorder=1)
    ax.scatter([b[l] for l in order], y, s=70, color=NEUTRAL_DARK, label="before alignment", zorder=2)
    ax.scatter([a[l] for l in order], y, s=70, color=SLOTS[0], label="after Nested-OTMoE", zorder=3,
               edgecolors="#ffffff", linewidths=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=13)
    ax.set_xlabel("token-level routing OT to the anchor mixture (mean over band)")
    ax.set_title("Micro OT per target language")
    legend_below(ax, ncol=2)
    save(fig, os.path.join(fig_dir, "micro_ot_per_language"))
    return {l: {"before": float(b[l]), "after": float(a[l]), "rel_change": float((a[l] - b[l]) / max(b[l], 1e-12))}
            for l in langs}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True, help="alignment adapter (Hub repo or local dir)")
    p.add_argument("--align_dir", required=True, help="output dir of the alignment run (mixture/, config.yaml)")
    p.add_argument("--align_set", default="data/alignment_set/xtreme40.json")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--middle_band", default=None)
    p.add_argument("--sample_langs", nargs="*", default=["vi", "ru", "sw", "zh"])
    p.add_argument("--n_per_lang", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bfloat16")
    a = p.parse_args(argv)

    set_seed(a.seed)
    fig_dir = os.path.join(a.out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    cfg = {}
    cfg_path = os.path.join(a.align_dir, "config.yaml")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    eps, iters = float(cfg.get("micro_eps", 0.1)), int(cfg.get("micro_iters", 20))
    fixed = cfg.get("fixed_anchors") or None
    centered = cfg.get("micro_cost", "raw") == "centered"   # same token cost as the run (v1 runs: raw)
    mix_path = os.path.join(a.align_dir, "mixture", "mixture.json")
    mix = Mixture.load(mix_path) if os.path.exists(mix_path) else None
    report = {"micro_eps": eps, "micro_iters": iters, "fixed_anchors": fixed,
              "micro_cost": "centered" if centered else "raw"}
    if mix is not None:
        print("\n=== anchor mixtures (top-3 of w(t)) ===\n" + mix.summary(), flush=True)
        macro_figures(mix, fig_dir, cfg.get("ppl_unit"))
        report["mixture"] = {iso(t): {iso(x): round(w, 4) for x, w in sorted(mix.weights[t].items(),
                                                                         key=lambda kv: -kv[1])[:4]}
                             for t in mix.languages if mix.weights.get(t)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from otmoe.utils.memory import apply_gpu_share

    apply_gpu_share(device)                       # this job's share of the GPU (OTMOE_GPU_SHARE, set by run_plan)
    tok = load_tokenizer(a.model)
    model = attach_adapter(load_model(a.model, a.dtype, device=device), a.adapter)
    model.eval()
    gates = get_router_gates(model)
    L = infer_moe_info(model).num_layers
    band = parse_layers(a.middle_band or cfg.get("ot_layers") or cfg.get("middle_band"), L) or default_middle_band(L)
    layers = [l for l in band if l in gates]
    cost = expert_cost(gates, layers, "router").to(device)
    aset = load_alignment_set(a.align_set)
    items = build_items(aset, mix, fixed, a.n_per_lang, a.seed)
    logger.info(f"{len(items)} items, band {layers}, eps {eps}, iters {iters}")
    before = run_ot(model, tok, gates, layers, cost, items, device, eps, iters, a.max_length, a.batch_size, False,
                    centered)
    after = run_ot(model, tok, gates, layers, cost, items, device, eps, iters, a.max_length, a.batch_size, True,
                   centered)
    per_lang = summary_figures(before.mean(1), after.mean(1), items, layers, fig_dir)
    summary_layers(before, after, layers, fig_dir)
    plot_layer = layers[len(layers) // 2]
    report["samples"] = sample_figures(model, tok, gates, layers, cost, items, a.sample_langs, plot_layer, device,
                                       eps, iters, fig_dir, centered)
    report.update({"band": layers, "plot_layer": plot_layer, "per_language": per_lang,
                   "per_layer": {int(l): {"before": float(before[:, i].mean()), "after": float(after[:, i].mean())}
                                 for i, l in enumerate(layers)},
                   "overall": {"before": float(before.mean()), "after": float(after.mean())}})
    print("\n=== token-level routing OT to the anchor mixture (mean over band) ===")
    print(f"{'lang':<6}{'before':>10}{'after':>10}{'change':>10}")
    for l, v in sorted(per_lang.items(), key=lambda kv: kv[1]["rel_change"]):
        print(f"{l:<6}{v['before']:>10.4f}{v['after']:>10.4f}{100 * v['rel_change']:>9.1f}%")
    print(f"{'ALL':<6}{report['overall']['before']:>10.4f}{report['overall']['after']:>10.4f}", flush=True)
    atomic_write_json(os.path.join(a.out_dir, "diag.json"), report)
    atomic_write_json(os.path.join(a.out_dir, "DONE.json"), {"ok": True})


def summary_layers(before, after, layers, fig_dir):
    plt = setup_style()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(layers, before.mean(0), marker="o", color=NEUTRAL_DARK, label="before alignment")
    ax.plot(layers, after.mean(0), marker="o", color=SLOTS[0], label="after Nested-OTMoE")
    ax.set_xlabel("MoE layer (band M)")
    ax.set_ylabel("routing OT to anchors")
    ax.set_title("Micro OT per layer")
    legend_below(ax, ncol=2)
    save(fig, os.path.join(fig_dir, "micro_ot_per_layer"))


if __name__ == "__main__":
    main()
