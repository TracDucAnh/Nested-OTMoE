"""Figures of scripts/collect_and_analyze.py (paper + diagnostics). Every function takes already-collected
numbers, draws one figure in the project style (otmoe.viz) and returns the saved paths ([] if no data)."""

import glob
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from otmoe.viz import (MAIN_ARM, NEUTRAL_DARK, NEUTRAL_LIGHT, SLOTS, TEXT, TEXT_2, arm_color, arm_label, arm_sort,
                       bar_kw, div_cmap, fig_legend_below, heatmap, legend_below, save, setup_style)

XTREME_NAMES = {"xnli": "XNLI", "pawsx": "PAWS-X", "udpos": "UD-POS", "panx": "PAN-X", "xquad": "XQuAD",
                "mlqa": "MLQA", "tydiqa": "TyDiQA", "tatoeba": "Tatoeba", "bucc": "BUCC"}
ZS_NAMES = {"xcopa": "XCOPA", "xstorycloze": "XStoryCloze", "mmmlu": "MMMLU", "mmlu_en": "MMLU-en"}
TSNE_GROUPS = [("de", "ru", "zh"), ("ar", "hi", "sw"), ("ja", "th", "de")]


def _grid(n: int, ncols: int):
    plt = setup_style()
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.2 * nrows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()


def _short(arm: str) -> str:
    return {"nested_otmoe": "Nested", "nested_otmoe_en": "Nested-EN", "router_steering": "RouterSteer",
            "hidden_ot": "Hidden-OT", "none": "No align"}.get(arm, arm_label(arm))


# ------------------------------------------------------------------------------------------- main results
def score_panels(scores: Dict[str, Dict[str, tuple]], datasets: List[str], names: Dict[str, str], ylabel: str,
                 path: str, ncols: int = 3) -> List[str]:
    """Small multiples, one panel per dataset; bars = arms (fixed colours, named on the axis)."""
    datasets = [d for d in datasets if any(scores.get(a, {}).get(d, (None,))[0] is not None for a in scores)]
    if not datasets:
        return []
    arms = arm_sort(scores)
    fig, axes = _grid(len(datasets), ncols)
    for ax, d in zip(axes, datasets):
        vals = [(a, scores[a].get(d, (None, None))) for a in arms]
        vals = [(a, m, s) for a, (m, s) in vals if m is not None]
        x = np.arange(len(vals))
        for i, (a, m, s) in enumerate(vals):
            ax.bar(i, m, width=0.78, yerr=s, error_kw={"ecolor": TEXT_2, "lw": 1.2, "capsize": 3}, **bar_kw(arm_color(a)))
        base = [m for a, m, _ in vals if a == "none"]
        if base:
            ax.axhline(base[0], color=NEUTRAL_DARK, ls="--", lw=1.2)
        ms = [m for _, m, _ in vals]
        lo, hi = min(ms), max(ms)
        ax.set_ylim(max(0, lo - 0.25 * (hi - lo + 1e-9) - 1), hi + 0.25 * (hi - lo + 1e-9) + 1)
        for i, (a, m, _) in enumerate(vals):     # selective labels: main method and the best other arm
            others = [mm for aa, mm, _ in vals if aa not in (MAIN_ARM,)]
            if a == MAIN_ARM or (others and m == max(others)):
                ax.text(i, m, f"{m:.1f}", ha="center", va="bottom", fontsize=12, color=TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels([_short(a) for a, _, _ in vals], rotation=60, ha="right", fontsize=12)
        ax.set_title(names.get(d, d))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(ylabel)
    fig.tight_layout()
    return save(fig, path)


def gain_heatmaps(t, base_div: Dict[str, float], datasets: List[str], stage_metric, path_dir: str) -> List[str]:
    """Per dataset: arms x languages, value = arm - No alignment (seed mean); languages ordered near -> far."""
    plt = setup_style()
    out = []
    for d in datasets:
        stage, metric = stage_metric(d)
        tab = t.get((stage, d, metric), {})
        if "none" not in tab:
            continue
        mean = {a: _seed_mean(v) for a, v in tab.items()}
        langs = sorted({l for v in mean.values() for l in v if l != "en"},
                       key=lambda l: (base_div.get(l, np.inf), l))
        arms = [a for a in arm_sort(mean) if a != "none"]
        if not arms or not langs:
            continue
        M = np.array([[mean[a].get(l, np.nan) - mean["none"].get(l, np.nan) for l in langs] for a in arms])
        fig, ax = plt.subplots(figsize=(max(8, 0.42 * len(langs) + 4), 0.55 * len(arms) + 2.4))
        heatmap(ax, M, langs, [arm_label(a) for a in arms], cmap=div_cmap(), center=0.0,
                annotate=len(langs) <= 16, fmt="{:+.1f}", cbar_label="gain over No alignment", fontsize=13)
        ax.set_xlabel("target language (ordered by routing divergence of the base model: near → far)"
                      if base_div else "target language")
        ax.set_title(f"{XTREME_NAMES.get(d, ZS_NAMES.get(d, d))}: per-language gain")
        out += save(fig, os.path.join(path_dir, f"gain_by_language_{d}"))
    return out


def gain_vs_divergence(t, base_div: Dict[str, float], datasets: List[str], metric_of, path: str) -> List[str]:
    """Small multiples (one per arm): per-language gain over No alignment (mean over datasets) vs distance."""
    setup_style()
    if not base_div:
        return []
    per_arm = defaultdict(lambda: defaultdict(list))
    for d in datasets:
        tab = t.get(("xtreme", d, metric_of(d)), {})
        if "none" not in tab:
            continue
        mean = {a: _seed_mean(v) for a, v in tab.items()}
        for a, v in mean.items():
            if a == "none":
                continue
            for l, x in v.items():
                if l in base_div and l in mean["none"]:
                    per_arm[a][l].append(x - mean["none"][l])
    arms = arm_sort(per_arm)
    if not arms:
        return []
    fig, axes = _grid(len(arms), 4)
    for ax, a in zip(axes, arms):
        langs = sorted(per_arm[a])
        x = np.array([base_div[l] for l in langs])
        y = np.array([np.mean(per_arm[a][l]) for l in langs])
        ax.axhline(0, color=NEUTRAL_LIGHT, lw=1)
        ax.scatter(x, y, s=55, color=arm_color(a), edgecolors="#ffffff", linewidths=1.2, zorder=3)
        title = arm_label(a)
        if len(x) >= 3 and np.std(x) > 0:
            k, b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 20)
            ax.plot(xs, k * xs + b, color=TEXT_2, lw=1.5, ls="--")
            title += f"\n(Pearson r = {np.corrcoef(x, y)[0, 1]:+.2f})"
        ax.set_title(title, fontsize=15)
    for ax in axes[::4]:
        ax.set_ylabel("gain (XTREME-FT)")
    for ax in axes:
        if ax.get_visible():
            ax.set_xlabel("base routing $D_{\\mathrm{HJS}}$", fontsize=14)
    fig.tight_layout()
    return save(fig, path)


def _seed_mean(per_seed: Dict[int, Dict[str, float]]) -> Dict[str, float]:
    acc = defaultdict(list)
    for v in per_seed.values():
        for l, x in v.items():
            acc[l].append(x)
    return {l: float(np.mean(v)) for l, v in acc.items()}


# ------------------------------------------------------------------------------------------- representation
def layer_curves(t, stage: str, dataset: str, ylabel: str, title: str, path: str, exclude_en=True) -> List[str]:
    plt = setup_style()
    keys = sorted({k[2] for k in t if k[0] == stage and k[1] == dataset}, key=lambda s: int(s[5:]))
    if not keys:
        return []
    fig, ax = plt.subplots(figsize=(10, 6))
    for a in arm_sort({a for k in keys for a in t[(stage, dataset, k)]}):
        layers, ys = [], []
        for k in keys:
            v = _seed_mean(t[(stage, dataset, k)].get(a, {}))
            v = [x for l, x in v.items() if not (exclude_en and l == "en")]
            if v:
                layers.append(int(k[5:]))
                ys.append(np.mean(v))
        if ys:
            ax.plot(layers, ys, color=arm_color(a), lw=3 if a == MAIN_ARM else 1.8, label=arm_label(a),
                    zorder=3 if a == MAIN_ARM else 2)
    ax.set_xlabel("layer")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    legend_below(ax, ncol=4)
    return save(fig, path)


def align_uniform(geom: Dict[str, Dict[str, float]], path: str) -> List[str]:
    """Wang & Isola alignment vs uniformity, one labelled dot per arm (lower-left = better)."""
    plt = setup_style()
    if not geom:
        return []
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for a in arm_sort(geom):
        g = geom[a]
        main = a == MAIN_ARM
        ax.scatter(g["align"], g["uniform"], s=140 if main else 80, color=SLOTS[0] if main else NEUTRAL_DARK,
                   edgecolors="#ffffff", linewidths=1.5, zorder=3)
        ax.annotate(arm_label(a), (g["align"], g["uniform"]), xytext=(7, 5), textcoords="offset points",
                    fontsize=14, color=TEXT, fontweight="bold" if main else "normal")
    ax.set_xlabel("$\\ell_{\\mathrm{align}}$ (parallel pairs, lower = better)")
    ax.set_ylabel("$\\ell_{\\mathrm{uniform}}$ (lower = better)")
    ax.set_title("Representation geometry after alignment")
    ax.margins(0.18)
    return save(fig, path)


def representation_space(viz: Dict[str, Dict[str, np.ndarray]], langs: tuple, path: str, seed: int = 0) -> List[str]:
    """One t-SNE panel per arm (each arm has its own space): 3 target languages (+ English in grey)."""
    setup_style()
    arms = [a for a in arm_sort(viz) if all(f"{l}__x" in viz[a] for l in langs)]
    if not arms:
        return []
    try:
        from sklearn.manifold import TSNE
        method = "t-SNE"
    except ImportError:
        TSNE, method = None, "PCA"
    fig, axes = _grid(len(arms), 4)
    for ax, a in zip(axes, arms):
        X, lab = [], []
        for l in langs:
            X += [viz[a][f"{l}__x"], viz[a][f"{l}__en"]]
            lab += [l] * len(viz[a][f"{l}__x"]) + ["en"] * len(viz[a][f"{l}__en"])
        X = np.concatenate(X).astype(np.float32)
        X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-8, None)
        X = X - X.mean(0)
        if TSNE is not None:
            Y = TSNE(n_components=2, perplexity=min(30, max(5, len(X) // 10)), init="pca", random_state=seed,
                     learning_rate="auto").fit_transform(X)
        else:
            U, S, _ = np.linalg.svd(X, full_matrices=False)
            Y = U[:, :2] * S[:2]
        lab = np.array(lab)
        ax.scatter(*Y[lab == "en"].T, s=10, color=NEUTRAL_LIGHT, alpha=0.6, label="en", linewidths=0)
        for i, l in enumerate(langs):
            ax.scatter(*Y[lab == l].T, s=12, color=SLOTS[i], alpha=0.8, label=l, linewidths=0)
        ax.set_title(arm_label(a), fontsize=15, fontweight="bold" if a == MAIN_ARM else "normal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(NEUTRAL_LIGHT if a != MAIN_ARM else SLOTS[0])
    fig.suptitle(f"Sentence representations after alignment ({method}, Tatoeba, primary layer)", y=1.0)
    fig.tight_layout()
    fig_legend_below(fig, axes[:1], ncol=4, y=0.0)
    return save(fig, path)


# ------------------------------------------------------------------------------------------- training diagnostics
def _smooth(y: np.ndarray, w: int) -> np.ndarray:
    if len(y) < 3:
        return y
    w = max(1, min(w, len(y) // 5 or 1))
    k = np.ones(w) / w
    pad = np.concatenate([np.full(w - 1, y[0]), y])
    return np.convolve(pad, k, mode="valid")


def read_train_log(path: str) -> Dict[str, np.ndarray]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float))} -
                  {"step", "epoch", "time", "lr"})
    out = {"step": np.array([r["step"] for r in rows]), "lr": np.array([r.get("lr", np.nan) for r in rows])}
    for k in keys:
        out[k] = np.array([r.get(k, np.nan) for r in rows], dtype=float)
    return out


def alignment_curves(run_dir: str, seed: Optional[int], out_dir: str) -> List[str]:
    plt = setup_style()
    out, logs = [], {}
    for p in sorted(glob.glob(os.path.join(run_dir, "align", "*", "s*", "diagnostics", "train_log.jsonl"))):
        arm, s = p.split(os.sep)[-4], int(p.split(os.sep)[-3][1:])
        if seed is None or s == seed:
            logs[arm] = read_train_log(p)
    for arm, lg in logs.items():
        metrics = [k for k in lg if k not in ("step", "lr")]
        fig, axes = _grid(len(metrics) + 1, 3)
        for ax, k in zip(axes, metrics + ["lr"]):
            y = lg[k]
            ax.plot(lg["step"], y, color=arm_color(arm), alpha=0.25, lw=1)
            if k not in ("micro_batch_size", "n_skipped", "lr"):
                ax.plot(lg["step"], _smooth(y, 50), color=arm_color(arm), lw=2.2)
            ax.set_title(k, fontsize=15)
            ax.set_xlabel("step", fontsize=14)
        fig.suptitle(f"Alignment training: {arm_label(arm)}", y=1.01)
        fig.tight_layout()
        out += save(fig, os.path.join(out_dir, f"align_curves_{arm}"))
    shared = [k for k in ("lb_loss",) if any(k in lg for lg in logs.values())]
    for k in shared:   # fairness check: the shared load-balancing term across arms
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for arm in arm_sort(logs):
            if k in logs[arm]:
                ax.plot(logs[arm]["step"], _smooth(logs[arm][k], 50), color=arm_color(arm), label=arm_label(arm),
                        lw=3 if arm == MAIN_ARM else 1.8)
        ax.set_xlabel("step")
        ax.set_ylabel(k)
        ax.set_title("Load-balancing loss during alignment (all arms)")
        legend_below(ax, ncol=4)
        out += save(fig, os.path.join(out_dir, f"align_{k}_all_arms"))
    return out


def finetune_curves(ft_logs: Dict[str, Dict[str, List[dict]]], path: str) -> List[str]:
    """ft_logs[task][arm] = [{"epoch", "dev_en", "train_loss"}...] -> English dev per epoch, one panel per task."""
    setup_style()
    tasks = [t for t in ft_logs if ft_logs[t]]
    if not tasks:
        return []
    fig, axes = _grid(len(tasks), 3)
    for ax, task in zip(axes, tasks):
        for a in arm_sort(ft_logs[task]):
            ep = ft_logs[task][a]
            ax.plot([e["epoch"] for e in ep], [e["dev_en"] for e in ep], marker="o", color=arm_color(a),
                    label=arm_label(a), lw=3 if a == MAIN_ARM else 1.8, markersize=6)
        ax.set_title(task.upper() if task != "pawsx" else "PAWS-X")
        ax.set_xlabel("epoch", fontsize=14)
    axes[0].set_ylabel("English dev score")
    fig.tight_layout()
    fig_legend_below(fig, axes, ncol=4, y=0.0)
    return save(fig, path)
