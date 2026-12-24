"""Shared figure style for every plot of the project (paper figures and diagnostics).

Rules (one place, every figure follows them):
  * font: Times New Roman (fallbacks: Liberation Serif / Nimbus Roman, metric-compatible; STIX, bundled with
    matplotlib), Times-like math (STIX); large sizes (base 16 pt, labels/titles 18 pt, ticks 15 pt);
    CJK / Indic / Arabic token labels fall back per glyph to Noto / Arial Unicode when installed;
  * colour follows the ENTITY, never its rank: every arm has one fixed colour everywhere (ARM_COLORS, the
    validated 8-slot categorical palette; the two reference arms are neutral greys); sequential = one blue
    ramp light->dark; diverging = blue <-> grey <-> red; scatter plots use at most 3 hues (+ grey for English);
  * thin marks (2 px lines, >= 8 px markers, 2 px white gaps between bars), recessive grid, no top/right spines,
    text in text inks (never in the series colour), a legend whenever >= 2 series, no dual axes;
  * every figure is saved as PNG (300 dpi) and PDF (vector, for LaTeX).
"""

import os
import warnings
from typing import Dict, Iterable, List, Optional

import numpy as np

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
AXIS = "#9c9c9c"
SURFACE = "#ffffff"

# validated categorical slots (light mode), in fixed order
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL_DARK, NEUTRAL_LIGHT = "#666666", "#9c9c9c"

ARM_ORDER = ["none", "cpt", "afp", "sara", "router_align", "hidden_ot", "router_steering", "incline", "nested_otmoe_en",
             "nested_otmoe"]
ARM_LABEL = {"none": "No alignment", "cpt": "CPT", "afp": "AFP", "sara": "SARA", "router_align": "Router-Align",
             "hidden_ot": "Hidden-OT", "router_steering": "Router Steering", "incline": "INCLINE",
             "nested_otmoe_en": "Nested-OTMoE (EN anchor)", "nested_otmoe": "Nested-OTMoE"}
ARM_COLORS = {"nested_otmoe": SLOTS[0], "router_align": SLOTS[1], "afp": SLOTS[2], "sara": SLOTS[3],
              "hidden_ot": SLOTS[4], "router_steering": SLOTS[5], "incline": SLOTS[6], "nested_otmoe_en": SLOTS[7],
              "none": NEUTRAL_DARK, "cpt": NEUTRAL_LIGHT}
MAIN_ARM = "nested_otmoe"

# sequential blue ramp (100 -> 700) and diverging blue <-> grey <-> red
BLUE_RAMP = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = ["#0e3d7e", "#2370cd", "#6aabf1", "#cce3fd", "#efefef", "#fbd3d3", "#f28b8c", "#ec4647", "#a3181a"]

SERIF = ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "Nimbus Roman No9 L", "STIXGeneral"]
GLYPH_FALLBACK = ["Noto Serif CJK SC", "Noto Sans CJK SC", "Noto Sans CJK JP", "Arial Unicode MS", "PingFang SC",
                  "Hiragino Sans GB", "Noto Sans Devanagari", "Noto Sans Arabic", "Noto Sans Thai", "Noto Sans",
                  "DejaVu Sans"]

_STYLED = False


def arm_sort(arms: Iterable[str]) -> List[str]:
    return sorted(set(arms), key=lambda a: (ARM_ORDER.index(a) if a in ARM_ORDER else len(ARM_ORDER), a))


def arm_color(arm: str) -> str:
    return ARM_COLORS.get(arm, NEUTRAL_DARK)


def arm_label(arm: str) -> str:
    return ARM_LABEL.get(arm, arm)


def _installed(names: List[str]) -> List[str]:
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    return [n for n in names if n in have]


def setup_style():
    """Apply the project style (idempotent). Returns matplotlib.pyplot."""
    global _STYLED
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if _STYLED:
        return plt
    serif = _installed(SERIF) or ["STIXGeneral"]
    if serif[0] != "Times New Roman":
        warnings.warn(f"Times New Roman not installed; using '{serif[0]}' (install ttf-mscorefonts-installer "
                      "or copy times.ttf to ~/.fonts and delete ~/.cache/matplotlib)")
    plt.rcParams.update({
        "font.family": serif[:1] + _installed(GLYPH_FALLBACK) + serif[1:],
        "mathtext.fontset": "stix",
        "font.size": 16, "axes.titlesize": 18, "axes.labelsize": 18, "xtick.labelsize": 15,
        "ytick.labelsize": 15, "legend.fontsize": 14, "legend.title_fontsize": 15, "figure.titlesize": 20,
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titleweight": "bold", "axes.titlepad": 10, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "lines.linewidth": 2.0, "lines.markersize": 7, "patch.linewidth": 0,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.08, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.unicode_minus": False,
    })
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")
    import logging

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    _STYLED = True
    return plt


def save(fig, path_no_ext: str, formats=("png", "pdf")) -> List[str]:
    plt = setup_style()
    os.makedirs(os.path.dirname(os.path.abspath(path_no_ext)), exist_ok=True)
    out = []
    for ext in formats:
        p = f"{path_no_ext}.{ext}"
        fig.savefig(p)
        out.append(p)
    plt.close(fig)
    return out


def seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("otmoe_blue", BLUE_RAMP)


def div_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("otmoe_div", DIVERGING)


def bar_kw(color: str) -> Dict:
    """Thin bars with a 2 px surface gap between neighbours."""
    return {"color": color, "edgecolor": SURFACE, "linewidth": 1.5}


def legend_below(ax, ncol: Optional[int] = None, **kw):
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) < 2:
        return None
    return ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                     ncol=ncol or min(len(handles), 4), **kw)


def fig_legend_below(fig, axes, ncol: Optional[int] = None, y: float = -0.02):
    seen, H, L = set(), [], []
    for ax in np.atleast_1d(axes).ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l)
                H.append(h)
                L.append(l)
    if len(H) >= 2:
        fig.legend(H, L, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol or min(len(H), 5))


def heatmap(ax, M: np.ndarray, xlabels, ylabels, cmap=None, vmin=None, vmax=None, annotate: bool = False,
            fmt: str = "{:.2f}", cbar_label: Optional[str] = None, fontsize: int = 12, center: Optional[float] = None):
    plt = setup_style()
    cmap = cmap or seq_cmap()
    M = np.asarray(M, dtype=float)
    if center is not None:
        span = np.nanmax(np.abs(M - center)) if np.isfinite(M).any() else 1.0
        vmin, vmax = center - span, center + span
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, rotation=90 if len(xlabels) > 8 else 0, fontsize=fontsize)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=fontsize)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if annotate:
        lo, hi = (vmin if vmin is not None else np.nanmin(M)), (vmax if vmax is not None else np.nanmax(M))
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    t = (M[i, j] - lo) / max(hi - lo, 1e-12)
                    dark_bg = t > 0.6 if center is None else abs(t - 0.5) > 0.3
                    ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=fontsize - 1,
                            color="#ffffff" if dark_bg else TEXT)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=13)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=15)
    return im
