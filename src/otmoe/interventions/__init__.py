"""Inference-time baselines (no alignment training, no extra fine-tuning): they act on the fine-tuned model of the
no-alignment arm (XTREME tasks) or on the base model (zero-shot LLM benchmarks).

    router_steering   Bandarkar et al. (ICLR 2026)      otmoe.methods.router_steering
    incline           Wang et al. (ACL 2025)            otmoe.interventions.incline
"""

import json
import os
from types import SimpleNamespace
from typing import Dict, List

from otmoe.align.data import ENGLISH
from otmoe.xtreme.languages import ISO_TO_FLORES

# Selection grids, each the one of its own paper (chosen once on the XNLI dev sets, non-English mean, or XCOPA dev
# for zero-shot). The grids differ in size on purpose: each baseline gets the search its authors used.
#   Router Steering (Bandarkar et al., ICLR 2026, Sec. 4): tau in {0.25, 0.3, 0.4, 0.5}; soft steering with
#     lambda = 0.5, or hard steering.
#   INCLINE (Wang et al., ACL 2025; released code): alpha in [-1, 1] by steps of 0.1 (0 = no intervention).
STEERING_TAUS = (0.25, 0.3, 0.4, 0.5)
STEERING_MODES = ({"steer_mode": "soft", "steer_lambda": 0.5}, {"steer_mode": "hard"})
STEERING_GRID = [{"steer_tau": t, **m} for t in STEERING_TAUS for m in STEERING_MODES]
INCLINE_GRID = [{"alpha": round(0.1 * k, 1)} for k in range(-10, 11)]
INCLINE_PAIRS = 500
# written into selected.json; selections made with another grid are stale (pipeline.selection_outdated)
SELECTION_GRID_VERSION = "v2-paper-grids"


def parallel_pairs(align_set: dict, lang: str, n: int = INCLINE_PAIRS):
    """(target-language, English) sentence pairs of the shared alignment set for one ISO language."""
    code = ISO_TO_FLORES.get(lang)
    src, tgt = [], []
    for ri, t in align_set["items"]:
        if t == code:
            rec = align_set["records"][ri]
            src.append(rec[t])
            tgt.append(rec[ENGLISH])
            if len(src) >= n:
                break
    return src, tgt


def generic_english(align_set: dict, n: int = 1000) -> List[str]:
    seen, out = set(), []
    for ri, _ in align_set["items"]:
        s = align_set["records"][ri][ENGLISH]
        if s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) >= n:
                break
    return out


def steering_args(cfg: Dict, band: List[int]) -> SimpleNamespace:
    """Arguments expected by MoERouterController (layers are 1-indexed inclusive there)."""
    return SimpleNamespace(steering=cfg.get("steer_mode", "soft"), steer_lambda=cfg.get("steer_lambda", 0.5),
                           steer_tau=cfg["steer_tau"],
                           steer_layers=[min(band) + 1, max(band) + 1], steer_id_batch_size=8,
                           steer_id_max_length=512)


def steering_grid(delta, band: List[int]) -> List[Dict]:
    """STEERING_GRID, unless no tau of it selects any expert in the band for this model (Delta too small): then an
    equally sized grid with the paper's taus taken relative to max Delta (tau x max Delta / 0.5, so the largest
    tau selects only the top expert) is used; the fallback is flagged."""
    mx = float(delta[[l for l in band if l < delta.shape[0]]].max())
    if any(mx > g["steer_tau"] for g in STEERING_GRID):
        return STEERING_GRID
    taus = [round(t / max(STEERING_TAUS) * mx * 0.999, 4) for t in STEERING_TAUS]
    return [{"steer_tau": t, **m, "relative_tau_fallback": True} for t in taus for m in STEERING_MODES]


def load_selected(path: str) -> Dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["config"]


def save_selected(path: str, intervention: str, config: Dict, scores: List[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"intervention": intervention, "config": config, "grid_scores": scores,
                   "grid_version": SELECTION_GRID_VERSION}, f, indent=2)
