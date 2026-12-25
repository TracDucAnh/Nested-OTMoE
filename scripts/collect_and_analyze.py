#!/usr/bin/env python3
"""Collect every finished job of a plan run and analyze it.

    python scripts/collect_and_analyze.py --run_dir runs/small_granite3b

Reads   <run_dir>/{represent,zeroshot}/<arm>/s<seed>/results.json
        <run_dir>/ft/<arm>/<task>/s<seed>/results.json, <run_dir>/ftint/<arm>/<task>/s<seed>/results.json
        <run_dir>/align/<arm>/s<seed>/diagnostics/train_log.jsonl, <run_dir>/diag/nested_otmoe/s<seed>/
Writes  <out_dir>/README.md                         index of everything below (also the results-repo page)
        <out_dir>/tables/{report.md, tables.tex, summary.json, results_tidy.csv}
        <out_dir>/figures/main/                     XTREME / zero-shot per dataset, per-language gains, gain vs distance
        <out_dir>/figures/representation/           t-SNE of every arm, alignment-uniformity, retrieval & routing
                                                    divergence per layer
        <out_dir>/figures/training/                 alignment loss curves per arm, shared LB term, fine-tuning dev curves
        <out_dir>/figures/nested_otmoe/             anchor mixtures, language distance, OT plans (diagnose_nested.py)
With --push_repo, the whole <out_dir> (+ raw result JSONs) is uploaded to a Hugging Face dataset repo under
<push_tag>/ (results only: no checkpoints).

Conventions (docs/CLEAN_PROTOCOL.md §6)
  * per-dataset score = unweighted mean over target languages, English EXCLUDED (cross-lingual transfer);
    English is reported separately (dev_en / mmlu_en retention).
  * XTREME score = mean of the 4 category means (classification, structured prediction, QA, retrieval), as on
    the XTREME leaderboard; "XTREME-FT" = mean over the 7 fine-tuned datasets only (the set every arm has).
  * seeds: mean (± std when >1 seed).
  * significance: hierarchical paired bootstrap (1000 resamples; seeds with replacement, then test items per
    language, paired across arms) of each arm vs `none` and of the main method vs the best baseline, over EVERY
    seed shared by both arms; Delta = seed mean, 95% CI, one-sided p-value, Delta per seed.
  * near/far: languages split at the median routing divergence of the unaligned backbone (Tatoeba pairs,
    entropy-normalized JS averaged over MoE layers); gain = arm - none averaged over XTREME-FT datasets.
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

MAIN = "nested_otmoe"
REFERENCES = ("none", "cpt")
ABLATIONS = ()   # variants of the main method from the plan (`variants:`) are reported as ablations
NI_MARGIN = 0.5      # non-inferiority margin (points) of go/no-go criterion 2, fixed before seeing results
INFERENCE = ("router_steering", "incline")   # no representation stage (they act at inference on a fine-tuned model)
from otmoe.config import REPRESENT_PROTOCOL, TOKCLS_PROTOCOL  # noqa: E402
from otmoe.viz import ARM_LABEL, ARM_ORDER  # noqa: E402
# dataset -> (category, primary metric)
XTREME = {"xnli": ("classification", "accuracy"), "pawsx": ("classification", "accuracy"),
          "udpos": ("structured", "accuracy"), "panx": ("structured", "f1"),
          "xquad": ("qa", "f1"), "mlqa": ("qa", "f1"), "tydiqa": ("qa", "f1"),
          "tatoeba": ("retrieval", "accuracy"), "bucc": ("retrieval", "accuracy")}
FT_DATASETS = ["xnli", "pawsx", "udpos", "panx", "xquad", "mlqa", "tydiqa"]
ZS = ["xcopa", "xstorycloze", "mmmlu"]


def arm_sort(arms):
    return sorted(arms, key=lambda a: (ARM_ORDER.index(a) if a in ARM_ORDER else len(ARM_ORDER), a))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def seed_of(path):
    return int(os.path.basename(os.path.dirname(path))[1:])


def results(pattern):
    """glob without archived runs (run_plan.py --purge_stale renames them to <dir>.stale-<time>)."""
    return sorted(p for p in glob.glob(pattern) if ".stale-" not in p)


def arm_pool(run_dir):
    """Arms of the plan's baseline pool (protocol.json written by run_plan.py); None = keep every arm found."""
    path = os.path.join(run_dir, "protocol.json") if run_dir else None
    if path and os.path.exists(path):
        pool = load_json(path).get("arms")
        return set(pool) if pool else None
    return None


# ------------------------------------------------------------------------------------------ collection
def collect(run_dir):
    rows, units = [], {}          # units[(arm, seed, dataset, lang)] = path
    extras = {"geometry": defaultdict(list), "viz": {}, "ft_logs": defaultdict(dict), "na": defaultdict(set),
              "budget": {}}

    def add(arm, seed, stage, ds, lang, metric, value):
        if value is not None:
            rows.append({"arm": arm, "seed": seed, "stage": stage, "dataset": ds, "lang": lang, "metric": metric,
                         "value": float(value)})

    outdated = []
    for path in results(f"{run_dir}/represent/*/s*/results.json"):
        arm, s, r = path.split(os.sep)[-3], seed_of(path), load_json(path)
        current = r.get("retrieval_protocol", "v1-mean-rawcos") == REPRESENT_PROTOCOL
        if not current:   # retrieval + geometry + embeddings of another measurement: not comparable (routing is)
            outdated.append(f"{arm}/s{s}")
        for ds, per in (r.get("retrieval", {}) if current else {}).items():
            for lang, v in per.items():
                add(arm, s, "represent", ds, lang, "accuracy", v["mean"])
                units[(arm, s, ds, lang)] = os.path.join(os.path.dirname(path), f"units.{ds}.{lang}.jsonl")
                for li, x in enumerate(v.get("per_layer_mean", [])):
                    add(arm, s, "represent_layer", ds, lang, f"layer{li}", x)
        for lang, v in r.get("routing_divergence", {}).items():
            add(arm, s, "represent", "routing_hjs", lang, "hjs", v["mean"])
            for li, x in v.get("per_layer", {}).items():
                add(arm, s, "represent_route_layer", "routing_hjs", lang, f"layer{li}", x)
        if "geometry" in r and current:
            extras["geometry"][arm].append(r["geometry"])
        npz = os.path.join(os.path.dirname(path), "viz_embeddings.npz")
        if current and os.path.exists(npz) and arm not in extras["viz"]:
            extras["viz"][arm] = npz
    if outdated:
        print(f"[collect] WARNING: retrieval of {outdated} was measured under another protocol than "
              f"{REPRESENT_PROTOCOL}; ignored (re-run them: run_plan.py --purge_stale)")
    for path in results(f"{run_dir}/zeroshot/*/s*/results.json"):
        arm, s, r = path.split(os.sep)[-3], seed_of(path), load_json(path)
        for b, per in r.get("benchmarks", {}).items():
            for lang, v in per.items():
                if arm in INFERENCE and not v.get("intervention_applied", True):
                    extras["na"][(arm, b)].add(lang)     # not applied -> N/A, never the backbone's score
                    continue
                add(arm, s, "zeroshot", b, lang, "accuracy", v.get("accuracy"))
                units[(arm, s, b, lang)] = os.path.join(os.path.dirname(path), f"units.{b}.{lang}.jsonl")
    for stage in ("ft", "ftint"):
        for path in results(f"{run_dir}/{stage}/*/*/s*/results.json"):
            parts = path.split(os.sep)
            arm, task, s, r = parts[-4], parts[-3], seed_of(path), load_json(path)
            if r.get("not_applicable"):
                continue
            if task in ("udpos", "panx") and r.get("tokcls_protocol", "v1-firstpiece") != TOKCLS_PROTOCOL:
                print(f"[collect] WARNING: {stage}/{arm}/{task}/s{s} uses another token-classification protocol "
                      f"than {TOKCLS_PROTOCOL}; ignored (re-run it: run_plan.py --purge_stale)")
                continue
            if stage == "ft" and (r.get("train_log") or {}).get("epochs") and arm not in extras["ft_logs"][task]:
                extras["ft_logs"][task][arm] = r["train_log"]["epochs"]
            add(arm, s, "dev_en", task, "en", "main", (r.get("dev_en") or {}).get(
                "accuracy", (r.get("dev_en") or {}).get("f1")))
            for folder, per in r.get("tests", {}).items():
                for lang, v in per.items():
                    if arm in INFERENCE and not v.get("intervention_applied", True):
                        extras["na"][(arm, folder)].add(lang)
                        continue
                    for m in ("accuracy", "f1", "em"):
                        if m in v:
                            add(arm, s, "xtreme", folder, lang, m, v[m])
                    units[(arm, s, folder, lang)] = os.path.join(os.path.dirname(path), f"units.{folder}.{lang}.jsonl")
    for path in results(f"{run_dir}/align/*/s*/DONE.json"):
        arm, s = path.split(os.sep)[-3], seed_of(path)
        extras["budget"][f"{arm}/s{s}"] = load_json(path).get("budget") or {}
    pool = arm_pool(run_dir)
    if pool is not None:                     # results of arms removed from the pool (e.g. an old run) are ignored
        dropped = sorted({r["arm"] for r in rows} - pool)
        if dropped:
            print(f"[collect] ignoring arms outside the plan's pool: {dropped}")
        rows = [r for r in rows if r["arm"] in pool]
        units = {k: v for k, v in units.items() if k[0] in pool}
        for key in ("geometry", "viz"):
            extras[key] = {a: v for a, v in extras[key].items() if a in pool}
        extras["ft_logs"] = {t: {a: v for a, v in per.items() if a in pool} for t, per in extras["ft_logs"].items()}
        extras["budget"] = {r: b for r, b in extras["budget"].items() if r.split("/")[0] in pool}
        extras["na"] = {k: v for k, v in extras["na"].items() if k[0] in pool}
    extras["geometry"] = {a: {k: float(np.mean([g[k] for g in v])) for k in ("align", "uniform")}
                          for a, v in extras["geometry"].items()}
    extras["na"] = {f"{a}|{d}": sorted(v) for (a, d), v in extras["na"].items()}
    return rows, units, extras


def table(rows):
    """t[(stage, dataset, metric)][arm][seed][lang] = value"""
    t = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in rows:
        t[(r["stage"], r["dataset"], r["metric"])][r["arm"]][r["seed"]][r["lang"]] = r["value"]
    return t


def lang_mean(per_lang, exclude_en=True, langs=None, strict=False):
    """Unweighted mean over languages. strict: None unless EVERY language of `langs` has a value (an arm is never
    averaged over a smaller language set than the others)."""
    if strict and langs is not None and any(l not in per_lang for l in langs if not (exclude_en and l == "en")):
        return None
    vals = [v for l, v in per_lang.items() if (not exclude_en or l != "en") and (langs is None or l in langs)]
    return float(np.mean(vals)) if vals else None


def alignment_languages(run_dir):
    """ISO codes of the shared alignment set (protocol.json written by run_plan.py, else an align config)."""
    from otmoe.xtreme.languages import FLORES_TO_ISO

    path = os.path.join(run_dir, "protocol.json") if run_dir else None
    langs = None
    if path and os.path.exists(path):
        langs = load_json(path).get("align_languages")
    if langs is None and run_dir:
        import yaml

        for cfg in results(f"{run_dir}/align/*/s*/config.yaml"):
            with open(cfg, encoding="utf-8") as f:
                aset = (yaml.safe_load(f) or {}).get("align_set")
            man = os.path.splitext(aset)[0] + ".manifest.json" if aset else None
            if man and os.path.exists(man):
                langs = load_json(man)["languages"]
                break
    if langs is None:
        return None
    return {FLORES_TO_ISO.get(l, l) for l in langs}


def declared_languages(rows, align_iso):
    """Pre-declared language set of every dataset (fixed by rule, not by results): its test languages that are
    in the alignment set, English excluded. Languages outside it are reported separately ('unseen')."""
    by_ds = defaultdict(set)
    for r in rows:
        if r["stage"] in ("represent", "xtreme", "zeroshot") and r["lang"] != "en":
            by_ds[r["dataset"]].add(r["lang"])
    return {ds: (ls if align_iso is None else ls & align_iso) for ds, ls in by_ds.items()}, \
        {ds: (set() if align_iso is None else ls - align_iso) for ds, ls in by_ds.items()}


def seed_stats(per_seed, **kw):
    vals = [lang_mean(v, **kw) for v in per_seed.values()]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None), len(vals)


# ------------------------------------------------------------------------------------------ bootstrap
def read_units(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def unit_matrix(us):
    """-> (kind, array) where the dataset score is a function of column sums/means."""
    u0 = us[0]
    if "tp" in u0:
        return "ner", np.array([[u["tp"], u["fp"], u["fn"]] for u in us], dtype=float)
    if "total" in u0:
        return "pos", np.array([[u["correct"], u["total"]] for u in us], dtype=float)
    if "f1" in u0:
        return "mean", np.array([[u["f1"]] for u in us], dtype=float)
    return "mean", np.array([[np.nan if u["correct"] is None else u["correct"]] for u in us], dtype=float)


def score_from(kind, sums_or_means):
    s = sums_or_means
    if kind == "ner":
        return 100.0 * 2 * s[..., 0] / np.maximum(2 * s[..., 0] + s[..., 1] + s[..., 2], 1e-9)
    if kind == "pos":
        return 100.0 * s[..., 0] / np.maximum(s[..., 1], 1e-9)
    return 100.0 * s[..., 0]                      # every per-example unit (correct, f1) is in [0, 1]


def paired_bootstrap(units, a, b, seeds, dataset, langs, n_boot=1000, rng_seed=0):
    """Delta = score(a) - score(b) on `dataset`, averaged over languages, then over ALL `seeds` shared by both arms.

    Hierarchical paired bootstrap: each resample draws the seeds with replacement (when there are > 1, so seed
    variance enters the interval) and, per language, the test items with replacement; the same item indices are
    used for both arms and every seed (paired). Only languages present for both arms in every seed are used, and an
    item is kept only if it is valid for both arms in every seed, so all seeds compare the same set.
    Returns {diff, p (one-sided, P(Delta* <= 0)), ci95, per_seed, seeds, n_langs} or None."""
    rng = np.random.default_rng(rng_seed)
    seeds = list(seeds)
    raw = {}
    for lang in langs:
        per = []
        for s in seeds:
            pa, pb = units.get((a, s, dataset, lang)), units.get((b, s, dataset, lang))
            if not pa or not pb or not os.path.exists(pa) or not os.path.exists(pb):
                break
            ua, ub = read_units(pa), read_units(pb)
            if len(ua) != len(ub) or not ua:
                break
            ka, ma = unit_matrix(ua)
            _, mb = unit_matrix(ub)
            per.append((ka, ma, mb))
        if len(per) == len(seeds) and len({p_[1].shape for p_ in per}) == 1:
            raw[lang] = per
    if not raw:
        return None
    S = len(seeds)
    obs = np.zeros(S)
    boot = np.zeros((S, n_boot))
    for lang, per in raw.items():
        keep = np.ones(len(per[0][1]), dtype=bool)
        for _, ma, mb in per:
            keep &= ~(np.isnan(ma).any(1) | np.isnan(mb).any(1))
        n = int(keep.sum())
        if n == 0:
            continue
        idx = rng.integers(0, n, size=(n_boot, n))
        for si, (ka, ma, mb) in enumerate(per):
            ma, mb = ma[keep], mb[keep]
            agg = (lambda m, axis: m.sum(axis)) if ka in ("ner", "pos") else (lambda m, axis: m.mean(axis))
            obs[si] += score_from(ka, agg(ma, 0)) - score_from(ka, agg(mb, 0))
            boot[si] += score_from(ka, agg(ma[idx], 1)) - score_from(ka, agg(mb[idx], 1))
    L = len(raw)
    obs, boot = obs / L, boot / L
    if S > 1:
        draw = rng.integers(0, S, size=(n_boot, S))
        dist = boot[draw, np.arange(n_boot)[:, None]].mean(1)
    else:
        dist = boot[0]
    lo, hi = np.percentile(dist, [2.5, 97.5])
    return {"diff": float(obs.mean()), "p": float((np.sum(dist <= 0) + 1) / (n_boot + 1)),
            "ci95": [float(lo), float(hi)], "per_seed": {str(s): float(v) for s, v in zip(seeds, obs)},
            "seeds": seeds, "n_langs": L}


# ------------------------------------------------------------------------------------------ analysis
def fmt(m, s=None, nd=1):
    if m is None:
        return "—"
    return f"{m:.{nd}f}" + (f" ± {s:.{nd}f}" if s is not None else "")


def analyze(rows, units, out_dir, n_boot, extras=None, run_dir=None):
    extras = extras or {"geometry": {}, "viz": {}, "ft_logs": {}}
    tab_dir = os.path.join(out_dir, "tables")
    os.makedirs(tab_dir, exist_ok=True)
    t = table(rows)
    arms = arm_sort({r["arm"] for r in rows})
    summary = {}
    align_iso = alignment_languages(run_dir)
    declared, unseen = declared_languages(rows, align_iso)
    summary["declared_languages"] = {d: sorted(v) for d, v in declared.items()}
    summary["unseen_languages"] = {d: sorted(v) for d, v in unseen.items() if v}
    summary["not_applicable"] = extras.get("na", {})
    summary["align_budget"] = extras.get("budget", {})

    def agg(stage, ds, metric, arm, **kw):
        return seed_stats(t[(stage, ds, metric)].get(arm, {}), langs=declared.get(ds), strict=True, **kw)

    # -- representation
    rep = {}
    for arm in arms:
        rep[arm] = {"tatoeba": agg("represent", "tatoeba", "accuracy", arm)[:2],
                    "bucc": agg("represent", "bucc", "accuracy", arm)[:2],
                    "routing_hjs": seed_stats(t[("represent", "routing_hjs", "hjs")].get(arm, {}))[:2]}
    summary["representation"] = rep

    # -- XTREME
    xt = {}
    for arm in arms:
        per = {}
        for ds, (cat, metric) in XTREME.items():
            stage = "represent" if cat == "retrieval" else "xtreme"
            per[ds] = agg(stage, ds, metric, arm)[:2]
        cats = defaultdict(list)
        for ds, (cat, _) in XTREME.items():
            if per[ds][0] is not None:
                cats[cat].append(per[ds][0])
        all_cats = {"classification", "structured", "qa", "retrieval"}
        per["xtreme_score"] = (float(np.mean([np.mean(v) for v in cats.values()])), None) \
            if set(cats) == all_cats and all(per[d][0] is not None for d in XTREME) else (None, None)
        ft_vals = [per[d][0] for d in FT_DATASETS]
        per["xtreme_ft"] = (float(np.mean(ft_vals)), None) if all(v is not None for v in ft_vals) else (None, None)
        dev = [seed_stats(t[("dev_en", task, "main")].get(arm, {}), exclude_en=False)[0]
               for task in ("xnli", "pawsx", "udpos", "panx", "squad", "tydiqa")]
        dev = [v for v in dev if v is not None]
        per["dev_en"] = (float(np.mean(dev)) if dev else None, None)   # English dev, mean over fine-tuned tasks
        xt[arm] = per
    summary["xtreme"] = xt

    # -- zero-shot
    zs = {}
    for arm in arms:
        zs[arm] = {b: agg("zeroshot", b, "accuracy", arm)[:2] for b in ZS}
        zs[arm]["mmlu_en"] = seed_stats(t[("zeroshot", "mmlu_en", "accuracy")].get(arm, {}), exclude_en=False)[:2]
        vals = [zs[arm][b][0] for b in ZS]
        zs[arm]["avg"] = (float(np.mean(vals)), None) if all(v is not None for v in vals) else (None, None)
    summary["zeroshot"] = zs

    # -- significance
    seeds_of = defaultdict(set)
    for r in rows:
        seeds_of[r["arm"]].add(r["seed"])

    def langs_of(ds):   # bootstrap over the declared language set only, like the scores
        return sorted(declared.get(ds, set()))

    datasets = [(d, "xtreme" if XTREME[d][0] != "retrieval" else "represent") for d in XTREME] + [(b, "zeroshot") for b in ZS]
    sig = defaultdict(dict)
    variants = set()   # plan variants (arm name != alignment method, see run_plan.py arms.json) are ablations
    if run_dir and os.path.exists(os.path.join(run_dir, "arms.json")):
        variants = {k for k, m in load_json(os.path.join(run_dir, "arms.json")).items() if k != m}
    baselines = [a for a in arms if a not in REFERENCES + ABLATIONS + (MAIN,) and a not in variants]
    for ds, _ in datasets:
        for arm in arms:
            if arm == "none":
                continue
            common = sorted(seeds_of[arm] & seeds_of["none"])
            if common:
                res = paired_bootstrap(units, arm, "none", common, ds, langs_of(ds), n_boot)
                if res is not None:
                    sig[ds][f"{arm}_vs_none"] = res
        if MAIN in arms:
            scored = [(xt.get(a, {}).get(ds, (None,))[0] if ds in XTREME else zs.get(a, {}).get(ds, (None,))[0], a)
                      for a in baselines]
            scored = [x for x in scored if x[0] is not None]
            if scored:
                best = max(scored)[1]
                common = sorted(seeds_of[MAIN] & seeds_of[best])
                if common:
                    res = paired_bootstrap(units, MAIN, best, common, ds, langs_of(ds), n_boot)
                    if res is not None:
                        sig[ds]["main_vs_best_baseline"] = {"baseline": best, **res,
                                                            "non_inferior": res["ci95"][0] > -NI_MARGIN,
                                                            "ni_margin": NI_MARGIN}
            for abl in [x for x in arms if x in ABLATIONS or x in variants]:   # does the full method beat its ablations?
                common = sorted(seeds_of[MAIN] & seeds_of[abl])
                if common:
                    res = paired_bootstrap(units, MAIN, abl, common, ds, langs_of(ds), n_boot)
                    if res is not None:
                        sig[ds][f"{MAIN}_vs_{abl}"] = res
    summary["significance"] = sig

    # -- near / far languages (routing divergence of the unaligned backbone)
    base_div = {}
    for s, per in t[("represent", "routing_hjs", "hjs")].get("none", {}).items():
        for lang, v in per.items():
            base_div.setdefault(lang, []).append(v)
    base_div = {l: float(np.mean(v)) for l, v in base_div.items()}
    nearfar = {}
    if base_div:
        med = float(np.median(list(base_div.values())))
        near = {l for l, v in base_div.items() if v <= med}
        far = {l for l, v in base_div.items() if v > med}
        for arm in arms:
            if arm == "none":
                continue
            out = {}
            for name, group in (("near", near), ("far", far)):
                gains = []
                for ds in FT_DATASETS:
                    metric = XTREME[ds][1]
                    g = group & declared.get(ds, set())
                    a = seed_stats(t[("xtreme", ds, metric)].get(arm, {}), langs=g, strict=True)[0]
                    b = seed_stats(t[("xtreme", ds, metric)].get("none", {}), langs=g, strict=True)[0]
                    if a is not None and b is not None:
                        gains.append(a - b)
                out[name] = float(np.mean(gains)) if gains else None
            nearfar[arm] = out
        summary["near_far"] = {"median_hjs": med, "near": sorted(near), "far": sorted(far), "gain_vs_none": nearfar}
        summary["base_routing_hjs"] = base_div

    summary["geometry"] = extras["geometry"]
    # per-language scores outside the declared sets (e.g. XCOPA ht/qu: no alignment data for any arm)
    summary["unseen_scores"] = {
        ds: {arm: {l: seed_stats({s: {l: v[l]} for s, v in t[(st, ds, m)].get(arm, {}).items() if l in v})[0]
                   for l in sorted(ls)} for arm in arms}
        for ds, ls in unseen.items() if ls
        for st, m in [("zeroshot", "accuracy") if ds in ZS else ("xtreme", XTREME.get(ds, ("", "accuracy"))[1])]}
    with open(os.path.join(tab_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    write_report(summary, arms, tab_dir)
    write_tex(summary, arms, tab_dir)
    figs = figures(t, summary, base_div, extras, run_dir, os.path.join(out_dir, "figures"))
    summary["_figures"] = figs
    return summary


def bold_best(values, higher=True):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return max(vals) if higher else min(vals)


def write_report(S, arms, out_dir):
    L = ["# Results\n", "Scores are means over target languages (English excluded); ± = std over seeds. "
         "**bold** = best arm; † = p<0.05 vs No alignment, ‡ = main method p<0.05 vs best baseline "
         "(paired bootstrap, one-sided).\n"]

    def mark(ds, arm):
        sig = S["significance"].get(ds, {})
        m = ""
        if sig.get(f"{arm}_vs_none", {}).get("p", 1) < 0.05 and sig[f"{arm}_vs_none"]["diff"] > 0:
            m += "†"
        if arm == MAIN and sig.get("main_vs_best_baseline", {}).get("p", 1) < 0.05 \
                and sig["main_vs_best_baseline"]["diff"] > 0:
            m += "‡"
        return m

    def tbl(title, cols, getter, higher=None, sigds=None, rows=None, nd=None):
        higher, nd, rows = higher or {}, nd or {}, rows or arms
        L.append(f"\n## {title}\n")
        L.append("| Arm | " + " | ".join(c for c, _ in cols) + " |")
        L.append("|---|" + "---|" * len(cols))
        best = {c: bold_best([getter(a, k)[0] for a in rows], higher.get(c, True)) for c, k in cols}
        for a in rows:
            cells = []
            for c, k in cols:
                m, s = getter(a, k)
                cell = fmt(m, s, nd.get(c, 1)) + (mark(sigds[c], a) if sigds and c in sigds and m is not None else "")
                cells.append(f"**{cell}**" if m is not None and m == best[c] else cell)
            L.append(f"| {ARM_LABEL.get(a, a)} | " + " | ".join(cells) + " |")

    tbl("Representation quality (before fine-tuning)",
        [("Tatoeba", "tatoeba"), ("BUCC (gold pairs)", "bucc"), ("Routing D_HJS ↓", "routing_hjs")],
        lambda a, k: S["representation"].get(a, {}).get(k, (None, None)), higher={"Routing D_HJS ↓": False},
        sigds={"Tatoeba": "tatoeba", "BUCC (gold pairs)": "bucc"}, nd={"Routing D_HJS ↓": 4},
        rows=[a for a in arms if a not in INFERENCE])
    xcols = [(d.upper() if d != "pawsx" else "PAWS-X", d) for d in XTREME] + [("XTREME", "xtreme_score"),
                                                                              ("XTREME-FT", "xtreme_ft")]
    tbl("XTREME (English fine-tuning, zero-shot transfer)", xcols,
        lambda a, k: S["xtreme"].get(a, {}).get(k, (None, None)),
        sigds={c: k for c, k in xcols if k in XTREME})
    zcols = [("XCOPA", "xcopa"), ("XStoryCloze", "xstorycloze"), ("MMMLU", "mmmlu"), ("Avg", "avg"),
             ("MMLU-en (retention)", "mmlu_en")]
    tbl("Zero-shot LLM benchmarks (no fine-tuning)", zcols,
        lambda a, k: S["zeroshot"].get(a, {}).get(k, (None, None)), sigds={c: k for c, k in zcols if k in ZS})
    if "near_far" in S:
        nf = S["near_far"]
        L.append("\n## Gain over No alignment by routing distance of the language (XTREME-FT datasets)\n")
        L.append(f"Median base D_HJS = {nf['median_hjs']:.4f}. Near: {', '.join(nf['near'])}. "
                 f"Far: {', '.join(nf['far'])}.\n")
        L.append("| Arm | Near Δ | Far Δ |\n|---|---|---|")
        for a in arms:
            if a in nf["gain_vs_none"]:
                g = nf["gain_vs_none"][a]
                L.append(f"| {ARM_LABEL.get(a, a)} | {fmt(g['near'], nd=2)} | {fmt(g['far'], nd=2)} |")
    L.append("\n## Language sets (fixed by rule before results)\n")
    L.append("Each dataset score averages its test languages that are in the shared alignment set (English "
             "excluded); an arm missing any of them is N/A. Languages outside the set are listed separately below.\n")
    for ds, ls in S.get("declared_languages", {}).items():
        L.append(f"- {ds}: {len(ls)} languages ({', '.join(ls)})")
    if S.get("not_applicable"):
        L.append("\n## Not applicable (intervention not applied: reported N/A, never the backbone score)\n")
        for key, ls in sorted(S["not_applicable"].items()):
            arm, ds = key.split("|")
            L.append(f"- {ARM_LABEL.get(arm, arm)} / {ds}: {', '.join(ls)}")
    if S.get("unseen_scores"):
        L.append("\n## Languages outside the alignment set (not in the main scores)\n")
        for ds, per in S["unseen_scores"].items():
            ls = sorted({l for v in per.values() for l in v})
            L.append(f"\n**{ds}**\n\n| Arm | " + " | ".join(ls) + " |\n|---|" + "---|" * len(ls))
            for a in arms:
                if a in per:
                    L.append(f"| {ARM_LABEL.get(a, a)} | " + " | ".join(fmt(per[a].get(l)) for l in ls) + " |")
    if S.get("align_budget"):
        L.append("\n## Alignment budget actually used\n")
        L.append("Every trained arm has the same items, order, optimizer steps and batch; compute per step differs "
                 "by method (number of forwards, Nested-OTMoE probing and anchors), so claims are under an equal "
                 "item/step budget, not equal FLOPs. A smaller micro-batch than configured (memory probe or OOM) "
                 "changes the alignment objective and is flagged. Gradient checkpointing (chosen by the memory "
                 "probe) leaves the result unchanged and only adds wall-clock time.\n")
        L.append("| Run | Optimizer steps | Wall-clock (h) | Min micro-batch / configured | Grad. checkpointing | "
                 "Probe peak (GB) | Items skipped (OOM) | Deviation |\n|---|---|---|---|---|---|---|---|")
        for run, b in sorted(S["align_budget"].items()):
            if not b:
                continue
            mb = b.get("min_micro_batch_size")
            L.append(f"| {run} | {b.get('optimizer_steps')} | {fmt(b.get('wall_clock_hours'), nd=2)} | "
                     f"{fmt(mb, nd=1)} / {b.get('configured_micro_batch_size')} | "
                     f"{'yes' if b.get('gradient_checkpointing') else 'no'} | {fmt(b.get('probe_peak_gb'), nd=1)} | "
                     f"{b.get('items_skipped_oom')} | "
                     f"{'**yes**' if b.get('protocol_deviation') else 'no'} |")
    L.append("\n## Significance (hierarchical paired bootstrap over every shared seed and the test items)\n")
    L.append("| Dataset | Comparison | Δ (seed mean) | 95% CI | p (one-sided) | Δ per seed |\n|---|---|---|---|---|---|")
    for ds, comps in S["significance"].items():
        for name, v in comps.items():
            label = f"{MAIN} vs {v['baseline']}" if name == "main_vs_best_baseline" else name.replace("_vs_", " vs ")
            per = ", ".join(f"s{k}: {x:+.2f}" for k, x in v["per_seed"].items())
            ni = f" (non-inferior at δ={v['ni_margin']}: {'yes' if v['non_inferior'] else 'NO'})" if "non_inferior" in v else ""
            L.append(f"| {ds} | {label}{ni} | {v['diff']:+.2f} | [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] | "
                     f"{v['p']:.3f} | {per} |")
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def write_tex(S, arms, out_dir):
    def row(a, vals):
        return ARM_LABEL.get(a, a).replace("_", r"\_") + " & " + " & ".join(vals) + r" \\"

    def cells(getter, keys, higher=None, nd=None):
        higher, nd = higher or {}, nd or {}
        best = {k: bold_best([getter(a, k)[0] for a in arms], higher.get(k, True)) for k in keys}
        out = {}
        for a in arms:
            out[a] = []
            for k in keys:
                m, s = getter(a, k)
                d = nd.get(k, 1)
                c = "--" if m is None else f"{m:.{d}f}" + (rf"$_{{\pm {s:.{d}f}}}$" if s is not None else "")
                out[a].append(rf"\textbf{{{c}}}" if m is not None and m == best[k] else c)
        return out

    T = []
    keys = list(XTREME) + ["xtreme_score", "xtreme_ft"]
    c = cells(lambda a, k: S["xtreme"].get(a, {}).get(k, (None, None)), keys)
    T += [r"\begin{table*}[t]\centering\small", r"\begin{tabular}{l" + "c" * len(keys) + "}", r"\toprule",
          r"Arm & XNLI & PAWS-X & POS & NER & XQuAD & MLQA & TyDiQA & Tatoeba & BUCC & XTREME & XTREME-FT \\",
          r"\midrule"] + [row(a, c[a]) for a in arms] + [r"\bottomrule", r"\end{tabular}",
                                                          r"\caption{XTREME: English fine-tuning, zero-shot transfer; "
                                                          r"mean over target languages (English excluded).}",
                                                          r"\end{table*}", ""]
    keys = ZS + ["avg", "mmlu_en"]
    c = cells(lambda a, k: S["zeroshot"].get(a, {}).get(k, (None, None)), keys)
    T += [r"\begin{table}[t]\centering\small", r"\begin{tabular}{lccccc}", r"\toprule",
          r"Arm & XCOPA & XStoryCloze & MMMLU & Avg & MMLU-en \\", r"\midrule"] + [row(a, c[a]) for a in arms] + \
         [r"\bottomrule", r"\end{tabular}", r"\caption{Zero-shot multilingual LLM benchmarks.}", r"\end{table}", ""]
    keys = ["tatoeba", "bucc", "routing_hjs"]
    c = cells(lambda a, k: S["representation"].get(a, {}).get(k, (None, None)), keys, {"routing_hjs": False},
              {"routing_hjs": 4})
    rep_arms = [a for a in arms if a not in INFERENCE]
    T += [r"\begin{table}[t]\centering\small", r"\begin{tabular}{lccc}", r"\toprule",
          r"Arm & Tatoeba & BUCC & $D_{\mathrm{HJS}}\downarrow$ \\", r"\midrule"] + [row(a, c[a]) for a in rep_arms] + \
         [r"\bottomrule", r"\end{tabular}", r"\caption{Representation quality before fine-tuning.}", r"\end{table}"]
    with open(os.path.join(out_dir, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(T) + "\n")


def figures(t, S, base_div, extras, run_dir, fig_dir):
    """Every figure, each in its own try-block so one failure never hides the others. -> {group: [paths]}"""
    from otmoe.viz import figures as F

    out = defaultdict(list)

    def run(group, fn, *args):
        try:
            out[group] += fn(*args)
        except Exception as e:  # noqa: BLE001
            print(f"[figures] {fn.__name__} skipped: {type(e).__name__}: {e}")

    main, rep, trn = (os.path.join(fig_dir, g) for g in ("main", "representation", "training"))
    run("main", F.score_panels, S["xtreme"], list(XTREME), F.XTREME_NAMES, "score (non-English mean)",
        os.path.join(main, "xtreme_by_dataset"))
    run("main", F.score_panels, S["zeroshot"], ZS + ["mmlu_en"], F.ZS_NAMES, "accuracy",
        os.path.join(main, "zeroshot_by_benchmark"), 4)

    def stage_metric(d):
        return ("represent" if XTREME[d][0] == "retrieval" else "xtreme", XTREME[d][1]) if d in XTREME \
            else ("zeroshot", "accuracy")
    run("main", F.gain_heatmaps, t, base_div, FT_DATASETS + ZS, stage_metric, main)
    run("main", F.gain_vs_divergence, t, base_div, FT_DATASETS, lambda d: XTREME[d][1],
        os.path.join(main, "gain_vs_routing_divergence"))

    run("representation", F.layer_curves, t, "represent_layer", "tatoeba", "Tatoeba accuracy (non-English mean)",
        "Cross-lingual retrieval per layer", os.path.join(rep, "retrieval_by_layer"))
    run("representation", F.layer_curves, t, "represent_route_layer", "routing_hjs",
        "routing divergence $D_{\\mathrm{HJS}}$ to English", "Routing divergence per MoE layer",
        os.path.join(rep, "routing_divergence_by_layer"))
    run("representation", F.align_uniform, extras["geometry"], os.path.join(rep, "alignment_uniformity"))
    viz = {}
    for arm, p in extras["viz"].items():
        with np.load(p) as z:
            viz[arm] = {k: z[k] for k in z.files}
    have = sorted({k.split("__")[0] for v in viz.values() for k in v})
    groups = [g for g in F.TSNE_GROUPS if all(l in have for l in g)] or \
        [tuple(have[i:i + 3]) for i in range(0, len(have), 3) if have[i:i + 3]]   # <= 3 hues per scatter
    for g in groups:
        run("representation", F.representation_space, viz, g, os.path.join(rep, "tsne_" + "-".join(g)))

    if run_dir:
        run("training", F.alignment_curves, run_dir, None, trn)
    run("training", F.finetune_curves, extras["ft_logs"], os.path.join(trn, "finetune_dev_curves"))

    if run_dir:   # Nested-OTMoE diagnostics (scripts/diagnose_nested.py): copy figures + diag.json
        for d in sorted(glob.glob(os.path.join(run_dir, "diag", "*", "s*")))[:1]:
            dst = os.path.join(fig_dir, "nested_otmoe")
            os.makedirs(dst, exist_ok=True)
            for f in glob.glob(os.path.join(d, "figures", "*")) + glob.glob(os.path.join(d, "diag.json")):
                shutil.copy2(f, dst)
                out["nested_otmoe"].append(os.path.join(dst, os.path.basename(f)))
    return dict(out)


def write_readme(out_dir, S, figs, title, stage):
    """Index page of the analysis folder (also the page of <tag>/ in the results repo)."""
    rel = lambda p: os.path.relpath(p, out_dir)  # noqa: E731
    L = [f"# {title}\n", f"Stage: **{stage}**. Generated by `scripts/collect_and_analyze.py`. Protocol: "
         "docs/CLEAN_PROTOCOL.md of the code repository.\n"]
    report = os.path.join(out_dir, "tables", "report.md")
    if os.path.exists(report):
        with open(report, encoding="utf-8") as f:
            L.append(f.read().replace("# Results\n", "## Results\n", 1))
    names = {"main": "Main results", "representation": "Representation space (after alignment, before fine-tuning)",
             "training": "Training diagnostics", "nested_otmoe": "Nested-OTMoE diagnostics and visual samples"}
    for g in ("representation", "nested_otmoe", "main", "training"):
        pngs = [p for p in figs.get(g, []) if p.endswith(".png")]
        if pngs:
            L.append(f"\n## {names[g]}\n")
            for p in pngs:
                L.append(f"### {os.path.splitext(os.path.basename(p))[0]}\n\n![]({rel(p)})\n")
    L.append("\n## Files\n\n- `tables/`: report.md, tables.tex (LaTeX), summary.json, results_tidy.csv\n"
             "- `figures/<group>/`: every figure as PNG (300 dpi) and PDF\n- `raw/`: result JSON of every job\n")
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--out_dir", default=None, help="default <run_dir>/analysis")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--stage", default="final", help="label written in README (e.g. 'representation', 'final')")
    p.add_argument("--title", default=None)
    p.add_argument("--push_repo", default=None, help="HF dataset repo for results only, e.g. <ns>/otmoe-results")
    p.add_argument("--push_tag", default=None, help="folder inside the repo (default: run_dir name)")
    p.add_argument("--push_public", action="store_true", help="create the repo public (default private)")
    p.add_argument("--env_file", default=".env")
    a = p.parse_args(argv)
    out = a.out_dir or os.path.join(a.run_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    rows, units, extras = collect(a.run_dir)
    if not rows:
        raise SystemExit(f"no results under {a.run_dir}")
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    with open(os.path.join(out, "tables", "results_tidy.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "seed", "stage", "dataset", "lang", "metric", "value"])
        w.writeheader()
        w.writerows(rows)
    S = analyze(rows, units, out, a.n_boot, extras, a.run_dir)
    tag = a.push_tag or os.path.basename(os.path.normpath(a.run_dir))
    write_readme(out, S, S.get("_figures", {}), a.title or f"OT-MoE clean protocol: {tag}", a.stage)
    with open(os.path.join(out, "tables", "report.md"), encoding="utf-8") as f:
        print(f.read())
    nfig = sum(len([p for p in v if p.endswith(".png")]) for v in S.get("_figures", {}).values())
    print(f"wrote {out}/README.md, tables/ (report.md, tables.tex, summary.json, results_tidy.csv), {nfig} figures")
    if a.push_repo:
        from otmoe.pipeline.publish import push_results

        url = push_results(out, a.run_dir, a.push_repo, tag, private=not a.push_public, env_file=a.env_file,
                           stage=a.stage)
        print(f"pushed to {url}")
    with open(os.path.join(out, "DONE.json"), "w", encoding="utf-8") as f:
        json.dump({"ok": True, "rows": len(rows), "pushed_to": a.push_repo}, f)


if __name__ == "__main__":
    main()
