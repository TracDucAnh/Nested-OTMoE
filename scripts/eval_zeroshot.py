#!/usr/bin/env python3
"""Protocol stage 4: zero-shot multilingual LLM benchmarks on an (aligned) backbone, no fine-tuning.

    python scripts/eval_zeroshot.py --model ibm-granite/granite-3.1-3b-a800m-base \
        --init_adapter <ns>/otmoe-granite3b-nested_otmoe-s42 --out_dir runs/small/zeroshot/nested_otmoe/s42
    # inference-time arms act on the base model; their configuration is chosen once on XCOPA dev (non-English)
    python scripts/eval_zeroshot.py --model ... --intervention incline --select --out_dir runs/.../zsselect/incline/s42
    python scripts/eval_zeroshot.py --model ... --intervention incline \
        --intervention_config runs/.../zsselect/incline/s42/selected.json --out_dir runs/.../zeroshot/incline/s42
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from otmoe.align.data import load_alignment_set  # noqa: E402
from otmoe.interventions import (INCLINE_GRID, STEERING_GRID, generic_english, load_selected, steering_grid,  # noqa: E402
                                 parallel_pairs, save_selected, steering_args)
from otmoe.interventions.incline import Incline  # noqa: E402
from otmoe.modeling import default_middle_band, get_decoder, infer_moe_info, load_backbone, load_tokenizer  # noqa: E402
from otmoe.utils.common import atomic_write_json, get_logger, parse_layers, set_seed  # noqa: E402
from otmoe.zeroshot import build_benchmarks, score_items, subsample  # noqa: E402

logger = get_logger("eval_zeroshot")


def steering_prompts(benches, mmlu_dev: str, seed: int, n: int = 500):
    """English task prompts for Router Steering: XStoryCloze train (en) + MMLU validation; disjoint from test."""
    src = {"xstorycloze/train.en": lambda: benches["xstorycloze"].items("en", "train"),
           "mmlu/validation": lambda: benches["mmlu_en"].items("en", mmlu_dev)}
    prompts = []
    for name, fn in src.items():
        try:
            prompts += [it["prompt"] for it in subsample(fn(), n, seed)]
        except FileNotFoundError as e:
            raise SystemExit(f"Router Steering needs the {name} split ({e}); run scripts/data/prepare_xtreme.py "
                             "--tasks zeroshot (it is never replaced by the test split)")
    test = {it["prompt"] for b in ("xstorycloze", "mmlu_en") for l in benches[b].languages()
            if b == "mmlu_en" or l == "en" for it in benches[b].items(l)}
    kept = [p_ for p_ in prompts if p_ not in test]
    if len(kept) < len(prompts):
        logger.warning(f"Router Steering: dropped {len(prompts) - len(kept)} prompts that also occur in a test split")
    return kept


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="ibm-granite/granite-3.1-3b-a800m-base")
    p.add_argument("--init_adapter", default=None)
    p.add_argument("--adapter_revision", default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--benchmarks", nargs="+", default=["xcopa", "xstorycloze", "mmmlu", "mmlu_en"])
    p.add_argument("--xtreme_dir", default="data/xtreme")
    p.add_argument("--mmmlu_dir", default="data/downstream/mmmlu")
    p.add_argument("--mmlu_en", default="data/english_task/mmlu/test.json")
    p.add_argument("--mmlu_en_dev", default="data/english_task/mmlu/validation.json",
                   help="MMLU validation split: Router Steering task prompts (never the test split)")
    p.add_argument("--max_per_lang", type=json.loads, default={"mmmlu": 2000, "mmlu_en": 2000},
                   help='JSON {benchmark: n}; seeded subsample, identical for every arm')
    p.add_argument("--subsample_seed", type=int, default=0, help="fixed across arms AND training seeds")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--intervention", default="none", choices=["none", "router_steering", "incline"])
    p.add_argument("--intervention_config", default=None)
    p.add_argument("--select", action="store_true", help="grid-search the intervention on XCOPA dev (non-English)")
    p.add_argument("--align_set", default="data/alignment_set/xtreme40.json")
    p.add_argument("--middle_band", default=None)
    a = p.parse_args(argv)

    t0 = time.time()
    set_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from otmoe.utils.memory import apply_gpu_share

    apply_gpu_share(device)                       # this job's share of the GPU (OTMOE_GPU_SHARE, set by run_plan)
    tok = load_tokenizer(a.model)
    lm = load_backbone(a.model, a.init_adapter, a.dtype, device=device, attn_implementation=a.attn_implementation,
                       revision=a.adapter_revision)
    lm.eval()
    moe = infer_moe_info(lm)
    benches = build_benchmarks(a.xtreme_dir, a.mmmlu_dir, a.mmlu_en)

    # ------------------------------------------------------------------------------ interventions
    before, incline, cache = None, None, {}
    align_set = load_alignment_set(a.align_set) if a.intervention != "none" else None
    band = parse_layers(a.middle_band, moe.num_layers) or default_middle_band(moe.num_layers)
    if a.intervention == "incline":
        incline = Incline(lm)
        incline.attach()

        def set_positions(b):
            incline.positions = b["ctx_last"]
        before = set_positions
    controller = None
    if a.intervention == "router_steering":
        from otmoe.methods.router_steering import MoERouterController

        controller = MoERouterController(lm)
        # task-specific experts: English prompts of the zero-shot task formats (TRAIN / VALIDATION splits only,
        # so no evaluated item is seen at selection time) vs generic English sentences of the alignment set
        en_prompts = steering_prompts(benches, a.mmlu_en_dev, a.subsample_seed)
        delta = controller.compute_delta(tok, en_prompts, generic_english(align_set),
                                         steering_args(STEERING_GRID[0], band), device)

    state = {}

    def configure(conf, lang):
        if a.intervention == "router_steering":
            if state.get("conf") == conf:          # same configuration for every language: configure once
                return state["ok"]
            controller.mode = "off"
            state.update(conf=conf, ok=False)
            try:
                controller.configure(delta, steering_args(conf, band))
                state["ok"] = True
            except RuntimeError:
                return False
            return True
        if a.intervention == "incline":
            incline.alpha = 0.0
            if lang == "en":
                return False
            src, tgt = parallel_pairs(align_set, lang)
            if not src:
                return False
            if lang not in cache:
                incline.fit(get_decoder(lm), tok, src, tgt, device)
                cache[lang] = incline.W
            incline.W, incline.alpha = cache[lang], conf["alpha"]
            return True
        return False

    def accuracy(items, lang, conf):
        applied = configure(conf, lang)
        preds = score_items(lm, tok, items, device, a.batch_size, before_forward=before)
        correct = [None if p_ is None else int(p_ == it["label"]) for p_, it in zip(preds, items)]
        valid = [c for c in correct if c is not None]
        return correct, {"accuracy": 100.0 * float(np.mean(valid)) if valid else None, "n": len(items),
                         "n_skipped": len(items) - len(valid), "intervention_applied": applied}

    if a.select:
        grid = steering_grid(delta, band) if a.intervention == "router_steering" else INCLINE_GRID
        dev = {l: benches["xcopa"].items(l, "dev") for l in benches["xcopa"].languages()
               if os.path.exists(os.path.join(a.xtreme_dir, "xcopa", f"dev.{l}.jsonl"))}
        scores = []
        for conf in grid:
            accs = [s["accuracy"] for l, items in dev.items() for s in [accuracy(items, l, conf)[1]]
                    if s["intervention_applied"] and s["accuracy"] is not None]
            scores.append({"config": conf, "xcopa_dev_mean": float(np.mean(accs)) if accs else None})
            logger.info(f"select {conf}: {scores[-1]['xcopa_dev_mean']}")
        valid = [s for s in scores if s["xcopa_dev_mean"] is not None]
        if not valid:
            raise SystemExit("no configuration of the grid is applicable on XCOPA dev (see log)")
        best = max(valid, key=lambda s: s["xcopa_dev_mean"])["config"]
        save_selected(os.path.join(a.out_dir, "selected.json"), a.intervention, best, scores)
        atomic_write_json(os.path.join(a.out_dir, "DONE.json"), {"selected": best})
        return
    conf = load_selected(a.intervention_config) if a.intervention != "none" else {}

    results = {"model": a.model, "init_adapter": a.init_adapter, "seed": a.seed, "intervention": a.intervention,
               "intervention_config": conf, "max_per_lang": a.max_per_lang, "benchmarks": {}}
    for name in a.benchmarks:
        b = benches[name]
        per_lang = {}
        for lang in b.languages():
            items = subsample(b.items(lang), a.max_per_lang.get(name), a.subsample_seed)
            correct, summ = accuracy(items, lang, conf)
            per_lang[lang] = summ
            with open(os.path.join(a.out_dir, f"units.{name}.{lang}.jsonl"), "w", encoding="utf-8") as f:
                for c in correct:
                    f.write(json.dumps({"correct": c}) + "\n")
            logger.info(f"{name}[{lang}] {summ}")
        results["benchmarks"][name] = per_lang
    results["seconds"] = round(time.time() - t0, 1)
    atomic_write_json(os.path.join(a.out_dir, "results.json"), results)
    atomic_write_json(os.path.join(a.out_dir, "DONE.json"), {"ok": True})


if __name__ == "__main__":
    main()
