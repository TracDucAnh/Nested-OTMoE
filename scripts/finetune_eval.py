#!/usr/bin/env python3
"""Stage 3-4 of the clean protocol for one (arm, XTREME task, seed): English fine-tuning, then zero-shot
cross-lingual evaluation on every test language. Nothing is pushed to the Hub.

    # trained arm: backbone = base model + alignment adapter (Hub repo or local dir), merged
    python scripts/finetune_eval.py --task xnli --model ibm-granite/granite-3.1-3b-a800m-base \
        --init_adapter <ns>/otmoe-granite3b-afp-s42 --out_dir runs/small/ft/afp/xnli/s42
    # no-alignment arm (also saves its fine-tuned model locally for the inference-time arms)
    python scripts/finetune_eval.py --task xnli --model ... --out_dir runs/.../ft/none/xnli/s42 \
        --save_dir runs/.../ft/none/xnli/s42/model
    # inference-time arm: reuse that model, pick the config once on XNLI dev (--select), then evaluate
    python scripts/finetune_eval.py --task xnli --load_dir runs/.../ft/none/xnli/s42/model \
        --intervention incline --select --out_dir runs/.../select/incline/s42
    python scripts/finetune_eval.py --task pawsx --load_dir runs/.../ft/none/pawsx/s42/model \
        --intervention incline --intervention_config runs/.../select/incline/s42/selected.json --out_dir ...
"""

import argparse
import json
import os
import random
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from otmoe.align.data import load_alignment_set  # noqa: E402
from otmoe.config import TOKCLS_PROTOCOL  # noqa: E402
from otmoe.interventions import (INCLINE_GRID, STEERING_GRID, generic_english, load_selected, steering_grid,  # noqa: E402
                                 parallel_pairs, save_selected, steering_args)
from otmoe.interventions.incline import Incline  # noqa: E402
from otmoe.modeling import default_middle_band, get_decoder, infer_moe_info, load_backbone, load_tokenizer  # noqa: E402
from otmoe.modeling.lora import attach_lora  # noqa: E402
from otmoe.utils.common import atomic_write_json, get_logger, parse_layers, set_seed  # noqa: E402
from otmoe.xtreme import features as fx  # noqa: E402
from otmoe.xtreme.finetune import predict_units, summarize, train  # noqa: E402
from otmoe.xtreme.model import HeadModel, load_finetuned, save_finetuned  # noqa: E402
from otmoe.xtreme.tasks import TASKS, read_jsonl, split_path, test_languages  # noqa: E402

logger = get_logger("finetune_eval")


def load_cfg(path: str, task: str) -> dict:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {**raw.get("defaults", {}), **raw.get(task, {})}


def scale_batches(cfg: dict, scale: float) -> dict:
    """Memory-only knob: micro / eval batch sizes x scale (>= 1; micro capped at the effective batch_size)."""
    cfg = dict(cfg)
    bs = cfg["batch_size"]
    cfg["micro_batch_size"] = min(bs, max(1, int(round(cfg.get("micro_batch_size", bs) * scale))))
    cfg["eval_batch_size"] = max(1, int(round(cfg.get("eval_batch_size", 64) * scale)))
    return cfg


def featurize(spec, rows, tok, lang, cfg, train=False):
    if spec.kind == "seqcls":
        return fx.seqcls_features(rows, tok, spec.template, cfg["max_length"])
    if spec.kind == "tokcls":
        return fx.tokcls_features(rows, tok, lang, cfg["max_length"])
    return fx.qa_features(rows, tok, cfg["max_length"], cfg.get("doc_stride", 128), train=train)


def task_texts(spec, rows):
    """English task inputs as plain text (Router Steering expert identification)."""
    if spec.kind == "seqcls":
        return [spec.template[0] + r["text_a"] + spec.template[1] + r["text_b"] for r in rows]
    if spec.kind == "tokcls":
        return [" ".join(r["tokens"]) for r in rows]
    return ["Question: " + r["question"] + "\nContext: " + r["context"] for r in rows]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=sorted(TASKS))
    p.add_argument("--model", default="ibm-granite/granite-3.1-3b-a800m-base")
    p.add_argument("--init_adapter", default=None, help="alignment adapter (Hub repo or local dir); none = no alignment")
    p.add_argument("--adapter_revision", default=None)
    p.add_argument("--config", default="configs/protocol/finetune.yaml")
    p.add_argument("--data_dir", default="data/xtreme")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--save_dir", default=None, help="save the fine-tuned LoRA + head here (local only)")
    p.add_argument("--load_dir", default=None, help="skip fine-tuning: load a saved fine-tuned model")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--intervention", default="none", choices=["none", "router_steering", "incline"])
    p.add_argument("--intervention_config", default=None, help="selected.json written by a --select run")
    p.add_argument("--select", action="store_true", help="grid-search the intervention on XNLI dev (non-English)")
    p.add_argument("--align_set", default="data/alignment_set/xtreme40.json",
                   help="shared alignment set (INCLINE parallel pairs, Router Steering generic English)")
    p.add_argument("--middle_band", default=None, help="0-indexed band steered by Router Steering")
    p.add_argument("--max_eval_examples", type=int, default=None, help="debug: cap test examples per language")
    p.add_argument("--select_max_examples", type=int, default=1000)
    p.add_argument("--batch_scale", type=float, default=1.0,
                   help="memory knob of the plan: multiplies micro_batch_size and eval_batch_size of the config "
                        "(the effective batch_size, i.e. the protocol, is unchanged)")
    a = p.parse_args(argv)

    t0 = time.time()
    set_seed(a.seed)
    spec, cfg = TASKS[a.task], load_cfg(a.config, a.task)
    cfg = scale_batches(cfg, a.batch_scale)
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from otmoe.utils.memory import apply_gpu_share

    apply_gpu_share(device)                       # this job's share of the GPU (OTMOE_GPU_SHARE, set by run_plan)
    meta_path = os.path.join(a.load_dir, "finetuned.pt") if a.load_dir else None
    if meta_path:  # an inference-time arm evaluates the no-alignment model: same base, same task
        meta = torch.load(meta_path, map_location="cpu")["meta"]
        a.model, a.init_adapter = meta["model"], meta.get("init_adapter")

    tok = load_tokenizer(a.model)
    lm = load_backbone(a.model, a.init_adapter, a.dtype, device=device, attn_implementation=a.attn_implementation,
                       revision=a.adapter_revision)
    moe = infer_moe_info(lm)
    lora_args = SimpleNamespace(include_shared_expert=True, lora_router=False, lora_r=cfg["lora_r"],
                                lora_r_attn=cfg["lora_r"], lora_r_expert=cfg["lora_r"], lora_r_router=cfg["lora_r"],
                                lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"])
    lm = attach_lora(lm, lora_args, list(range(moe.num_layers)))
    model = HeadModel(lm, spec.kind, len(spec.labels or [])).to(device)
    model.head.float()
    pad = int(tok.pad_token_id)
    data = a.data_dir

    def eval_lang(folder, split, lang, limit=None, before=None):
        rows = read_jsonl(split_path(data, folder, split, lang), limit)
        feats = featurize(spec, rows, tok, lang, cfg)
        units = predict_units(model, spec.kind, rows, feats, lang, spec.labels, pad, device,
                              cfg.get("eval_batch_size", 64), before)
        return units, summarize(units, spec.metric)

    def main_score(summary):
        return summary.get(spec.metric, summary.get("accuracy", 0.0))

    # ------------------------------------------------------------------------------ fine-tuning
    log = {}
    if a.load_dir:
        load_finetuned(model, a.load_dir)
    else:
        rows = read_jsonl(split_path(data, spec.train, "train", "en"))
        if cfg.get("max_train") and len(rows) > cfg["max_train"]:
            rows = random.Random(a.seed).sample(rows, cfg["max_train"])   # same subset for every arm
        feats = featurize(spec, rows, tok, "en", cfg, train=True)
        logger.info(f"{a.task}: {len(rows)} English training examples -> {len(feats)} features")
        log = train(model, feats, lambda: main_score(eval_lang(spec.train, "dev", "en", cfg.get("dev_max"))[1]),
                    cfg, pad, device, a.seed)
        if a.save_dir:
            save_finetuned(model, a.save_dir, {"model": a.model, "init_adapter": a.init_adapter, "task": a.task,
                                               "seed": a.seed})

    # ------------------------------------------------------------------------------ interventions
    band = parse_layers(a.middle_band, moe.num_layers) or default_middle_band(moe.num_layers)
    before = None
    align_set = load_alignment_set(a.align_set) if a.intervention != "none" else None
    incline = None
    if a.intervention == "incline":
        if spec.kind != "seqcls":
            atomic_write_json(os.path.join(a.out_dir, "results.json"), {"not_applicable": True, "reason":
                              "INCLINE intervenes on the last token only; token-level heads are unaffected"})
            return
        incline = Incline(lm)
        incline.attach()

        def set_positions(b):
            incline.positions = b["attention_mask"].sum(1) - 1
        before = set_positions

    controller = None
    if a.intervention == "router_steering":
        from otmoe.methods.router_steering import MoERouterController

        controller = MoERouterController(lm)
        en_rows = read_jsonl(split_path(data, spec.train, "train", "en"), 1000)
        delta = controller.compute_delta(tok, task_texts(spec, en_rows), generic_english(align_set),
                                         steering_args(STEERING_GRID[0], band), device)

    state = {}

    def configure(conf, lang):
        """Activate one intervention configuration for one evaluation language. False = not applicable."""
        if a.intervention == "router_steering":
            if state.get("conf") == conf:          # same configuration for every language: configure once
                return state["ok"]
            controller.mode = "off"
            state.update(conf=conf, ok=False)
            try:
                controller.configure(delta, steering_args(conf, band))
                state["ok"] = True
            except RuntimeError:  # no expert above tau
                return False
            return True
        if a.intervention == "incline":
            if lang == "en":
                incline.alpha = 0.0
                return True
            src, tgt = parallel_pairs(align_set, lang)
            if not src:
                incline.alpha = 0.0
                return False
            incline.alpha = 0.0
            if lang not in state.setdefault("W", {}):       # one fit per language, shared by the whole grid
                incline.fit(get_decoder(lm), tok, src, tgt, device)
                state["W"][lang] = incline.W
            incline.W, incline.alpha = state["W"][lang], conf["alpha"]
            return True
        return True

    if a.select:
        grid = steering_grid(delta, band) if a.intervention == "router_steering" else INCLINE_GRID
        dev_langs = [l for l in test_languages(data, "xnli") if l != "en"
                     and os.path.exists(split_path(data, "xnli", "dev", l))]
        scores = []
        for conf in grid:
            accs = []
            for lang in dev_langs:
                if configure(conf, lang):
                    accs.append(main_score(eval_lang("xnli", "dev", lang, a.select_max_examples, before)[1]))
            scores.append({"config": conf, "xnli_dev_nonen_mean": float(np.mean(accs)) if accs else None})
            logger.info(f"select {conf}: {scores[-1]['xnli_dev_nonen_mean']}")
        valid = [s for s in scores if s["xnli_dev_nonen_mean"] is not None]
        if not valid:
            raise SystemExit("no configuration of the grid is applicable on XNLI dev (see log)")
        best = max(valid, key=lambda s: s["xnli_dev_nonen_mean"])["config"]
        save_selected(os.path.join(a.out_dir, "selected.json"), a.intervention, best, scores)
        atomic_write_json(os.path.join(a.out_dir, "DONE.json"), {"selected": best})
        return
    conf = load_selected(a.intervention_config) if a.intervention != "none" else {}

    # ------------------------------------------------------------------------------ evaluation
    results = {"task": a.task, "model": a.model, "init_adapter": a.init_adapter, "seed": a.seed,
               **({"tokcls_protocol": TOKCLS_PROTOCOL} if spec.kind == "tokcls" else {}),
               "batch": {k: cfg.get(k) for k in ("batch_size", "micro_batch_size", "eval_batch_size", "lr")},
               "intervention": a.intervention, "intervention_config": conf, "train_log": log, "tests": {}}
    en_units, en_sum = eval_lang(spec.train, "dev", "en", cfg.get("dev_max"))
    results["dev_en"] = en_sum
    for folder in spec.tests:
        per_lang = {}
        for lang in test_languages(data, folder):
            applicable = configure(conf, lang)
            units, summ = eval_lang(folder, "test", lang, a.max_eval_examples, before)
            summ["intervention_applied"] = bool(applicable and a.intervention != "none")
            per_lang[lang] = summ
            with open(os.path.join(a.out_dir, f"units.{folder}.{lang}.jsonl"), "w", encoding="utf-8") as f:
                for u in units:
                    f.write(json.dumps(u, ensure_ascii=False) + "\n")
            logger.info(f"{folder}[{lang}] {summ}")
        results["tests"][folder] = per_lang
    results["seconds"] = round(time.time() - t0, 1)
    atomic_write_json(os.path.join(a.out_dir, "results.json"), results)
    atomic_write_json(os.path.join(a.out_dir, "DONE.json"), {"ok": True})


if __name__ == "__main__":
    main()
