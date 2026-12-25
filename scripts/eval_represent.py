#!/usr/bin/env python3
"""Protocol stage 2: representation quality of an (aligned) backbone, before any fine-tuning.

    python scripts/eval_represent.py --model ibm-granite/granite-3.1-3b-a800m-base \
        --init_adapter <ns>/otmoe-granite3b-afp-s42 --out_dir runs/small/represent/afp/s42

Writes results.json (retrieval protocol v2: mean pooling without the first token + per-language centring, see
otmoe.represent):
    retrieval_protocol = otmoe.represent.PROTOCOL
    retrieval.{tatoeba,bucc}.<lang> = {x2en, en2x, mean (primary layer), per_layer_mean: [...],
                                       raw: {x2en, en2x, mean, per_layer_mean}}   (raw = protocol v1, reference only)
    routing_divergence.<lang> = {per_layer: {layer: D_HJS}, mean}  (Tatoeba pairs)
    geometry = alignment / uniformity of the primary-layer v2 embeddings (centred per language)
plus units.<dataset>.<lang>.jsonl (per-sentence correctness at the primary layer, for paired bootstrap).
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from otmoe.modeling import infer_moe_info, load_backbone, load_tokenizer  # noqa: E402
from otmoe.represent import PROTOCOL, alignment_uniformity, center, encode, hjs, retrieval_units  # noqa: E402
from otmoe.utils.common import atomic_write_json, get_logger, set_seed  # noqa: E402
from otmoe.xtreme.tasks import read_jsonl, split_path, test_languages  # noqa: E402

logger = get_logger("eval_represent")
VIZ_LANGS = ("de", "ru", "zh", "ar", "hi", "sw", "ja", "th")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="ibm-granite/granite-3.1-3b-a800m-base")
    p.add_argument("--init_adapter", default=None)
    p.add_argument("--adapter_revision", default=None)
    p.add_argument("--data_dir", default="data/xtreme")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--datasets", nargs="+", default=["tatoeba", "bucc"])
    p.add_argument("--max_pairs", type=int, default=1000, help="per language (Tatoeba has <=1000)")
    p.add_argument("--langs", nargs="*", default=None,
                   help="only these test languages (quick pilot checks; the protocol uses all of them)")
    p.add_argument("--layer", type=int, default=None, help="primary layer index into hidden_states; default L//2")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--viz_langs", nargs="*", default=list(VIZ_LANGS),
                   help="Tatoeba languages whose embeddings are saved for the representation-space figures")
    p.add_argument("--viz_n", type=int, default=200, help="pairs per viz language")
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
    L = infer_moe_info(lm).num_layers
    primary = a.layer if a.layer is not None else L // 2
    res = {"model": a.model, "init_adapter": a.init_adapter, "primary_layer": primary, "retrieval_protocol": PROTOCOL,
           "retrieval": {}, "routing_divergence": {}}

    viz, geo_x, geo_en = {}, [], []
    for ds in a.datasets:
        res["retrieval"][ds] = {}
        for lang in test_languages(a.data_dir, ds):
            if a.langs and lang not in a.langs:
                continue
            rows = read_jsonl(split_path(a.data_dir, ds, "test", lang), a.max_pairs)
            route = ds == "tatoeba"
            px, rx = encode(lm, tok, [r["src"] for r in rows], device, a.batch_size, a.max_length, route)
            pe, re_ = encode(lm, tok, [r["tgt"] for r in rows], device, a.batch_size, a.max_length, route)

            def score(ex, ee, centered):
                per_layer, units = [], None
                for l in range(ex.shape[0]):
                    u = retrieval_units(ex[l], ee[l], centered=centered)
                    per_layer.append(50.0 * (np.mean(u["x2en"]) + np.mean(u["en2x"])))
                    if l == primary:
                        units = u
                return {"x2en": 100.0 * float(np.mean(units["x2en"])), "en2x": 100.0 * float(np.mean(units["en2x"])),
                        "mean": float(per_layer[primary]),
                        "per_layer_mean": [round(float(v), 2) for v in per_layer]}, units

            ex, ee = px["skip_first"], pe["skip_first"]            # protocol v2 (primary)
            main_scores, units = score(ex, ee, centered=True)
            raw_scores, _ = score(px["mean"], pe["mean"], centered=False)   # protocol v1, reference only
            res["retrieval"][ds][lang] = {**main_scores, "n": len(rows), "raw": raw_scores}
            with open(os.path.join(a.out_dir, f"units.{ds}.{lang}.jsonl"), "w", encoding="utf-8") as f:
                for x, y in zip(units["x2en"], units["en2x"]):
                    f.write(json.dumps({"correct": (x + y) / 2.0}) + "\n")
            if ds == "tatoeba":   # v2 embeddings of the primary layer, centred per language and side
                cx, ce = center(ex[primary]), center(ee[primary])
                geo_x.append(cx[:a.viz_n])
                geo_en.append(ce[:a.viz_n])
                if lang in a.viz_langs:
                    viz[f"{lang}__x"] = cx[:a.viz_n].half().numpy()
                    viz[f"{lang}__en"] = ce[:a.viz_n].half().numpy()
            if route:
                div = {int(l): float(np.mean(hjs(rx[l].numpy(), re_[l].numpy()))) for l in sorted(rx)}
                res["routing_divergence"][lang] = {"per_layer": div, "mean": float(np.mean(list(div.values())))}
            logger.info(f"{ds}[{lang}] retrieval {res['retrieval'][ds][lang]['mean']:.2f} "
                        f"(v1 raw {res['retrieval'][ds][lang]['raw']['mean']:.2f})"
                        + (f", routing D_HJS {res['routing_divergence'][lang]['mean']:.4f}" if route else ""))
    if geo_x:   # Wang & Isola (2020) alignment / uniformity of the primary-layer v2 sentence embeddings
        res["geometry"] = alignment_uniformity(torch.cat(geo_x), torch.cat(geo_en), seed=a.seed)
        logger.info(f"geometry: {res['geometry']}")
    if viz:
        np.savez_compressed(os.path.join(a.out_dir, "viz_embeddings.npz"), **viz)
    res["seconds"] = round(time.time() - t0, 1)
    atomic_write_json(os.path.join(a.out_dir, "results.json"), res)
    atomic_write_json(os.path.join(a.out_dir, "DONE.json"), {"ok": True})


if __name__ == "__main__":
    main()
