#!/usr/bin/env python3
"""Tokenizer check for the Nested-OTMoE probe (Stage 0) on every backbone of the ladder: tokenizers only, no model.

For each backbone and FLORES-200 dev language: tokens per sentence (mean, p95, max), the share of sentences longer
than --max_length (the probe truncates them, so their NLL is under-counted while the English denominator is not),
and the token ratio to English (the per-token bias that the `parallel` unit removes).

    python modal_runs/diag_tokens.py --out /vol/diag/tokens.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from diag_anchors import LANGS, flores_records  # noqa: E402

BACKBONES = ["ibm-granite/granite-3.1-3b-a800m-base", "ATH-MaaS/Marco-Nano-Base", "Qwen/Qwen1.5-MoE-A2.7B"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--data_root", default="/vol/data/flores200")
    p.add_argument("--max_length", type=int, default=256)
    a = p.parse_args()
    recs = flores_records(a.data_root)
    out = {"max_length": a.max_length, "n_sentences": len(recs), "backbones": {}}
    for name in BACKBONES:
        try:
            tok = AutoTokenizer.from_pretrained(name)
        except Exception as e:  # gated or missing: report, keep going
            out["backbones"][name] = {"error": repr(e)[:300]}
            print(f"{name}: {e!r}"[:300])
            continue
        n = {l: np.array([len(tok(r[l])["input_ids"]) for r in recs]) for l in LANGS}
        en = n["eng_Latn"].mean()
        rows = {l: {"mean": round(float(v.mean()), 1), "p95": int(np.percentile(v, 95)), "max": int(v.max()),
                    "trunc_frac": round(float((v > a.max_length).mean()), 4),
                    "ratio_to_en": round(float(v.mean() / en), 2)} for l, v in n.items()}
        out["backbones"][name] = {"vocab": len(tok), "langs": rows}
        worst = sorted(rows.items(), key=lambda kv: -kv[1]["ratio_to_en"])[:8]
        print(f"\n{name} (vocab {len(tok)}): English {en:.1f} tok/sentence")
        for l, r in worst:
            print(f"  {l}: x{r['ratio_to_en']}  mean {r['mean']}  p95 {r['p95']}  max {r['max']}  "
                  f">{a.max_length}: {100 * r['trunc_frac']:.1f}%")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
