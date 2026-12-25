#!/usr/bin/env python3
"""Diagnose the Stage-2 retrieval measurement (why mean-pooled cosine retrieval is near-degenerate).

Encodes Tatoeba pairs exactly like scripts/eval_represent.py (load_backbone + right padding, no special tokens,
mean pooling over non-padding tokens) and scores several measurement variants on the SAME embeddings:

    raw            current protocol: cosine NN on the mean-pooled hidden state
    center         each side minus its own mean vector (per language and side)
    skip1          mean pooling without the first token (attention-sink / massive-activation position)
    skip1+center   both
    zscore         center + divide every dimension by its std (per language and side)

plus anisotropy statistics: mean cosine of random sentence pairs, share of the pooled vector's squared norm in its
5 largest dimensions, norm of token 0 vs the other tokens. The `raw` numbers must reproduce results.json of the
run (cross-check that the measurement is reproduced faithfully).

    python modal_runs/diag_represent.py --out diag.json [--adapter <hub repo>] [--n 1000]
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
from otmoe.modeling.moe import get_decoder  # noqa: E402
from otmoe.xtreme.languages import TATOEBA_TO_ISO  # noqa: E402

LANGS = ["af", "ar", "bg", "bn", "de", "el", "es", "et", "eu", "fa", "fi", "fr", "he", "hi", "hu", "id", "it", "ja",
         "jv", "ka", "kk", "ko", "ml", "mr", "nl", "pt", "ru", "sw", "ta", "te", "th", "tl", "tr", "ur", "vi", "zh"]
VARIANTS = ["raw", "center", "skip1", "skip1+center", "zscore"]


@torch.no_grad()
def encode_two(lm, tok, texts, device, bs=32, max_length=128):
    """-> (mean [L+1,N,H], skip1 [L+1,N,H]) float32 cpu, token-0 / other-token norms at every layer."""
    dec = get_decoder(lm)
    tok.padding_side = "right"
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    mean, skip, n0, nr = {}, {}, [], []
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_length, add_special_tokens=False).to(device)
        m = enc["attention_mask"].float()
        out = dec(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True,
                  use_cache=False)
        hs = torch.stack([h.float() for h in out.hidden_states])                          # [L+1, B, T, H]
        w = (m / m.sum(1, keepdim=True).clamp_min(1)).unsqueeze(-1)
        m1 = m.clone()
        m1[:, 0] = 0
        m1[m.sum(1) <= 1, 0] = 1                                                          # 1-token text: keep it
        w1 = (m1 / m1.sum(1, keepdim=True).clamp_min(1)).unsqueeze(-1)
        pm, ps = (hs * w).sum(2).cpu(), (hs * w1).sum(2).cpu()                            # [L+1, B, H]
        norms = hs.norm(dim=-1)                                                           # [L+1, B, T]
        n0.append(norms[:, :, 0].cpu())
        rest = (norms[:, :, 1:] * m[None, :, 1:]).sum(-1) / m[None, :, 1:].sum(-1).clamp_min(1)
        nr.append(rest.cpu())
        for j, i in enumerate(idx):
            mean[i], skip[i] = pm[:, j], ps[:, j]
    N = len(texts)
    return (torch.stack([mean[i] for i in range(N)], 1), torch.stack([skip[i] for i in range(N)], 1),
            torch.cat(n0, 1).median(1).values, torch.cat(nr, 1).median(1).values)


def acc(x, y):
    x = torch.nn.functional.normalize(x, dim=-1)
    y = torch.nn.functional.normalize(y, dim=-1)
    s = x @ y.T
    g = torch.arange(len(s))
    return 100.0 * (s.argmax(1) == g).float().mean().item(), 100.0 * (s.argmax(0) == g).float().mean().item()


def variants(xm, xs, em, es):
    c = lambda a: a - a.mean(0, keepdim=True)  # noqa: E731
    z = lambda a: c(a) / a.std(0, keepdim=True).clamp_min(1e-6)  # noqa: E731
    return {"raw": acc(xm, em), "center": acc(c(xm), c(em)), "skip1": acc(xs, es),
            "skip1+center": acc(c(xs), c(es)), "zscore": acc(z(xm), z(em))}


def mean_cos(a, n=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = a[torch.randperm(len(a), generator=g)[:n]]
    a = torch.nn.functional.normalize(a, dim=-1)
    s = a @ a.T
    return ((s.sum() - s.diag().sum()) / (len(s) * (len(s) - 1))).item()


def top_share(a, k=5):
    e = a.pow(2).mean(0)
    return (e.topk(k).values.sum() / e.sum()).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="ibm-granite/granite-3.1-3b-a800m-base")
    p.add_argument("--adapter", default=None)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--langs", default=",".join(LANGS))
    p.add_argument("--layers", default="", help="comma list; default every layer")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from datasets import load_dataset

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(a.model)
    lm = load_backbone(a.model, a.adapter, "bfloat16", device=dev).eval()
    L = infer_moe_info(lm).num_layers
    prim = L // 2
    iso2tat = {v: k for k, v in TATOEBA_TO_ISO.items()}
    res = {"model": a.model, "adapter": a.adapter, "primary_layer": prim, "langs": {}}
    pooled_all = []
    for lang in a.langs.split(","):
        ds = load_dataset("google/xtreme", f"tatoeba.{iso2tat[lang]}", split="validation")
        rows = list(ds)[:a.n]
        src = [r["source_sentence"].strip() for r in rows]
        tgt = [r["target_sentence"].strip() for r in rows]
        xm, xs, x0, xr = encode_two(lm, tok, src, dev)
        em, es, e0, er = encode_two(lm, tok, tgt, dev)
        layers = [int(v) for v in a.layers.split(",")] if a.layers else list(range(xm.shape[0]))
        per = {l: variants(xm[l], xs[l], em[l], es[l]) for l in layers}
        res["langs"][lang] = {
            "per_layer": {str(l): {k: [round(u, 2), round(v, 2)] for k, (u, v) in d.items()} for l, d in per.items()},
            "tok0_norm": round(float((x0[prim] + e0[prim]) / 2), 2), "other_norm": round(float((xr[prim] + er[prim]) / 2), 2),
            "mean_cos_raw": round(mean_cos(torch.cat([xm[prim], em[prim]])), 5),
            "mean_cos_skip1": round(mean_cos(torch.cat([xs[prim], es[prim]])), 5),
            "top5_share_raw": round(top_share(torch.cat([xm[prim], em[prim]])), 4),
            "top5_share_skip1": round(top_share(torch.cat([xs[prim], es[prim]])), 4)}
        r = res["langs"][lang]
        print(f"{lang}: L{prim} " + " ".join(f"{k}={np.mean(r['per_layer'][str(prim)][k]):.1f}" for k in VARIANTS)
              + f" | cos raw {r['mean_cos_raw']:.4f} skip1 {r['mean_cos_skip1']:.4f} | top5 {r['top5_share_raw']:.2f}"
              f" | |h0| {r['tok0_norm']:.0f} vs {r['other_norm']:.0f}", flush=True)
        pooled_all.append(lang)
    # summary: mean over languages per layer and variant (avg of both directions)
    langs = list(res["langs"])
    lay = list(res["langs"][langs[0]]["per_layer"])
    summ = {}
    for k in VARIANTS:
        curve = {l: float(np.mean([np.mean(res["langs"][g]["per_layer"][l][k]) for g in langs])) for l in lay}
        x2en = float(np.mean([res["langs"][g]["per_layer"][str(prim)][k][0] for g in langs]))
        en2x = float(np.mean([res["langs"][g]["per_layer"][str(prim)][k][1] for g in langs]))
        best = max(curve, key=curve.get)
        summ[k] = {"primary": round(curve[str(prim)], 2), "x2en": round(x2en, 2), "en2x": round(en2x, 2),
                   "best_layer": int(best), "best": round(curve[best], 2),
                   "curve": [round(curve[l], 2) for l in lay]}
    res["summary"] = summ
    for s in ("mean_cos_raw", "mean_cos_skip1", "top5_share_raw", "top5_share_skip1", "tok0_norm", "other_norm"):
        res["summary"][s] = round(float(np.mean([res["langs"][g][s] for g in langs])), 5)
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("\n=== mean over", len(langs), "languages (Tatoeba, avg of x2en/en2x)")
    for k in VARIANTS:
        s = summ[k]
        print(f"  {k:13s} L{prim}={s['primary']:5.1f} (x2en {s['x2en']:5.1f}, en2x {s['en2x']:5.1f})  "
              f"best L{s['best_layer']}={s['best']:5.1f}")
    for s in ("mean_cos_raw", "mean_cos_skip1", "top5_share_raw", "top5_share_skip1", "tok0_norm", "other_norm"):
        print(f"  {s:17s} {res['summary'][s]}")
    print(f"done in {res['seconds']} s -> {a.out}")


if __name__ == "__main__":
    main()
