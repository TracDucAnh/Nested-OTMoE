#!/usr/bin/env python3
"""Nested-OTMoE Stage 0/1 on the real backbone: the anchor mixture under the v2 rule (competence) and the v1 rule
(entropy), with the project's own discover_mixture and the protocol config (configs/protocol/align.yaml).

Probe sentences: FLORES-200 dev from Meta's public tarball (the HF copy is gated), the same 40 languages as the
shared alignment set. The server draws its 200 probe records from the FLORES part of the shared set, so the
records differ but the content type is the same; the v1 mixture must reproduce the server's v1 eligibility.

    python modal_runs/diag_anchors.py --out_dir /vol/diag/anchors
"""

import argparse
import json
import os
import sys
import tarfile
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from otmoe.config import parse_args_with_config  # noqa: E402
from otmoe.methods.nested_otmoe.objective import add_discovery_args, discover_mixture  # noqa: E402
from otmoe.modeling.loading import load_model, load_tokenizer  # noqa: E402
from otmoe.modeling.moe import default_middle_band, get_decoder, get_lm_head, get_router_gates, infer_moe_info  # noqa: E402
from otmoe.utils.dist import setup_distributed  # noqa: E402

LANGS = ["afr_Latn", "arb_Arab", "ben_Beng", "bul_Cyrl", "deu_Latn", "ell_Grek", "eng_Latn", "est_Latn", "eus_Latn",
         "fin_Latn", "fra_Latn", "heb_Hebr", "hin_Deva", "hun_Latn", "ind_Latn", "ita_Latn", "jav_Latn", "jpn_Jpan",
         "kat_Geor", "kaz_Cyrl", "kor_Hang", "mal_Mlym", "mar_Deva", "mya_Mymr", "nld_Latn", "pes_Arab", "por_Latn",
         "rus_Cyrl", "spa_Latn", "swh_Latn", "tam_Taml", "tel_Telu", "tgl_Latn", "tha_Thai", "tur_Latn", "urd_Arab",
         "vie_Latn", "yor_Latn", "zho_Hans", "zsm_Latn"]
URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
SHOW = ["afr_Latn", "deu_Latn", "fra_Latn", "zho_Hans", "jpn_Jpan", "vie_Latn", "hin_Deva", "swh_Latn", "yor_Latn",
        "mya_Mymr", "kat_Geor", "ind_Latn", "rus_Cyrl", "eng_Latn"]


def flores_records(root: str):
    d = os.path.join(root, "flores200_dataset", "dev")
    if not os.path.isdir(d):
        os.makedirs(root, exist_ok=True)
        tgz = os.path.join(root, "flores200.tar.gz")
        urllib.request.urlretrieve(URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(root, filter="data")
    cols = {l: open(os.path.join(d, f"{l}.dev"), encoding="utf-8").read().splitlines() for l in LANGS}
    n = min(len(v) for v in cols.values())
    return [{l: cols[l][i].strip() for l in LANGS} for i in range(n)]


def summarize(mix, P_unit):
    langs = mix.languages
    P, H = np.array(mix.log_ppl), np.array(mix.entropy)
    elig = [l for l, e in zip(langs, mix.eligible) if e]
    out = {"eligible": elig, "not_eligible": [l for l in langs if l not in elig], "eta": mix.eta,
           "no_teacher": [t for t in langs if not mix.significant.get(t)],
           "anchors_per_target": {t: len(mix.significant.get(t, [])) for t in langs},
           "log_ppl_rank": [(langs[i], round(float(P[i]), 3)) for i in np.argsort(P)],
           "entropy_rank": [(langs[i], round(float(H[i]), 4)) for i in np.argsort(-H)],
           "significant": {t: [(x, round(mix.weights[t][x], 3)) for x in mix.significant.get(t, [])] for t in langs}}
    print(f"  ppl unit {P_unit}: eta={mix.eta:.4f}; eligible {len(elig)}/{len(langs)}; "
          f"not eligible: {[l[:3] for l in out['not_eligible']]}")
    print(f"  no teacher: {[l[:3] for l in out['no_teacher']]}")
    print(f"  most competent (log PPL): {[(l[:3], v) for l, v in out['log_ppl_rank'][:10]]}")
    print(f"  least competent: {[(l[:3], v) for l, v in out['log_ppl_rank'][-6:]]}")
    for t in SHOW:
        print(f"    {t[:3]} <- " + ", ".join(f"{x[:3]} {w:.2f}" for x, w in out["significant"][t]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="ibm-granite/granite-3.1-3b-a800m-base")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--data_root", default="/vol/data/flores200")
    p.add_argument("--n_probe", type=int, default=200)
    a = p.parse_args()

    records = flores_records(a.data_root)
    info = setup_distributed("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(a.model, padding_side="right")
    model = load_model(a.model, "bfloat16", device=info.device).eval()
    L = infer_moe_info(model).num_layers
    gates = get_router_gates(model)
    band = [l for l in default_middle_band(L) if l in gates]
    os.makedirs(a.out_dir, exist_ok=True)
    res = {"model": a.model, "ot_layers": band, "n_records": len(records), "n_probe": a.n_probe}
    for rule, extra in (("competence", []), ("entropy", ["--anchor_rule", "entropy", "--ppl_unit", "token",
                                                         "--alpha", "1.0", "--tau_min", "0.0"])):
        parser = argparse.ArgumentParser()
        add_discovery_args(parser)
        parser.add_argument("--seed", type=int, default=42)
        args = parse_args_with_config(parser, ["--config", "configs/protocol/align.yaml", *extra],
                                      ignore_unknown_keys=True)
        print(f"\n=== rule {rule} (anchor_rule={args.anchor_rule}, ppl_unit={args.ppl_unit}, alpha={args.alpha}, "
              f"tau_min={args.tau_min})",
              flush=True)
        _, _, mix = discover_mixture(model, get_decoder(model), get_lm_head(model), tok, gates, band, LANGS, args,
                                     info, a.n_probe, records=records)
        mix.save(os.path.join(a.out_dir, f"mixture_{rule}.json"))
        res[rule] = summarize(mix, args.ppl_unit)
    with open(os.path.join(a.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
