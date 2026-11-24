#!/usr/bin/env python3
"""Nested-OTMoE Stage 0 + 1 without training: competence, routing dissimilarity D and anchor mixtures.

Uses: (a) inspect / tune the macro stage (eta, tau0, delta, ...) before training, (b) hypothesis H1 analyses
(D vs. typology / contact), (c) reuse the result in training via --mixture_path.

    python scripts/probe.py --config configs/train/nested_otmoe.yaml --output_dir results/qwen15_moe/probe
    # optionally on a trained model: --adapter checkpoints/.../final

Outputs: mixture.json, dissimilarity.csv, competence.csv, dissimilarity.png (similarity = 1/D heatmap),
         signatures.npz (p_x^l, C^l).
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402

from otmoe.config import parse_args_with_config, save_resolved_config  # noqa: E402
from otmoe.methods.nested_otmoe.objective import add_discovery_args, discover_mixture  # noqa: E402
from otmoe.modeling import (  # noqa: E402
    attach_adapter,
    default_middle_band,
    get_decoder,
    get_lm_head,
    get_router_gates,
    infer_moe_info,
    load_model,
    load_tokenizer,
)
from otmoe.utils.common import get_logger, parse_layers, set_seed  # noqa: E402
from otmoe.utils.dist import setup_distributed  # noqa: E402

logger = get_logger("probe")


def plot_heatmap(langs, D, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim = 1.0 / (np.asarray(D) + 1e-8)
    np.fill_diagonal(sim, np.nan)
    n = len(langs)
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * n), max(5, 0.4 * n)))
    im = ax.imshow(sim, cmap="viridis")
    ax.set_xticks(range(n), langs, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n), langs, fontsize=8)
    if n <= 16:
        for i in range(n):
            for j in range(n):
                if i != j:
                    ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w")
    fig.colorbar(im, ax=ax, label="similarity = 1 / D(a, b)")
    ax.set_title("Routing similarity (middle band, entropic Wasserstein)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen1.5-MoE-A2.7B")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--layers", default=None, help="middle band M (0-indexed), default [L/3, 2L/3)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    add_discovery_args(parser)
    args = parse_args_with_config(parser, argv, ignore_unknown_keys=True)  # training YAMLs work as is

    set_seed(args.seed)
    info = setup_distributed()
    tok = load_tokenizer(args.model_name_or_path)
    model = load_model(args.model_name_or_path, args.dtype, device=info.device)
    if args.adapter:
        model = attach_adapter(model, args.adapter)
    moe = infer_moe_info(model)
    band = parse_layers(args.ot_layers, moe.num_layers) or parse_layers(args.layers, moe.num_layers) \
        or default_middle_band(moe.num_layers)
    gates = get_router_gates(model)
    band = [l for l in band if l in gates]
    logger.info(f"probing {len(args.languages)} languages on M={band}")
    probe, cost, mixture = discover_mixture(model, get_decoder(model), get_lm_head(model), tok, gates, band,
                                            args.languages, args, info, args.probe_samples)

    os.makedirs(args.output_dir, exist_ok=True)
    save_resolved_config(args, os.path.join(args.output_dir, "config.yaml"))
    mixture.save(os.path.join(args.output_dir, "mixture.json"))
    np.savez_compressed(os.path.join(args.output_dir, "signatures.npz"), languages=np.array(probe.languages),
                        layers=np.array(band), signatures=probe.signatures, cost=cost.numpy())
    with open(os.path.join(args.output_dir, "dissimilarity.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + mixture.languages)
        for lang, row in zip(mixture.languages, mixture.D):
            w.writerow([lang] + [f"{v:.6f}" for v in row])
    with open(os.path.join(args.output_dir, "competence.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["language", "entropy", "log_ppl", "competence", "eligible", "n_tokens"])
        for i, lang in enumerate(mixture.languages):
            w.writerow([lang, f"{mixture.entropy[i]:.5f}", f"{mixture.log_ppl[i]:.5f}", f"{mixture.competence[i]:.5f}",
                        int(mixture.eligible[i]), int(probe.n_tokens[i])])
    plot_heatmap(mixture.languages, mixture.D, os.path.join(args.output_dir, "dissimilarity.png"))
    logger.info(f"eta={mixture.eta:.4f}; anchor mixtures:\n{mixture.summary()}")
    logger.info(f"outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
