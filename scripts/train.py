#!/usr/bin/env python3
"""Train a LoRA method on the middle band.

    --method sft            English task SFT only (ablation; "English-Task-SFT" row)
    --method midalign       baseline: task step / MidAlign contrastive step, alternating
    --method nested_otmoe   main method: task step / Nested-OTMoE OT step, alternating

Examples (from the repo root):
    python scripts/train.py --config configs/train/nested_otmoe.yaml
    torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/train/midalign.yaml
    python scripts/train.py --config configs/train/nested_otmoe.yaml --tasks none   # pure alignment
    ... --resume_from_checkpoint auto
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from otmoe.config import parse_args_with_config  # noqa: E402
from otmoe.methods import TRAINED_METHODS, add_method_args, build_objective  # noqa: E402
from otmoe.training.trainer import add_trainer_args, train  # noqa: E402


def main(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--method", choices=TRAINED_METHODS)
    pre.add_argument("--config", action="append", default=[])
    known, _ = pre.parse_known_args(argv)
    method = known.method
    if method is None:  # allow `method:` inside the YAML
        import yaml

        for path in known.config:
            with open(path) as f:
                method = (yaml.safe_load(f) or {}).get("method", method)
    if method is None:
        raise SystemExit("--method (or `method:` in a config file) is required")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=TRAINED_METHODS, default=method)
    add_trainer_args(parser)
    add_method_args(parser, method)
    args = parse_args_with_config(parser, argv)
    train(args, build_objective(args.method))


if __name__ == "__main__":
    main()
