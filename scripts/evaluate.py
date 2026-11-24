#!/usr/bin/env python3
"""Evaluate Vanilla / Router Steering / any trained adapter on XNLI, XQuAD, MMMLU (and MT).

    # Vanilla (base prompts)
    python scripts/evaluate.py --config configs/eval/qwen15_moe.yaml --output_dir results/qwen15_moe/vanilla
    # Router Steering (baseline)
    python scripts/evaluate.py --config configs/eval/qwen15_moe.yaml --config configs/eval/router_steering.yaml \
        --output_dir results/qwen15_moe/router_steering
    # Trained methods (sft prompts by default)
    python scripts/evaluate.py --config configs/eval/qwen15_moe.yaml --adapter checkpoints/qwen15_moe/nested_otmoe/final \
        --output_dir results/qwen15_moe/nested_otmoe

Then: python scripts/collect_results.py results/qwen15_moe
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from otmoe.config import parse_args_with_config  # noqa: E402
from otmoe.evaluation.runner import add_eval_args, run_evaluation  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_eval_args(parser)
    run_evaluation(parse_args_with_config(parser, argv))


if __name__ == "__main__":
    main()
