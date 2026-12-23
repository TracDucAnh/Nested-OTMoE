#!/usr/bin/env python3
"""Stage 1 of the clean protocol: align one backbone with one method on the shared alignment set.

    torchrun --standalone --nproc_per_node=N scripts/align.py --config configs/protocol/align.yaml \
        --method nested_otmoe --model_name_or_path ibm-granite/granite-3.1-3b-a800m-base \
        --align_set data/alignment_set/xtreme40.json --output_dir runs/small/align/nested_otmoe/s42 \
        --push_to_hub --hub_model_id <namespace>/otmoe-granite3b-nested_otmoe-s42

The final adapter is pushed to the Hub (the starting checkpoint of fine-tuning) and recorded in
<output_dir>/DONE.json together with the alignment-set hash.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from otmoe.align import ALIGN_METHODS  # noqa: E402
from otmoe.align.objectives import add_common_align_args, build_align_objective  # noqa: E402
from otmoe.config import parse_args_with_config  # noqa: E402
from otmoe.training.trainer import add_trainer_args, train  # noqa: E402


def ensure_on_hub(args):
    """The trainer never fails a run because of the Hub; here we make sure the FINAL adapter is there (the
    starting checkpoint of fine-tuning). Returns the repo id, or None (downstream then uses the local adapter)."""
    from huggingface_hub import HfApi

    from otmoe.utils.common import load_hf_token

    api = HfApi(token=load_hf_token(args.env_file, args.hf_token))
    final = os.path.join(args.output_dir, "final")
    for attempt in range(3):
        try:
            api.create_repo(args.hub_model_id, private=args.hub_private, exist_ok=True)
            api.upload_folder(folder_path=final, repo_id=args.hub_model_id, path_in_repo=".",
                              commit_message="final aligned adapter")
            if api.file_exists(args.hub_model_id, "adapter_config.json"):
                return args.hub_model_id
        except Exception as e:  # noqa: BLE001
            print(f"[align] Hub upload attempt {attempt + 1} failed: {e}", flush=True)
    print(f"[align] WARNING: {args.hub_model_id} not available; downstream stages will use {final}", flush=True)
    return None


def main(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--method", choices=ALIGN_METHODS, required=True)
    method = pre.parse_known_args(argv)[0].method

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=ALIGN_METHODS, required=True)
    add_trainer_args(parser)
    if method.startswith("nested_otmoe"):
        from otmoe.methods.nested_otmoe import add_nested_otmoe_args

        add_nested_otmoe_args(parser)
    add_common_align_args(parser)
    args = parse_args_with_config(parser, argv, ignore_unknown_keys=True)
    args.tasks = "none"  # alignment only: no task data in this stage
    if method == "nested_otmoe_en" and not args.fixed_anchors:
        args.fixed_anchors = ["eng_Latn"]

    train(args, build_align_objective(method))

    if int(os.environ.get("RANK", "0")) == 0:
        hub = ensure_on_hub(args) if args.push_to_hub and args.hub_model_id else None
        with open(os.path.join(os.path.splitext(args.align_set)[0] + ".manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        done = {"method": method, "model": args.model_name_or_path, "seed": args.seed,
                "adapter_local": os.path.join(args.output_dir, "final"),
                "adapter_hub": hub,
                "alignment_set_sha256_16": manifest["sha256_16"]}
        with open(os.path.join(args.output_dir, "DONE.json"), "w", encoding="utf-8") as f:
            json.dump(done, f, indent=2)


if __name__ == "__main__":
    main()
