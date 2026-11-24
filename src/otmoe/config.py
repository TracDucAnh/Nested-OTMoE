"""YAML config files as argparse defaults.

Every entry point accepts `--config a.yaml [--config b.yaml ...]`. Keys are argparse `dest` names
(flat, no nesting); `base: other.yaml` inherits another file. Later files override earlier ones, explicit
CLI flags override every file:

    python scripts/train.py --config configs/train/nested_otmoe.yaml --ot_lambda 0.5

The fully resolved arguments are written next to the outputs (`save_resolved_config`) so every run
can be reproduced with `--config <output_dir>/config.yaml`.
"""

import argparse
import os
from typing import List, Optional

import yaml


def _load_yaml(path: str) -> dict:
    """Load a config, resolving `base: other.yaml` (or a list) relative to the file; the file's own keys win."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    bases = data.pop("base", None) or []
    merged = {}
    for b in [bases] if isinstance(bases, str) else bases:
        merged.update(_load_yaml(os.path.join(os.path.dirname(os.path.abspath(path)), b)))
    merged.update(data)
    return merged


def parse_args_with_config(parser: argparse.ArgumentParser, argv: Optional[List[str]] = None,
                           ignore_unknown_keys: bool = False) -> argparse.Namespace:
    """`ignore_unknown_keys`: silently skip YAML keys this parser does not define (e.g. reuse a training
    config for a probing script); otherwise an unknown key is an error (catches typos)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", action="append", default=[])
    known, _ = pre.parse_known_args(argv)

    valid = {a.dest for a in parser._actions}
    defaults = {}
    for path in known.config:
        for key, value in _load_yaml(path).items():
            if key not in valid:
                if ignore_unknown_keys:
                    continue
                raise ValueError(f"{path}: unknown key '{key}' (not an argument of {parser.prog})")
            defaults[key] = value
    parser.set_defaults(**defaults)
    parser.add_argument("--config", action="append", default=[], help="YAML file(s) with argument defaults")
    args = parser.parse_args(argv)
    args.config = known.config
    return args


def save_resolved_config(args: argparse.Namespace, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = {k: v for k, v in vars(args).items() if k != "config"}
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=True, allow_unicode=True)
