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


# Version of the Stage-2 retrieval measurement (otmoe.represent). Finished represent jobs written under another
# version are re-run by scripts/run_plan.py (they are not comparable: v1 = plain mean pooling + raw cosine).
REPRESENT_PROTOCOL = "v2-skipfirst-center"
# Token classification (UD-POS, PAN-X) of Stage 3: the word label sits on its last sub-word piece (v1: first piece,
# which under causal attention has not seen the rest of the word). run_plan.py re-runs tagging jobs of another one.
TOKCLS_PROTOCOL = "v2-lastpiece"

# The shared alignment budget. A run trained (or partly trained) with other values is not comparable, and must not
# be resumed under the current values either: its LR schedule and micro-batches were those of the old budget.
BUDGET_KEYS = ("num_train_epochs", "max_steps", "learning_rate", "warmup_ratio", "align_batch_size",
               "align_micro_batch_size", "align_max_length", "lb_loss_coef", "lambda_lb", "align_set", "seed")


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)), abs(float(b)))
    return a == b


# Settings that define WHAT a method trains (beyond the shared budget). A run of that method made under other values is
# another method version: run_plan.py re-runs it (and everything built on its adapter) and the trainer refuses to
# resume it. key -> value assumed when an older config.yaml lacks the key (None: compare only when present).
METHOD_KEYS = {
    # a missing tau_min marks every run from before the current method (v1 anchor rule / token cost): re-run
    # a missing micro_eps_scale / micro_skip_first marks the runs whose token plan was ~ uniform (absolute eps = 0.1,
    # sink token included, 2026-12-25): re-run
    "nested_otmoe": {"ppl_unit": None, "beta": None, "eta_quantile": None, "tau0": None, "tau_min": 0.0,
                     "delta": None, "max_anchors": None, "probe_samples": None, "micro_eps": None,
                     "micro_eps_scale": "absolute", "micro_iters": None, "micro_skip_first": False},
    # a missing afp_pooling marks the runs of the first reproduction (mean pooling, one CIF direction): re-run
    "afp": {"afp_pooling": "mean", "afp_change_prob": 0.0},
    # a missing hidden_ot_lambda_reg marks the runs of the first, unfaithful reproduction (no LM term, one layer,
    # English side not frozen in the OT, detached plan; Dec 2026): re-run
    "hidden_ot": {"hidden_ot_lm": 0.0, "hidden_ot_lambda_ot": 1.0, "hidden_ot_lambda_reg": 0.0, "hidden_ot_eps": None,
                  "hidden_ot_iters": None, "hidden_ot_mean_layer": None,
                  # missing: sentences without the released BOS + text + EOS encoding (before 26/12/2026): re-run
                  "hidden_ot_bos_eos": False},
}


def budget_diff(used: dict, wanted: dict) -> dict:
    """{key: (used, wanted)} over BUDGET_KEYS present in both, plus the METHOD_KEYS of the method."""
    diff = {k: (used[k], wanted[k]) for k in BUDGET_KEYS if k in used and k in wanted and not _same(used[k], wanted[k])}
    method = wanted.get("method") or used.get("method")
    for k, missing in METHOD_KEYS.get(method, {}).items():
        u = used.get(k, missing)
        if u is not None and k in wanted and not _same(u, wanted[k]):
            diff[k] = (u, wanted[k])
    return diff


def save_resolved_config(args: argparse.Namespace, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = {k: v for k, v in vars(args).items() if k != "config"}
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=True, allow_unicode=True)
