"""Evaluate one model configuration on several benchmarks.

    Vanilla          --model X
    Router Steering  --model X --steering soft ...
    trained methods  --model X --adapter <checkpoint dir | hub repo>      (prompt style defaults to "sft")

Layout of <output_dir>:
    run.json                        model / adapter / steering / prompt style of this run
    <bench>/<lang>.json             metrics of one language (resume unit: present + same signature -> skipped)
    <bench>/<lang>.predictions.jsonl
    <bench>/summary.json            per-language metrics + macro overall
"""

import argparse
import json
import os
from typing import Dict

import torch

from otmoe.evaluation.benchmarks import BENCHMARKS, EvalConfig
from otmoe.methods.router_steering import (
    MoERouterController,
    add_steering_args,
    load_or_compute_delta,
    steering_signature,
)
from otmoe.modeling import attach_adapter, load_model, load_tokenizer
from otmoe.utils.common import atomic_write_json, get_logger, set_seed

logger = get_logger(__name__)


def add_eval_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("model")
    g.add_argument("--model_name_or_path", default="Qwen/Qwen1.5-MoE-A2.7B")
    g.add_argument("--adapter", default=None, help="LoRA adapter (local dir or Hub repo id) of a trained method")
    g.add_argument("--adapter_revision", default=None)
    g.add_argument("--merge_adapter", action="store_true")
    g.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    g.add_argument("--env_file", default=".env")
    g.add_argument("--hf_token", default=None)
    g.add_argument("--run_name", default=None, help="label of this run in collected result tables")

    g = parser.add_argument_group("evaluation")
    g.add_argument("--benchmarks", nargs="+", default=["xnli", "xquad", "mmmlu"], choices=sorted(BENCHMARKS))
    g.add_argument("--output_dir", required=True)
    g.add_argument("--prompt_style", default="auto", choices=["auto", "base", "sft"],
                   help="auto: 'sft' when an adapter is given, else 'base'")
    g.add_argument("--use_chat_template", action="store_true", help="wrap prompts in the chat template (instruct models)")
    g.add_argument("--languages", nargs="+", default=None, help="restrict every benchmark to these languages/pairs")
    for name, bench in BENCHMARKS.items():
        g.add_argument(f"--{name}_root", default=bench.default_root)
    g.add_argument("--batch_size", type=int, default=8, help="log-likelihood scoring (prompts per batch)")
    g.add_argument("--gen_batch_size", type=int, default=16, help="generation batch size")
    g.add_argument("--min_batch_size", type=int, default=1)
    g.add_argument("--max_new_tokens", type=int, default=32)
    g.add_argument("--max_examples", type=int, default=None, help="debug: cap examples per language")
    g.add_argument("--mmlu_english_path", default="data/english_task/mmlu/test.json",
                   help="English MMLU (MMMLU has no English split) for Router Steering identification")
    g.add_argument("--comet_model", default=None, help="e.g. Unbabel/wmt22-comet-da (needs unbabel-comet)")
    g.add_argument("--bleu_tokenize", default="flores200", help="sacrebleu tokenizer for MT BLEU (flores200 = spBLEU)")
    g.add_argument("--overwrite", action="store_true")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--num_shards", type=int, default=1,
                   help="data-parallel evaluation: run one process per GPU with --shard_id 0..N-1, then once more "
                        "without sharding to write the summaries (nothing is recomputed)")
    g.add_argument("--shard_id", type=int, default=0)
    add_steering_args(parser)


# rough relative cost of one language per benchmark, used to balance shards
_LANG_COST = {"xnli": 1.0, "xquad": 1.5, "mmmlu": 4.0, "mt": 3.0}


def assign_shard(work, num_shards: int, shard_id: int):
    """Longest-processing-time-first assignment of (benchmark, language) units; deterministic on every process."""
    loads = [0.0] * num_shards
    mine = set()
    for i, (bench, lang) in enumerate(sorted(work, key=lambda w: (-_LANG_COST.get(w[0], 1.0), w[0], w[1]))):
        target = min(range(num_shards), key=lambda j: (loads[j], j))
        loads[target] += _LANG_COST.get(bench, 1.0)
        if target == shard_id:
            mine.add((bench, lang))
    return mine


def _signature(args, prompt_style: str) -> Dict:
    return {"model": args.model_name_or_path, "adapter": args.adapter, "adapter_revision": args.adapter_revision,
            "prompt_style": prompt_style, "chat_template": args.use_chat_template,
            "steering": steering_signature(args), "max_examples": args.max_examples}


def run_evaluation(args: argparse.Namespace) -> Dict:
    set_seed(args.seed)
    prompt_style = args.prompt_style if args.prompt_style != "auto" else ("sft" if args.adapter else "base")
    sig = _signature(args, prompt_style)
    os.makedirs(args.output_dir, exist_ok=True)
    run_path = os.path.join(args.output_dir, "run.json")
    if os.path.exists(run_path) and not args.overwrite:
        with open(run_path) as f:
            old = json.load(f).get("signature")
        if old is not None and old != sig:
            raise RuntimeError(f"{args.output_dir} holds results of a different configuration "
                               f"({old} vs {sig}); use another --output_dir or --overwrite")

    def todo(bench_name):
        bench = BENCHMARKS[bench_name]
        root = getattr(args, f"{bench_name}_root")
        langs = bench.languages(root)
        if args.languages:
            langs = [l for l in langs if l in args.languages]
        return [l for l in langs if args.overwrite or not os.path.exists(
            os.path.join(args.output_dir, bench_name, f"{l}.json"))], langs

    pending = {b: todo(b) for b in args.benchmarks}
    sharded = args.num_shards > 1
    if sharded:
        if not 0 <= args.shard_id < args.num_shards:
            raise ValueError(f"--shard_id must be in [0, {args.num_shards})")
        mine = assign_shard([(b, l) for b, (rem, _) in pending.items() for l in rem], args.num_shards, args.shard_id)
        pending = {b: ([l for l in rem if (b, l) in mine], langs) for b, (rem, langs) in pending.items()}
        logger.info(f"shard {args.shard_id}/{args.num_shards}: {sorted(mine)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = tok = controller = None
    steering_cfg: Dict = {}
    if any(p[0] for p in pending.values()):
        tok = load_tokenizer(args.model_name_or_path)
        model = load_model(args.model_name_or_path, args.dtype, device=None if device.type == "cuda" else device,
                           device_map="auto" if device.type == "cuda" else None)
        if args.adapter:
            model = attach_adapter(model, args.adapter, args.adapter_revision, args.merge_adapter, args.env_file,
                                   args.hf_token)
        model.eval()
        if args.steering != "none":
            controller = MoERouterController(model)

    cfg = EvalConfig(prompt_style=prompt_style, device=device, batch_size=args.batch_size,
                     gen_batch_size=args.gen_batch_size, min_batch_size=args.min_batch_size,
                     max_new_tokens=args.max_new_tokens, max_examples=args.max_examples,
                     use_chat_template=args.use_chat_template, seed=args.seed, n_identify=args.steer_id_samples,
                     mmlu_english_path=args.mmlu_english_path, comet_model=args.comet_model,
                     bleu_tokenize=args.bleu_tokenize)
    delta_dir = args.steer_delta_dir or os.path.join(args.output_dir, "steering")

    mix_delta = None
    if controller is not None and args.steer_identify == "mix":
        def mix_texts():  # balanced: same number of English prompts per benchmark
            per = {b: BENCHMARKS[b].english_prompts(cfg, getattr(args, f"{b}_root"))
                   for b in args.benchmarks if b != "mt"}
            n = min(len(v) for v in per.values())
            return [t for v in per.values() for t in v[:n]]

        mix_delta = load_or_compute_delta(controller, tok, args, "mix", mix_texts, device, delta_dir,
                                          args.model_name_or_path)

    summary_all = {}
    for bench_name in args.benchmarks:
        bench = BENCHMARKS[bench_name]
        root = getattr(args, f"{bench_name}_root")
        remaining, langs = pending[bench_name]
        out_dir = os.path.join(args.output_dir, bench_name)
        os.makedirs(out_dir, exist_ok=True)

        if remaining and controller is not None:
            if bench_name == "mt" and mix_delta is None:
                raise ValueError("Router Steering on MT needs --steer_identify mix")
            delta = mix_delta if mix_delta is not None else load_or_compute_delta(
                controller, tok, args, bench_name, lambda: bench.english_prompts(cfg, root), device, delta_dir,
                args.model_name_or_path)
            controller.mode = "off"
            steering_cfg[bench_name] = controller.configure(delta, args)
            atomic_write_json(os.path.join(out_dir, "steering_config.json"), steering_cfg[bench_name])

        for lang in remaining:
            records = bench.load(root, lang)
            metrics, rows = bench.evaluate(model, tok, records, lang, cfg)
            logger.info(f"{bench_name}[{lang}] " + ", ".join(f"{k}={v:.2f}" for k, v in metrics.items()
                                                            if isinstance(v, float)))
            with open(os.path.join(out_dir, f"{lang}.predictions.jsonl"), "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            atomic_write_json(os.path.join(out_dir, f"{lang}.json"), metrics)

        if sharded:  # summaries are written by the final unsharded pass
            continue
        steer_path = os.path.join(out_dir, "steering_config.json")
        if bench_name not in steering_cfg and os.path.exists(steer_path):
            with open(steer_path) as f:
                steering_cfg[bench_name] = json.load(f)
        per_lang = {}
        for lang in langs:
            path = os.path.join(out_dir, f"{lang}.json")
            if os.path.exists(path):
                with open(path) as f:
                    per_lang[lang] = json.load(f)
        summary = {"per_language": per_lang, "overall": bench.overall(per_lang) if per_lang else {},
                   "prompt_style": prompt_style}
        atomic_write_json(os.path.join(out_dir, "summary.json"), summary)
        summary_all[bench_name] = summary["overall"]
        logger.info(f"{bench_name} overall: {summary['overall']}")

    if controller is not None:
        logger.info(f"steered router calls: {controller.steer_calls}")
    if sharded:
        logger.info(f"shard {args.shard_id} done")
        return {}
    atomic_write_json(run_path, {"signature": sig, "run_name": args.run_name or os.path.basename(
        os.path.normpath(args.output_dir)), "steering_config": steering_cfg or {"steering": "none"}, "overall": summary_all})
    return summary_all
