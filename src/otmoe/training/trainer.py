"""Generic LoRA trainer for every trained method.

Schedule (per epoch):
    task step only              (objective is None)          -> English-Task-SFT
    task / align alternating    (tasks + objective)          -> MidAlign, Nested-OTMoE (default)
    align step only             (no tasks, objective)        -> pure continual alignment

With alternation, even steps are task steps and odd steps are align steps; the LR scheduler advances once
per (task, align) pair, so the task-step sequence (data order AND learning rates) is exactly the one of
the SFT-only run with the same seed / world size / batch size. One AdamW is shared by both step types.
Gradients are all-reduced by hand: SUM for task steps (loss already normalized by global label tokens),
MEAN for align steps.
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import time
from typing import Dict, Optional

import numpy as np
import torch
import yaml

from otmoe.config import save_resolved_config
from otmoe.data.sampler import TokenBudgetBatchSampler
from otmoe.data.tasks import DATA_FORMAT_VERSION, build_task_mixture, parse_tasks
from otmoe.modeling import (
    default_middle_band,
    get_decoder,
    get_lm_head,
    get_router_gates,
    infer_moe_info,
    load_model,
    load_tokenizer,
)
from otmoe.modeling.lora import add_lora_args, attach_lora
from otmoe.training.objective import AlignObjective, TrainContext
from otmoe.training.task_step import TaskStepRunner
from otmoe.utils.common import file_signature, format_layers, get_logger, load_hf_token, parse_layers, set_seed
from otmoe.utils import dist as du

logger = get_logger(__name__)


def add_trainer_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("model / output")
    g.add_argument("--model_name_or_path", default="Qwen/Qwen1.5-MoE-A2.7B")
    g.add_argument("--output_dir", default="checkpoints/run")
    g.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    g.add_argument("--attn_implementation", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    g.add_argument("--device", default=None, help="single-process runs only (default: cuda if available)")
    g.add_argument("--seed", type=int, default=42)

    g = parser.add_argument_group("English task step")
    g.add_argument("--tasks", default="snli,squad,mmlu", help="comma list, or 'none' for no task step")
    g.add_argument("--snli_file", default="data/english_task/snli/train.json")
    g.add_argument("--squad_file", default="data/english_task/squad/train.json")
    g.add_argument("--mmlu_file", default="data/english_task/mmlu/auxiliary_train.json")
    g.add_argument("--max_samples_per_task", type=int, default=None, help="debug: cap examples per task")
    g.add_argument("--task_max_length", type=int, default=512)
    g.add_argument("--batch_size", type=int, default=8, help="task examples per rank per step")
    g.add_argument("--max_tokens_per_batch", type=int, default=0, help=">0: token-budget batching instead")
    g.add_argument("--max_batch_size", type=int, default=512)
    g.add_argument("--min_batch_size", type=int, default=1)
    g.add_argument("--pool_size", type=int, default=20000)
    g.add_argument("--lb_loss_coef", type=float, default=0.01, help="-1: use config.router_aux_loss_coef")

    g = parser.add_argument_group("optimization")
    g.add_argument("--num_train_epochs", type=int, default=3)
    g.add_argument("--learning_rate", type=float, default=2e-4)
    g.add_argument("--weight_decay", type=float, default=0.0)
    g.add_argument("--warmup_ratio", type=float, default=0.03)
    g.add_argument("--gradient_clip_norm", type=float, default=1.0)

    add_lora_args(parser)

    g = parser.add_argument_group("checkpointing / logging")
    g.add_argument("--save_steps", type=int, default=200)
    g.add_argument("--gradient_checkpointing", action="store_true",
                   help="always use (exact) activation checkpointing; otherwise the memory probe turns it on if needed")
    g.add_argument("--no_memory_probe", action="store_true",
                   help="skip the worst-case micro-batch probe before training (utils/memory.py)")
    g.add_argument("--resume_from_checkpoint", default=None, help="'auto' or a checkpoint dir")
    g.add_argument("--log_every", type=int, default=10)
    g.add_argument("--cache_dir", default=None, help="data caches (default <output_dir>/cache)")
    g.add_argument("--no_cache", action="store_true")
    g.add_argument("--nccl_timeout_minutes", type=int, default=30)
    g.add_argument("--push_to_hub", action="store_true", default=False)
    g.add_argument("--hub_model_id", default=None)
    g.add_argument("--hub_private", action="store_true")
    g.add_argument("--env_file", default=".env")
    g.add_argument("--hf_token", default=None)


# ---------------------------------------------------------------------------------- checkpointing
def refuse_resume_with_other_budget(args) -> None:
    """Resuming checkpoints trained under another budget (e.g. 5 epochs -> now 3) would mix two LR schedules and
    micro-batch sizes in one run. Refuse; archive or delete the old output dir instead."""
    from otmoe.config import budget_diff

    path = os.path.join(args.output_dir, "config.yaml")
    if not os.path.exists(path) or not find_resume_checkpoint(args.output_dir, args.resume_from_checkpoint):
        return
    with open(path, encoding="utf-8") as f:
        used = yaml.safe_load(f) or {}
    diff = budget_diff(used, vars(args))
    if diff:
        raise RuntimeError(f"{args.output_dir} holds checkpoints trained with another budget "
                           f"({', '.join(f'{k} {u} != {w}' for k, (u, w) in sorted(diff.items()))}); resuming would "
                           "mix two runs. Delete it (run_plan.py --purge_stale) and train again.")


def find_resume_checkpoint(output_dir: str, resume: Optional[str]) -> Optional[str]:
    if not resume:
        return None
    if resume != "auto":
        return resume if os.path.isdir(resume) else None
    pointer = os.path.join(output_dir, "latest_checkpoint.txt")
    if os.path.exists(pointer):
        with open(pointer) as f:
            path = f.read().strip()
        if os.path.isdir(path):
            return path
    cands = sorted(glob.glob(os.path.join(output_dir, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[-1]))
    return cands[-1] if cands else None


def save_checkpoint(output_dir, model, optimizer, scheduler, state: Dict, prev_dir: Optional[str]) -> str:
    ckpt = os.path.join(output_dir, f"checkpoint-{state['global_step']}")
    os.makedirs(ckpt, exist_ok=True)
    model.save_pretrained(ckpt)  # adapter only
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), **state},
               os.path.join(ckpt, "trainer_state.pt"))
    with open(os.path.join(output_dir, "latest_checkpoint.txt"), "w") as f:
        f.write(ckpt)
    if prev_dir and prev_dir != ckpt and os.path.isdir(prev_dir):
        shutil.rmtree(prev_dir, ignore_errors=True)  # keep only the latest checkpoint
    return ckpt


def push_to_hub(ckpt_dir: str, output_dir: str, repo_id: str, private: bool, token: Optional[str]) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=ckpt_dir, repo_id=repo_id, path_in_repo=".",
                      commit_message=f"checkpoint {os.path.basename(ckpt_dir)}",
                      ignore_patterns=["trainer_state.pt"])
    for extra in ("diagnostics", "config.yaml", "mixture"):
        path = os.path.join(output_dir, extra)
        if os.path.isdir(path):
            api.upload_folder(folder_path=path, repo_id=repo_id, path_in_repo=extra)
        elif os.path.isfile(path):
            api.upload_file(path_or_fileobj=path, path_in_repo=extra, repo_id=repo_id)


def clear_hub_repo(repo_id: str, token: Optional[str]) -> int:
    """A FRESH run (nothing to resume) erases whatever an earlier run pushed to its repo (clean-experiment rule: an
    old run is never kept): the repo is deleted with its history and created again empty by the first push.
    Returns the number of files the old repo held (0 when it did not exist)."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if not api.repo_exists(repo_id):
        return 0
    n = len([f for f in api.list_repo_files(repo_id) if f != ".gitattributes"])
    api.delete_repo(repo_id)
    return n


# ------------------------------------------------------------------------------------- diagnostics
def plot_log(jsonl_path: str, out_png: str, window: int = 50) -> None:
    """One panel per logged scalar, raw (faint) + moving average (bold), task and align steps separately."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series: Dict[str, Dict[str, list]] = {}
    if not os.path.exists(jsonl_path):
        return
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for k, v in rec.items():
                if k in ("step", "epoch", "type", "time", "lr") or not isinstance(v, (int, float)) or k.startswith("n_"):
                    continue
                s = series.setdefault(f"{rec['type']}:{k}", {"x": [], "y": []})
                s["x"].append(rec["step"])
                s["y"].append(v)
    if not series:
        return
    keys = sorted(series)
    cols = 3
    rows = -(-len(keys) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.2 * rows), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        x, y = np.asarray(series[key]["x"]), np.asarray(series[key]["y"], dtype=float)
        ax.plot(x, y, alpha=0.25, lw=0.8)
        if len(y) > 1:
            w = min(window, len(y))
            smooth = np.convolve(y, np.ones(w) / w, mode="valid")
            ax.plot(x[w - 1:], smooth, lw=1.8)
        ax.set_title(key, fontsize=9)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- main
def train(args: argparse.Namespace, objective: Optional[AlignObjective]) -> None:
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    info = du.setup_distributed(args.device, args.nccl_timeout_minutes)
    from otmoe.utils.memory import apply_gpu_share

    apply_gpu_share(info.device)                  # this job's share of the GPU (OTMOE_GPU_SHARE, set by run_plan)
    if not info.is_main:
        import logging

        logging.getLogger().setLevel(logging.WARNING)

    tasks = parse_tasks(args.tasks)
    if not tasks and objective is None:
        raise ValueError("nothing to train: no task step and no align objective")
    method = objective.name if objective else "sft"
    diag_dir = os.path.join(args.output_dir, "diagnostics")
    if info.is_main:
        os.makedirs(diag_dir, exist_ok=True)
        refuse_resume_with_other_budget(args)
        save_resolved_config(args, os.path.join(args.output_dir, "config.yaml"))
    jsonl_path = os.path.join(diag_dir, "train_log.jsonl")

    # ---------------------------------------------------------------------------------- model
    tokenizer = load_tokenizer(args.model_name_or_path, padding_side="right")
    base = load_model(args.model_name_or_path, args.dtype, device=info.device,
                      attn_implementation=args.attn_implementation)
    moe = infer_moe_info(base)
    lora_layers = parse_layers(args.layers, moe.num_layers) or default_middle_band(moe.num_layers)
    logger.info(f"method={method} | {moe.num_layers} layers, {moe.num_experts} experts, top-{moe.top_k} | "
                f"middle band M (LoRA) = {format_layers(lora_layers)}")
    resume_dir = find_resume_checkpoint(args.output_dir, args.resume_from_checkpoint)
    model = attach_lora(base, args, lora_layers, resume_dir)
    model.to(info.device)
    if getattr(args, "gradient_checkpointing", False):
        from otmoe.utils.memory import enable_gradient_checkpointing

        logger.info(f"gradient checkpointing: {enable_gradient_checkpointing(model)}")
    if info.is_main:
        model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    if info.is_distributed:
        du.broadcast_params(params)

    gates = get_router_gates(model)
    decoder, lm_head = get_decoder(model), get_lm_head(model)
    lb_coef = args.lb_loss_coef if args.lb_loss_coef >= 0 else float(
        getattr(base.config, "router_aux_loss_coef", 0.01))

    cache_dir = None if args.no_cache else (args.cache_dir or os.path.join(args.output_dir, "cache"))

    def cache_path(prefix: str, sig: dict) -> Optional[str]:
        if cache_dir is None:
            return None
        h = hashlib.md5(json.dumps(sig, sort_keys=True, default=str).encode()).hexdigest()[:12]
        return os.path.join(cache_dir, f"{prefix}_{h}.pkl")

    ctx = TrainContext(args=args, model=model, tokenizer=tokenizer, decoder=decoder, lm_head=lm_head, gates=gates,
                       moe=moe, lora_layers=lora_layers, dist=info, output_dir=args.output_dir, cache_path=cache_path)

    # ---------------------------------------------------------------------------------- task data
    sampler, examples, runner = None, None, None
    if tasks:
        files = {"snli": args.snli_file, "squad": args.squad_file, "mmlu": args.mmlu_file}
        sig = {"v": DATA_FORMAT_VERSION, "tasks": tasks, "files": file_signature([files[t] for t in tasks]),
               "max_len": args.task_max_length, "mspt": args.max_samples_per_task, "seed": args.seed,
               "tok": [tokenizer.name_or_path, len(tokenizer), tokenizer.eos_token]}
        examples = du.cached_build(cache_path("task", sig), lambda: build_task_mixture(
            tasks, files, tokenizer, args.task_max_length, args.max_samples_per_task, args.seed), info)
        sampler = TokenBudgetBatchSampler(
            [len(e["input_ids"]) for e in examples], [e["n_lab"] for e in examples], info.world_size, info.rank,
            args.seed, args.num_train_epochs, args.batch_size, args.max_tokens_per_batch, args.max_batch_size,
            args.pool_size)
        runner = TaskStepRunner(decoder, lm_head, gates, [l for l in lora_layers if l in gates], moe.num_experts,
                                moe.top_k, lb_coef, int(tokenizer.pad_token_id), info.device, tasks,
                                info.world_size, args.min_batch_size)
        logger.info(f"task step: {len(examples)} examples ({', '.join(tasks)}), {sampler.steps_per_epoch} steps/epoch, "
                    f"padding efficiency {sampler.padding_efficiency:.1%}")

    if objective is not None:
        objective.setup(ctx)
        # memory probe of the worst-case micro-batch BEFORE training (gradient checkpointing first, then smaller
        # micro-batches); every rank uses the same (smallest) micro-batch and the same checkpointing setting
        fit = objective.fit_memory(model, info.device) if not getattr(args, "no_memory_probe", False) else None
        if fit is not None:
            if info.is_distributed:
                allfit = du.all_gather_objects((fit["micro"], fit["checkpointing"]), info)
                args.align_micro_batch_size = min(m for m, _ in allfit)
                if any(c for _, c in allfit) and not fit["checkpointing"]:
                    from otmoe.utils.memory import enable_gradient_checkpointing

                    fit["checkpointing"] = enable_gradient_checkpointing(model)
                fit["micro"] = args.align_micro_batch_size
            if info.is_main:
                os.makedirs(os.path.join(args.output_dir, "diagnostics"), exist_ok=True)
                with open(os.path.join(args.output_dir, "diagnostics", "memory_fit.json"), "w") as f:
                    json.dump(fit, f, indent=1)

    # ---------------------------------------------------------------------------------- schedule
    alternate = sampler is not None and objective is not None
    if sampler is not None:
        n_pairs = sampler.steps_per_epoch
    else:
        n_pairs = objective.natural_steps_per_epoch()
    steps_per_epoch = 2 * n_pairs if alternate else n_pairs
    sched_steps = n_pairs * args.num_train_epochs
    logger.info(f"schedule: {steps_per_epoch} steps/epoch ({'task/align alternating' if alternate else method}), "
                f"{args.num_train_epochs} epochs, {sched_steps} LR-scheduler steps")

    from transformers import get_linear_schedule_with_warmup

    fused = info.device.type == "cuda"
    # an objective's own trainable tensors (e.g. Hidden-OT's layer weights) get their own groups; with none the
    # optimizer, gradient sync and clipping are exactly those of the model's parameters
    extra = objective.extra_param_groups() if objective is not None else []
    groups = [{"params": params}] + [
        {"params": g["params"], "lr": args.learning_rate * g.get("lr_scale", 1.0),
         "weight_decay": g.get("weight_decay", args.weight_decay)} for g in extra]
    extra_params = [p for g in extra for p in g["params"]]
    if extra_params and info.is_distributed:
        du.broadcast_params(extra_params)
    all_params = params + extra_params
    optimizer = torch.optim.AdamW(groups if extra else params, lr=args.learning_rate, weight_decay=args.weight_decay,
                                  fused=True if fused else None, foreach=None if fused else True)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(sched_steps * args.warmup_ratio), sched_steps)

    start_epoch, start_step, global_step = 0, 0, 0
    prev_ckpt = resume_dir
    if resume_dir and os.path.exists(os.path.join(resume_dir, "trainer_state.pt")):
        state = torch.load(os.path.join(resume_dir, "trainer_state.pt"), map_location="cpu", weights_only=False)
        if state.get("steps_per_epoch") != steps_per_epoch:
            raise RuntimeError(f"checkpoint has steps_per_epoch={state.get('steps_per_epoch')}, current config "
                               f"gives {steps_per_epoch} (world size / batch size / data changed?)")
        optimizer.load_state_dict(state["optimizer"])
        for group in optimizer.param_groups:
            group["fused"], group["foreach"] = (True if fused else None), (None if fused else True)
        scheduler.load_state_dict(state["scheduler"])
        if objective is not None:
            objective.load_extra_state(state.get("objective_state"))
        start_epoch, start_step, global_step = state["epoch"], state["step_in_epoch"] + 1, state["global_step"]
        if start_step >= steps_per_epoch:
            start_epoch, start_step = start_epoch + 1, 0
        logger.info(f"resumed from {resume_dir}: epoch {start_epoch}, step {start_step}, global step {global_step}")

    torch.manual_seed(args.seed + 7919 * info.rank + global_step)  # different LoRA dropout per rank
    hf_token = load_hf_token(args.env_file, args.hf_token) if args.push_to_hub else None
    if args.push_to_hub and args.hub_model_id and resume_dir is None and info.is_main:
        try:
            n = clear_hub_repo(args.hub_model_id, hf_token)
            if n:
                logger.info(f"fresh run: removed {n} file(s) of an earlier run from {args.hub_model_id}")
        except Exception as e:  # never kill a run because of the Hub
            logger.error(f"could not clear {args.hub_model_id} for the fresh run: {e}")

    def checkpoint(epoch, step_in_epoch):
        nonlocal prev_ckpt
        state = {"epoch": epoch, "step_in_epoch": step_in_epoch, "global_step": global_step,
                 "steps_per_epoch": steps_per_epoch, "world_size": info.world_size, "method": method}
        if objective is not None and objective.extra_state() is not None:
            state["objective_state"] = objective.extra_state()
        prev_ckpt = save_checkpoint(args.output_dir, model, optimizer, scheduler, state, prev_ckpt)
        plot_log(jsonl_path, os.path.join(diag_dir, "train_curves.png"))
        logger.info(f"saved {prev_ckpt}")
        if args.push_to_hub and args.hub_model_id:
            try:
                push_to_hub(prev_ckpt, args.output_dir, args.hub_model_id, args.hub_private, hf_token)
            except Exception as e:  # never kill a run because of the Hub
                logger.error(f"push to hub failed (local checkpoint kept): {e}")

    def step_kind(s: int):
        if alternate:
            return ("task" if s % 2 == 0 else "align"), s // 2
        return ("task" if sampler is not None else "align"), s

    # ---------------------------------------------------------------------------------- loop
    from tqdm.auto import tqdm

    log_f = open(jsonl_path, "a", buffering=1, encoding="utf-8") if info.is_main else None
    last_done = (start_epoch, start_step - 1)
    model.train()
    try:
        for epoch in range(start_epoch, args.num_train_epochs):
            offset = start_step if epoch == start_epoch else 0
            task_plan = sampler.plan(epoch) if sampler is not None else None
            if objective is not None:
                objective.start_epoch(epoch, n_pairs)
            bar = tqdm(range(offset, steps_per_epoch), total=steps_per_epoch, initial=offset,
                       desc=f"epoch {epoch + 1}/{args.num_train_epochs}", disable=not info.is_main)
            for s in bar:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                kind, k = step_kind(s)
                if kind == "task":
                    batch_ids, global_tokens = task_plan[k]
                    runner.run([examples[i] for i in batch_ids], float(global_tokens), optimizer)
                    if info.is_distributed:
                        torch.distributed.all_reduce(runner.stats)
                    metrics = runner.metrics(runner.stats.tolist())
                    do_step = metrics["n_samples"] > 0  # identical on every rank after the all-reduce
                    if do_step and info.is_distributed:
                        du.sync_grads(all_params, info.world_size, average=False)
                else:
                    local = objective.step(k)
                    keys = sorted(local)
                    sums = du.all_reduce_sum([float(local[key]) for key in keys], info)
                    metrics = {key: v / info.world_size for key, v in zip(keys, sums)}
                    do_step = True
                    if info.is_distributed:
                        du.sync_grads(all_params, info.world_size, average=True)
                if do_step:
                    torch.nn.utils.clip_grad_norm_(all_params, args.gradient_clip_norm)
                    optimizer.step()
                if not alternate or kind == "align":
                    scheduler.step()
                global_step += 1
                last_done = (epoch, s)
                if objective is not None:
                    objective.after_step(global_step)

                if info.is_main:
                    if do_step:
                        rec = {"step": global_step, "epoch": epoch, "type": kind,
                               "lr": scheduler.get_last_lr()[0], "time": time.time(), **metrics}
                        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if global_step % args.log_every == 0:
                        bar.set_postfix({kk: f"{v:.4f}" for kk, v in metrics.items()
                                         if isinstance(v, float) and "/" not in kk})
                    if global_step % args.save_steps == 0:
                        checkpoint(epoch, s)
                if global_step % args.save_steps == 0:
                    du.barrier(info)

        if info.is_main:
            checkpoint(args.num_train_epochs - 1, steps_per_epoch - 1)
            final_dir = os.path.join(args.output_dir, "final")
            model.save_pretrained(final_dir)
            logger.info(f"training done; final adapter in {final_dir}")
        du.barrier(info)
    except KeyboardInterrupt:
        if info.is_main:
            logger.warning("interrupted -> saving an emergency checkpoint")
            checkpoint(*last_done)
        raise
    finally:
        if log_f is not None:
            log_f.close()
        du.cleanup_distributed(info)
