"""Experiment plan -> job graph -> multi-GPU scheduler (scripts/run_plan.py).

Job graph of one plan (per seed s; `arm` ranges over none + the trained arms):

    align/<arm>/s<s>                torchrun scripts/align.py            -> Hub repo <ns>/otmoe-<tag>-<arm>-s<s>
      ├─ represent/<arm>/s<s>        scripts/eval_represent.py
      ├─ zeroshot/<arm>/s<s>         scripts/eval_zeroshot.py
      ├─ ft/<arm>/<task>/s<s>        scripts/finetune_eval.py             (none: also saves the model locally)
      └─ diag/nested_otmoe/s<s>      scripts/diagnose_nested.py           (Nested-OTMoE figures + visual samples)
    collect/represent               after every represent/* and diag/* job: analysis of the alignment stage
                                    (t-SNE of every arm, geometry, routing) -> pushed to the results repo
    select/<inf>/s<s>               needs ft/none/xnli    (XNLI dev grid, non-English mean)
      └─ ftint/<inf>/<task>/s<s>     needs ft/none/<task>  (INCLINE: sentence-level tasks only)
    zsselect/<inf>/s<s>             base model, XCOPA dev grid
      └─ zeroshot/<inf>/s<s>
    collect                         scripts/collect_and_analyze.py        (after everything else) -> results repo

A job is done when <out_dir>/DONE.json exists; finished jobs are skipped on restart (resume).
"""

import fnmatch
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import yaml

SEQ_TASKS = ("xnli", "pawsx")          # where INCLINE (last-token intervention) applies
PY = sys.executable


@dataclass
class Job:
    id: str
    kind: str                          # align | represent | zeroshot | ft | select | ftint | zsselect | collect
    out_dir: str
    deps: List[str]
    build: Callable[[], List[str]]     # command, built lazily (needs dep outputs, e.g. the Hub id of an adapter)
    gpus: int = 1
    units: int = 1                     # share of a GPU (a GPU has `slots_per_gpu` units)
    priority: int = 0                  # higher first among ready jobs

    @property
    def done_path(self) -> str:
        return os.path.join(self.out_dir, "DONE.json")

    def is_done(self) -> bool:
        return os.path.exists(self.done_path)


def load_plan(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        plan = yaml.safe_load(f)
    plan.setdefault("seeds", [42])
    plan.setdefault("slots_per_gpu", 1)
    plan.setdefault("align_gpus", 1)
    plan.setdefault("align_global_batch", 32)
    plan.setdefault("middle_band", None)
    plan.setdefault("hub", {})
    plan.setdefault("extra", {})
    plan.setdefault("batch_scale", 1.0)
    return plan


# per-job batch sizes at batch_scale 1 (calibrated for a ~3B MoE on one 80 GB GPU; plans scale them down for
# larger backbones). Memory-only: effective fine-tuning batch, alignment batch and in-batch negatives are fixed.
EVAL_BATCH = {"zeroshot": 32, "represent": 128, "diagnose": 64}


def eval_batch(plan: dict, kind: str) -> List[str]:
    return ["--batch_size", str(max(1, int(round(EVAL_BATCH[kind] * plan["batch_scale"]))))]


def adapter_ref(align_dir: str) -> Optional[str]:
    """Starting checkpoint of the downstream stages: the Hub repo written by align.py, else the local adapter."""
    with open(os.path.join(align_dir, "DONE.json"), encoding="utf-8") as f:
        done = json.load(f)
    return done.get("adapter_hub") or done["adapter_local"]


def build_jobs(plan: dict, use_hub: bool = True) -> Dict[str, Job]:
    run, model, tag = plan["run_dir"], plan["model"], plan["tag"]
    trained, inference = plan["arms"].get("trained", []), plan["arms"].get("inference", [])
    tasks, zs = plan["tasks"], plan.get("zeroshot_benchmarks", ["xcopa", "xstorycloze", "mmmlu", "mmlu_en"])
    band = ["--middle_band", str(plan["middle_band"])] if plan["middle_band"] else []
    data = ["--align_set", plan["align_set"]]
    ex = plan["extra"]
    fts = ["--batch_scale", str(plan["batch_scale"])]
    jobs: Dict[str, Job] = {}
    units_full = plan["slots_per_gpu"]

    def add(job: Job):
        jobs[job.id] = job

    def model_args(arm: str, s: int) -> List[str]:
        if arm == "none":
            return ["--model", model]
        return ["--model", model, "--init_adapter", adapter_ref(f"{run}/align/{arm}/s{s}")]

    for s in plan["seeds"]:
        for arm in trained:
            out = f"{run}/align/{arm}/s{s}"
            n = plan["align_gpus"]

            def cmd(arm=arm, out=out, n=n, s=s):
                launch = [PY, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}"] if n > 1 else [PY]
                c = launch + ["scripts/align.py", "--config", plan["align_config"], "--method", arm, "--model_name_or_path", model,
                     "--output_dir", out, "--seed", str(s),
                     "--align_batch_size", str(plan["align_global_batch"] // n)] + data + band
                if use_hub:
                    c += ["--push_to_hub", "--hub_model_id", f"{plan['hub']['namespace']}/otmoe-{tag}-{arm}-s{s}"]
                    if plan["hub"].get("private", True):
                        c.append("--hub_private")
                return c + ex.get("align", [])
            add(Job(f"align/{arm}/s{s}", "align", out, [], cmd, gpus=n, units=units_full, priority=100))

        for arm in ["none"] + trained:
            deps = [] if arm == "none" else [f"align/{arm}/s{s}"]
            out = f"{run}/represent/{arm}/s{s}"
            add(Job(f"represent/{arm}/s{s}", "represent", out, deps,
                    lambda arm=arm, out=out, s=s: [PY, "scripts/eval_represent.py", *model_args(arm, s),
                                                   "--out_dir", out, "--seed", str(s)] + eval_batch(plan, "represent")
                    + ex.get("represent", []),
                    priority=10))
            out = f"{run}/zeroshot/{arm}/s{s}"
            add(Job(f"zeroshot/{arm}/s{s}", "zeroshot", out, deps,
                    lambda arm=arm, out=out, s=s: [PY, "scripts/eval_zeroshot.py", *model_args(arm, s),
                                                   "--benchmarks", *zs, "--out_dir", out, "--seed", str(s)]
                    + eval_batch(plan, "zeroshot") + ex.get("zeroshot", []), priority=20))
            for task in tasks:
                out = f"{run}/ft/{arm}/{task}/s{s}"

                def ft(arm=arm, task=task, out=out, s=s):
                    c = [PY, "scripts/finetune_eval.py", "--task", task, *model_args(arm, s), "--config",
                         plan["finetune_config"], "--out_dir", out, "--seed", str(s)]
                    if arm == "none" and inference:
                        c += ["--save_dir", f"{out}/model"]
                    return c + fts + ex.get("finetune", [])
                add(Job(f"ft/{arm}/{task}/s{s}", "ft", out, deps, ft,
                        priority=60 if (arm == "none" and task == "xnli") else 50))

        for inf in inference:
            sel = f"{run}/select/{inf}/s{s}"
            add(Job(f"select/{inf}/s{s}", "select", sel, [f"ft/none/xnli/s{s}"],
                    lambda inf=inf, sel=sel, s=s: [PY, "scripts/finetune_eval.py", "--task", "xnli", "--load_dir",
                                                   f"{run}/ft/none/xnli/s{s}/model", "--intervention", inf,
                                                   "--select", "--align_set", plan["align_set"], "--out_dir", sel,
                                                   "--seed", str(s), "--config", plan["finetune_config"]] + band
                    + fts + ex.get("finetune", []), priority=40))
            for task in tasks:
                if inf == "incline" and task not in SEQ_TASKS:
                    continue
                out = f"{run}/ftint/{inf}/{task}/s{s}"
                add(Job(f"ftint/{inf}/{task}/s{s}", "ftint", out, [f"select/{inf}/s{s}", f"ft/none/{task}/s{s}"],
                        lambda inf=inf, task=task, out=out, sel=sel, s=s: [
                            PY, "scripts/finetune_eval.py", "--task", task, "--load_dir",
                            f"{run}/ft/none/{task}/s{s}/model", "--intervention", inf, "--intervention_config",
                            f"{sel}/selected.json", "--align_set", plan["align_set"], "--out_dir", out,
                            "--seed", str(s), "--config", plan["finetune_config"]] + band + fts
                        + ex.get("finetune", []), priority=30))
            zsel = f"{run}/zsselect/{inf}/s{s}"
            add(Job(f"zsselect/{inf}/s{s}", "zsselect", zsel, [],
                    lambda inf=inf, zsel=zsel, s=s: [PY, "scripts/eval_zeroshot.py", "--model", model,
                                                     "--intervention", inf, "--select", "--align_set",
                                                     plan["align_set"], "--out_dir", zsel, "--seed", str(s)] + band
                    + eval_batch(plan, "zeroshot") + ex.get("zeroshot", []), priority=15))
            out = f"{run}/zeroshot/{inf}/s{s}"
            add(Job(f"zeroshot/{inf}/s{s}", "zeroshot", out, [f"zsselect/{inf}/s{s}"],
                    lambda inf=inf, out=out, zsel=zsel, s=s: [
                        PY, "scripts/eval_zeroshot.py", "--model", model, "--intervention", inf,
                        "--intervention_config", f"{zsel}/selected.json", "--align_set", plan["align_set"],
                        "--benchmarks", *zs, "--out_dir", out, "--seed", str(s)] + band
                    + eval_batch(plan, "zeroshot") + ex.get("zeroshot", []), priority=15))

    for s in plan["seeds"]:
        if "nested_otmoe" in trained:
            out = f"{run}/diag/nested_otmoe/s{s}"
            add(Job(f"diag/nested_otmoe/s{s}", "diag", out, [f"align/nested_otmoe/s{s}"],
                    lambda out=out, s=s: [PY, "scripts/diagnose_nested.py", "--model", model, "--adapter",
                                          adapter_ref(f"{run}/align/nested_otmoe/s{s}"), "--align_dir",
                                          f"{run}/align/nested_otmoe/s{s}", "--align_set", plan["align_set"],
                                          "--out_dir", out, "--seed", str(s)] + band + eval_batch(plan, "diagnose")
                    + ex.get("diagnose", []),
                    priority=12))

    results_repo = plan["hub"].get("results_repo") or (f"{plan['hub']['namespace']}/otmoe-results" if use_hub else None)
    push = ["--push_repo", results_repo, "--push_tag", tag] if (use_hub and results_repo) else []
    stage2 = [j for j, job in jobs.items() if job.kind in ("represent", "diag")]
    add(Job("collect/represent", "collect", f"{run}/analysis_represent", stage2,
            lambda: [PY, "scripts/collect_and_analyze.py", "--run_dir", run, "--out_dir", f"{run}/analysis_represent",
                     "--stage", "alignment + representation (fine-tuning still running)"] + push,
            gpus=0, units=0, priority=5))
    others = [j for j in jobs if j != "collect/represent"]
    add(Job("collect", "collect", f"{run}/analysis", others,
            lambda: [PY, "scripts/collect_and_analyze.py", "--run_dir", run, "--out_dir", f"{run}/analysis",
                     "--stage", "final"] + push,
            gpus=0, units=0, priority=-1))
    return jobs


# ------------------------------------------------------------------------------------------- scheduler
@dataclass
class Running:
    job: Job
    proc: subprocess.Popen
    gpus: List[int]
    log: object
    start: float = field(default_factory=time.time)


def select_jobs(jobs: Dict[str, Job], patterns: Optional[List[str]]) -> Dict[str, Job]:
    """Keep jobs matching any glob pattern, plus everything they (transitively) depend on."""
    if not patterns:
        return jobs
    keep, stack = set(), [j for j in jobs if any(fnmatch.fnmatch(j, p) for p in patterns)]
    while stack:
        j = stack.pop()
        if j not in keep:
            keep.add(j)
            stack.extend(jobs[j].deps)
    return {k: v for k, v in jobs.items() if k in keep}


def schedule(jobs: Dict[str, Job], gpus: List[int], slots_per_gpu: int, log_dir: str, dry_run: bool = False,
             max_retries: int = 0, poll: float = 10.0, print_fn=print) -> Dict[str, str]:
    """Run every job whose deps are done, packing them onto GPUs (`slots_per_gpu` units each). Returns status."""
    os.makedirs(log_dir, exist_ok=True)
    status = {j: ("done" if job.is_done() else "pending") for j, job in jobs.items()}
    tries = {j: 0 for j in jobs}
    free = {g: slots_per_gpu for g in gpus}
    running: Dict[str, Running] = {}

    if dry_run:
        order, seen = [], set(j for j, s in status.items() if s == "done")
        pending = [j for j in jobs if j not in seen]
        while pending:
            ready = sorted([j for j in pending if all(d in seen or d not in jobs for d in jobs[j].deps)],
                           key=lambda j: -jobs[j].priority)
            if not ready:
                print_fn(f"unresolvable dependencies: {pending}")
                break
            for j in ready:
                order.append(j)
                seen.add(j)
                pending.remove(j)
        for j in jobs:
            if status[j] == "done":
                print_fn(f"[done]  {j}")
        for j in order:
            job = jobs[j]
            try:
                cmd = shlex.join(job.build())
            except FileNotFoundError:
                cmd = "(command resolved at launch: needs the outputs of " + ", ".join(job.deps) + ")"
            print_fn(f"[todo]  {j}  gpus={job.gpus} units={job.units}\n        {cmd}")
        return status

    def ready(j):
        if status[j] != "pending":
            return False
        if jobs[j].kind == "collect":   # collects whatever finished, even if some jobs failed
            return all(status.get(d, "done") in ("done", "failed", "skipped") for d in jobs[j].deps)
        return all(status.get(d, "done") == "done" for d in jobs[j].deps)

    def blocked(j):
        return jobs[j].kind != "collect" and any(status.get(d) in ("failed", "skipped") for d in jobs[j].deps)

    while True:
        # reap
        for j, r in list(running.items()):
            rc = r.proc.poll()
            if rc is None:
                continue
            r.log.close()
            for g in r.gpus:
                free[g] += r.job.units
            del running[j]
            mins = (time.time() - r.start) / 60
            if rc == 0 and r.job.is_done():
                status[j] = "done"
                print_fn(f"[ok]    {j} ({mins:.1f} min)")
            elif tries[j] <= max_retries:
                status[j] = "pending"
                print_fn(f"[retry] {j} exited {rc} ({mins:.1f} min), log {log_dir}/{j.replace('/', '__')}.log")
            else:
                status[j] = "failed"
                print_fn(f"[FAIL]  {j} exited {rc}; log {log_dir}/{j.replace('/', '__')}.log")
        # propagate failures
        changed = True
        while changed:
            changed = False
            for j in jobs:
                if status[j] == "pending" and blocked(j):
                    status[j], changed = "skipped", True
                    print_fn(f"[skip]  {j} (a dependency failed)")
        # launch
        for j in sorted([j for j in jobs if ready(j)], key=lambda j: -jobs[j].priority):
            job = jobs[j]
            if job.gpus == 0:
                chosen = []
            else:
                # pack small jobs onto partially used GPUs first, keep whole GPUs free for alignment jobs
                cands = sorted([g for g in gpus if free[g] >= job.units], key=lambda g: free[g])
                if len(cands) < job.gpus:
                    continue
                chosen = cands[:job.gpus]
            try:
                cmd = job.build()
            except Exception as e:  # noqa: BLE001 - e.g. missing DONE.json of a dependency
                status[j] = "failed"
                print_fn(f"[FAIL]  {j}: cannot build command: {e}")
                continue
            os.makedirs(job.out_dir, exist_ok=True)
            env = dict(os.environ)
            # variable-length batches fragment the CUDA cache; expandable segments avoid spurious OOMs
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            if chosen:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, chosen))
            log = open(os.path.join(log_dir, j.replace("/", "__") + ".log"), "a", encoding="utf-8")
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} GPUs {chosen}\n{shlex.join(cmd)}\n\n")
            log.flush()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            for g in chosen:
                free[g] -= job.units
            tries[j] += 1
            status[j] = "running"
            running[j] = Running(job, proc, chosen, log)
            print_fn(f"[start] {j} on GPU {chosen}")
        if not running and not any(ready(j) for j in jobs):
            break
        time.sleep(poll)
    return status
