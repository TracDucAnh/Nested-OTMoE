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

Stages (staged scheduling, default): 1 align -> 2 represent + diag -> 3 ft/select/ftint -> 4 zsselect/zeroshot ->
5 collect; a stage starts when every GPU job of the earlier stages has finished (run_plan.py --no_stage_barrier
lets them overlap). Inside the open stage, every job whose dependencies are done is started as soon as its GPU
share is free (alignment = a whole
GPU, other jobs = 1/slots_per_gpu of one); the rest waits in a queue ordered by priority (alignment first). GPU
shares and running jobs are recorded in lock files, so several run_plan.py processes on one machine (different
plans, ablations, or the same plan on more GPUs) share the GPUs without over-subscribing them and never run the
same job twice: a job running elsewhere is waited for, a finished one is picked up.

Variants (plan key `variants`) are extra trained arms = an alignment method + extra flags, e.g. an ablation
`nested_otmoe_lot05: {method: nested_otmoe, align: {lambda_ot: 0.5}}`; they get every downstream job.
"""

import fnmatch
import json
import os
import re
import socket
import tempfile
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
    stage: int = 0                     # 0 = from STAGE_OF[kind]

    def __post_init__(self):
        if not self.stage:
            self.stage = STAGE_OF.get(self.kind, 5)

    @property
    def done_path(self) -> str:
        return os.path.join(self.out_dir, "DONE.json")

    def is_done(self) -> bool:
        return not getattr(self, "pretend_pending", False) and os.path.exists(self.done_path)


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
EVAL_BATCH = {"zeroshot": 64, "represent": 128, "diagnose": 64}   # zero-shot: rows, <= 1024 tokens each on average

# Stages of the clean protocol. With `staged` scheduling (default) a stage starts only when every GPU job of the
# previous stages has finished (done, failed or skipped); inside a stage jobs run in parallel on all GPUs.
# Collect jobs use no GPU and never hold a stage back.
STAGES = {1: "alignment", 2: "representation + Nested-OTMoE diagnostics", 3: "XTREME fine-tuning + evaluation",
          4: "zero-shot LLM benchmarks", 5: "final collect"}
STAGE_OF = {"align": 1, "represent": 2, "diag": 2, "ft": 3, "select": 3, "ftint": 3, "zeroshot": 4, "zsselect": 4,
            "collect": 5}


def eval_batch(plan: dict, kind: str) -> List[str]:
    return ["--batch_size", str(max(1, int(round(EVAL_BATCH[kind] * plan["batch_scale"]))))]


def flags(x) -> List[str]:
    """Extra CLI flags given as a list (['--lambda_ot', '0.5']) or a mapping ({lambda_ot: 0.5})."""
    if not x:
        return []
    if isinstance(x, dict):
        out = []
        for k, v in x.items():
            out.append(f"--{k}")
            if isinstance(v, (list, tuple)):
                out += [str(i) for i in v]
            elif v is not True:
                out.append(str(v))
        return out
    return [str(i) for i in x]


def trained_arms(plan: dict) -> Dict[str, dict]:
    """name -> {method, align: [flags], finetune: [flags]} for the plan's trained arms and its variants."""
    from otmoe.align import ALIGN_METHODS

    arms = {a: {"method": a, "align": [], "finetune": []} for a in plan["arms"].get("trained", [])}
    for name, v in (plan.get("variants") or {}).items():
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in arms or name == "none":
            raise ValueError(f"variant name {name!r}: letters, digits, _ . - only, and not an existing arm")
        if v.get("method") not in ALIGN_METHODS:
            raise ValueError(f"variant {name}: method must be one of {ALIGN_METHODS}")
        arms[name] = {"method": v["method"], "align": flags(v.get("align")), "finetune": flags(v.get("finetune"))}
    return arms


def adapter_ref(align_dir: str) -> Optional[str]:
    """Starting checkpoint of the downstream stages: the Hub repo written by align.py, else the local adapter."""
    with open(os.path.join(align_dir, "DONE.json"), encoding="utf-8") as f:
        done = json.load(f)
    return done.get("adapter_hub") or done["adapter_local"]


def build_jobs(plan: dict, use_hub: bool = True) -> Dict[str, Job]:
    run, model, tag = plan["run_dir"], plan["model"], plan["tag"]
    arms_t = trained_arms(plan)
    trained, inference = list(arms_t), plan["arms"].get("inference", [])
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
                c = launch + ["scripts/align.py", "--config", plan["align_config"], "--method", arms_t[arm]["method"],
                     "--model_name_or_path", model,
                     "--output_dir", out, "--seed", str(s),
                     "--align_batch_size", str(plan["align_global_batch"] // n)] + data + band
                if use_hub:
                    c += ["--push_to_hub", "--hub_model_id", f"{plan['hub']['namespace']}/otmoe-{tag}-{arm}-s{s}"]
                    if plan["hub"].get("private", True):
                        c.append("--hub_private")
                return c + arms_t[arm]["align"] + ex.get("align", [])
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
                    return c + fts + (arms_t[arm]["finetune"] if arm in arms_t else []) + ex.get("finetune", [])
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
            gpus=0, units=0, priority=5, stage=2))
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
    locks: List[str] = field(default_factory=list)
    start: float = field(default_factory=time.time)


# ------------------------------------------------------------------------------- stale results (budget changed)
# The shared alignment budget: a finished align job trained with other values is not comparable with the arms
# trained now (e.g. 5 epochs before, 3 epochs now), and neither is anything built on its adapter.


def _cmd_values(cmd: List[str]) -> dict:
    """--key value pairs of a command (the --config file first, then the flags that override it)."""
    vals = {}
    if "--config" in cmd:
        with open(cmd[cmd.index("--config") + 1], encoding="utf-8") as f:
            vals.update(yaml.safe_load(f) or {})
    for i, tok in enumerate(cmd[:-1]):
        if tok.startswith("--") and tok != "--config" and not cmd[i + 1].startswith("--"):
            vals[tok[2:]] = yaml.safe_load(cmd[i + 1])
    return vals


def budget_mismatch(job: Job) -> Dict[str, tuple]:
    """{key: (used, expected)} for an align job (finished OR partly trained: its checkpoints would be resumed)
    whose resolved config differs from the current plan."""
    from otmoe.config import budget_diff

    path = os.path.join(job.out_dir, "config.yaml")
    if job.kind != "align" or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        used = yaml.safe_load(f) or {}
    return budget_diff(used, _cmd_values(job.build()))


def represent_outdated(job: Job) -> Optional[str]:
    """Reason why a finished represent job was measured under another retrieval protocol, else None."""
    from otmoe.config import REPRESENT_PROTOCOL

    path = os.path.join(job.out_dir, "results.json")
    if job.kind != "represent" or not job.is_done() or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        used = json.load(f).get("retrieval_protocol", "v1-mean-rawcos")
    return None if used == REPRESENT_PROTOCOL else f"retrieval protocol {used} != {REPRESENT_PROTOCOL}"


TOKCLS_TASKS = ("udpos", "panx")


def tokcls_outdated(job: Job) -> Optional[str]:
    """Reason why a finished UD-POS / PAN-X job (fine-tuning or intervention) was labelled under another
    token-classification protocol, else None."""
    from otmoe.config import TOKCLS_PROTOCOL

    parts = job.id.split("/")
    path = os.path.join(job.out_dir, "results.json")
    if (job.kind not in ("ft", "ftint") or len(parts) < 3 or parts[2] not in TOKCLS_TASKS or not job.is_done()
            or not os.path.exists(path)):
        return None
    with open(path, encoding="utf-8") as f:
        res = json.load(f)
    if res.get("not_applicable"):
        return None
    used = res.get("tokcls_protocol", "v1-firstpiece")
    return None if used == TOKCLS_PROTOCOL else f"token-classification protocol {used} != {TOKCLS_PROTOCOL}"


def selection_outdated(job: Job) -> Optional[str]:
    """Reason why a finished select / zsselect job searched another grid than the current paper grids, else None."""
    from otmoe.interventions import SELECTION_GRID_VERSION

    path = os.path.join(job.out_dir, "selected.json")
    if job.kind not in ("select", "zsselect") or not job.is_done() or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        used = json.load(f).get("grid_version", "v1-equal-size")
    return None if used == SELECTION_GRID_VERSION else f"selection grid {used} != {SELECTION_GRID_VERSION}"


def stale_jobs(jobs: Dict[str, Job]) -> Dict[str, str]:
    """Finished jobs that are not comparable with the current plan: align jobs with another budget, every finished
    job that (transitively) uses their adapter, represent jobs measured under another retrieval protocol and
    UD-POS / PAN-X jobs labelled under another token-classification protocol, intervention selections made on
    another grid. -> {job id: reason}"""
    stale = {}
    for j, job in jobs.items():
        mm = budget_mismatch(job)     # finished or partly trained
        if mm:
            stale[j] = ", ".join(f"{k} {u} != {w}" for k, (u, w) in sorted(mm.items()))
        elif represent_outdated(job):
            stale[j] = represent_outdated(job)
        elif tokcls_outdated(job):
            stale[j] = tokcls_outdated(job)
        elif selection_outdated(job):
            stale[j] = selection_outdated(job)
    changed = True
    while changed:
        changed = False
        for j, job in jobs.items():
            if j not in stale and job.kind != "collect" and job.is_done():
                bad = [d for d in job.deps if d in stale]
                if bad:
                    stale[j] = f"built on {bad[0]}"
                    changed = True
    return stale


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


def exclude_jobs(jobs: Dict[str, Job], patterns: Optional[List[str]]) -> Dict[str, Job]:
    """Drop jobs matching any glob pattern and everything that (transitively) depends on them. A collect job only
    loses the dropped jobs from its dependencies (it collects whatever exists)."""
    if not patterns:
        return jobs
    drop = {j for j in jobs if any(fnmatch.fnmatch(j, p) for p in patterns)}
    changed = True
    while changed:
        changed = False
        for j, job in jobs.items():
            if j not in drop and job.kind != "collect" and any(d in drop for d in job.deps):
                drop.add(j)
                changed = True
    out = {k: v for k, v in jobs.items() if k not in drop}
    for job in out.values():
        job.deps = [d for d in job.deps if d not in drop]
    return out


def default_lock_dir() -> str:
    return os.environ.get("OTMOE_LOCK_DIR") or os.path.join(tempfile.gettempdir(), "otmoe_gpu_locks")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:          # a process of another user
        return True
    return True


class GpuLedger:
    """Machine-wide record of GPU shares in use: one small JSON file per (running job, GPU) in `lock_dir`, written
    under an exclusive flock, removed when the job ends; files of dead processes are ignored and cleaned up.
    A GPU has capacity 1.0; a job takes units/slots_per_gpu of it (alignment: 1.0)."""

    def __init__(self, lock_dir: str):
        self.dir = lock_dir
        os.makedirs(lock_dir, exist_ok=True)
        self._mutex = os.path.join(lock_dir, ".mutex")

    def __enter__(self):
        import fcntl

        self._fh = open(self._mutex, "a")
        fcntl.flock(self._fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl

        fcntl.flock(self._fh, fcntl.LOCK_UN)
        self._fh.close()

    def used(self) -> Dict[int, float]:
        use: Dict[int, float] = {}
        for name in os.listdir(self.dir):
            if not name.endswith(".lock"):
                continue
            path = os.path.join(self.dir, name)
            try:
                with open(path, encoding="utf-8") as f:
                    rec = json.load(f)
            except (OSError, ValueError):
                continue
            if not _alive(int(rec["pid"])):
                try:
                    os.remove(path)
                except OSError:
                    pass
                continue
            use[int(rec["gpu"])] = use.get(int(rec["gpu"]), 0.0) + float(rec["share"])
        return use

    def claim(self, gpu: int, share: float, pid: int, job_id: str) -> str:
        path = os.path.join(self.dir, f"gpu{gpu}.{pid}.{abs(hash(job_id)) % 10 ** 8}.lock")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"gpu": gpu, "share": share, "pid": pid, "job": job_id, "host": socket.gethostname()}, f)
        return path


RUNNING_FILE = "RUNNING.json"
HEARTBEAT_S = 60.0
STALE_S = 600.0                      # a RUNNING.json from another host not refreshed for 10 min is stale


def running_elsewhere(job: Job) -> bool:
    """True if another scheduler (this machine: live pid; another machine on a shared disk: fresh heartbeat) runs it."""
    path = os.path.join(job.out_dir, RUNNING_FILE)
    try:
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
        age = time.time() - os.path.getmtime(path)
    except (OSError, ValueError):
        return False
    if rec.get("host") == socket.gethostname():
        return _alive(int(rec.get("pid", -1)))
    return age < STALE_S


def _cmd_value(cmd: List[str], flag: str) -> Optional[str]:
    return cmd[cmd.index(flag) + 1] if flag in cmd and cmd.index(flag) + 1 < len(cmd) else None


def purge_stale(jobs: Dict[str, Job], stale: Dict[str, str], results_repo: Optional[str] = None,
                tag: Optional[str] = None, hf_token: Optional[str] = None, print_fn=print) -> List[str]:
    """Clean-experiment rule: once a job is decided to run again, every result of its old run is erased, not
    archived. Removes, for each stale job: its out_dir (and any old <out_dir>.stale-* archive); for stale align
    jobs with a Hub repo (--hub_model_id), that whole model repo (history included). With a results repo, the
    <tag>/ page of the results repo is rewritten from what is left: raw files of the stale jobs and every
    aggregate (README, tables, figures, which mix arms) are deleted, then the repo history is squashed so no old
    number survives in it; the next collect job regenerates the aggregates. -> removed local paths / repo ids"""
    import glob
    import shutil

    removed = []
    for j in sorted(stale):
        d = jobs[j].out_dir.rstrip("/")
        for path in [d] + sorted(glob.glob(glob.escape(d) + ".stale-*")):
            if os.path.isdir(path):
                shutil.rmtree(path)
                removed.append(path)
    if hf_token is None:
        print_fn(f"[purge] {len(removed)} local dir(s) erased (no Hub token: Hub copies untouched)")
        return removed
    from huggingface_hub import CommitOperationDelete, HfApi

    api = HfApi(token=hf_token)
    for j in sorted(stale):
        repo = _cmd_value(jobs[j].build(), "--hub_model_id") if jobs[j].kind == "align" else None
        if repo and api.repo_exists(repo):
            api.delete_repo(repo)
            removed.append(repo)
            print_fn(f"[purge] {j}: Hub model repo {repo} deleted")
    if results_repo and tag and api.repo_exists(results_repo, repo_type="dataset"):
        raw = tuple(f"{tag}/raw/{j}/" for j in stale)
        files = [f for f in api.list_repo_files(results_repo, repo_type="dataset") if f.startswith(f"{tag}/")
                 and (f.startswith(raw) or not f.startswith(f"{tag}/raw/"))]
        if files:
            api.create_commit(results_repo, [CommitOperationDelete(path_in_repo=f) for f in files],
                              repo_type="dataset", commit_message=f"{tag}: purge {len(stale)} stale job(s)")
            api.super_squash_history(results_repo, repo_type="dataset",
                                     commit_message="history squashed after purging stale results")
            removed.append(f"{results_repo}:{tag} ({len(files)} files)")
            print_fn(f"[purge] {results_repo}/{tag}: {len(files)} file(s) of stale jobs and aggregates deleted, "
                     "history squashed")
    print_fn(f"[purge] {len(removed)} item(s) erased")
    return removed


def drop_stale_archives(job: Job, print_fn=print) -> List[str]:
    """Once a job that was archived as stale (<out_dir>.stale-<time>, run_plan.py --archive_stale) has finished
    again, its old results are deleted: only the new run stays. Nothing is deleted before the new run is done, so
    a failed re-run still leaves the old results in place. -> removed paths"""
    import glob
    import shutil

    removed = []
    if job.kind == "collect" or not job.is_done():
        return removed
    for d in sorted(glob.glob(glob.escape(job.out_dir.rstrip("/")) + ".stale-*")):
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d)
    if removed:
        print_fn(f"[clean] {job.id}: removed the old results of the stale run(s) {[os.path.basename(d) for d in removed]}")
    return removed


def schedule(jobs: Dict[str, Job], gpus: List[int], slots_per_gpu: int, log_dir: str, dry_run: bool = False,
             max_retries: int = 0, poll: float = 10.0, print_fn=print, lock_dir: Optional[str] = None,
             staged: bool = True) -> Dict[str, str]:
    """Run every job whose deps are done, packing them onto GPUs; the rest waits. Returns the final status.

    staged=True: additionally, a job waits until every GPU job of an earlier stage has finished (STAGES).

    GPU capacity is shared with every other scheduler using the same `lock_dir` (default: a machine-wide temp dir)."""
    os.makedirs(log_dir, exist_ok=True)
    # collect jobs re-run in every invocation (new seeds / arms / a slice may have finished since the last one)
    status = {j: ("done" if job.is_done() and job.kind != "collect" else "pending") for j, job in jobs.items()}
    tries = {j: 0 for j in jobs}
    running: Dict[str, Running] = {}
    waiting_note = set()

    if dry_run:
        order, seen = [], set(j for j, s in status.items() if s == "done")
        pending = [j for j in jobs if j not in seen]
        while pending:
            ready = sorted([j for j in pending if all(d in seen or d not in jobs for d in jobs[j].deps)],
                           key=lambda j: (jobs[j].stage if staged else 0, -jobs[j].priority))
            if not ready:
                print_fn(f"unresolvable dependencies: {pending}")
                break
            for j in ready:
                order.append(j)
                seen.add(j)
                pending.remove(j)
        if staged:   # dependencies never point to a later stage, so stage order is a valid execution order
            order.sort(key=lambda j: jobs[j].stage)
        for j in jobs:
            if status[j] == "done":
                print_fn(f"[done]  {j}")
        for j in order:
            job = jobs[j]
            try:
                cmd = shlex.join(job.build())
            except FileNotFoundError:
                cmd = "(command resolved at launch: needs the outputs of " + ", ".join(job.deps) + ")"
            print_fn(f"[todo]  {j}  stage={job.stage} gpus={job.gpus} units={job.units}\n        {cmd}")
        return status

    for j, s_ in status.items():   # re-runs finished earlier (e.g. by another run_plan): old results go now
        if s_ == "done":
            drop_stale_archives(jobs[j], print_fn)
    ledger = GpuLedger(lock_dir or default_lock_dir())
    last_beat = 0.0

    current = {"stage": None, "frontier": float("inf")}

    def update_frontier():
        """Lowest stage that still has an unfinished GPU job (inf when none)."""
        live = [jobs[j].stage for j in jobs if jobs[j].gpus and status[j] in ("pending", "running")]
        current["frontier"] = min(live) if live else float("inf")

    def stage_open(j):
        """Staged scheduling: every GPU job of an earlier stage is finished."""
        return not staged or jobs[j].stage <= current["frontier"]

    def ready(j):
        if status[j] != "pending" or not stage_open(j):
            return False
        if jobs[j].kind == "collect":   # collects whatever finished, even if some jobs failed
            return all(status.get(d, "done") in ("done", "failed", "skipped") for d in jobs[j].deps)
        return all(status.get(d, "done") == "done" for d in jobs[j].deps)

    def blocked(j):
        return jobs[j].kind != "collect" and any(status.get(d) in ("failed", "skipped") for d in jobs[j].deps)

    def release(r: Running):
        with ledger:   # under the mutex: another scheduler never sees "not running" and "not done" in between
            for path in r.locks + [os.path.join(r.job.out_dir, RUNNING_FILE)]:
                try:
                    os.remove(path)
                except OSError:
                    pass

    while True:
        # reap
        for j, r in list(running.items()):
            rc = r.proc.poll()
            if rc is None:
                continue
            r.log.close()
            release(r)
            del running[j]
            mins = (time.time() - r.start) / 60
            if rc == 0 and r.job.is_done():
                status[j] = "done"
                print_fn(f"[ok]    {j} ({mins:.1f} min)")
                drop_stale_archives(r.job, print_fn)
            elif tries[j] <= max_retries:
                status[j] = "pending"
                print_fn(f"[retry] {j} exited {rc} ({mins:.1f} min), log {log_dir}/{j.replace('/', '__')}.log")
            else:
                status[j] = "failed"
                print_fn(f"[FAIL]  {j} exited {rc}; log {log_dir}/{j.replace('/', '__')}.log")
        # jobs finished by another scheduler
        for j in jobs:
            if status[j] == "pending" and jobs[j].kind != "collect" and jobs[j].is_done():
                status[j] = "done"
                print_fn(f"[done]  {j} (finished by another run_plan)")
                drop_stale_archives(jobs[j], print_fn)
        # propagate failures
        changed = True
        while changed:
            changed = False
            for j in jobs:
                if status[j] == "pending" and blocked(j):
                    status[j], changed = "skipped", True
                    print_fn(f"[skip]  {j} (a dependency failed)")
        # announce stage changes (staged scheduling)
        update_frontier()
        if staged:
            now = current["frontier"] if current["frontier"] != float("inf") else None
            if now != current["stage"] and now is not None:
                current["stage"] = now
                n = sum(1 for j in jobs if jobs[j].stage == now and jobs[j].gpus and status[j] == "pending")
                print_fn(f"[stage] {now}: {STAGES.get(now, '')} ({n} GPU job(s) on GPUs {gpus})")
        # launch
        for j in sorted([j for j in jobs if ready(j)], key=lambda j: (jobs[j].stage, -jobs[j].priority)):
            job = jobs[j]
            share = job.units / slots_per_gpu if job.gpus else 0.0
            with ledger:   # check + claim atomically w.r.t. every other scheduler using this lock dir
                if job.kind != "collect" and job.is_done():
                    status[j] = "done"
                    print_fn(f"[done]  {j} (finished by another run_plan)")
                    drop_stale_archives(job, print_fn)
                    continue
                if running_elsewhere(job):
                    if j not in waiting_note:
                        waiting_note.add(j)
                        print_fn(f"[wait]  {j} is running in another run_plan; waiting for its DONE.json")
                    continue
                chosen = []
                if job.gpus:
                    use = ledger.used()
                    free = {g: 1.0 - use.get(g, 0.0) for g in gpus}
                    # while whole-GPU jobs (alignment) still wait: pack small jobs onto partially used GPUs and
                    # keep whole GPUs free; otherwise spread them over the emptiest GPUs (no GPU left idle)
                    whole_waiting = any(status[k] == "pending" and jobs[k].gpus and jobs[k].units >= slots_per_gpu
                                        and k != j and stage_open(k) for k in jobs) and share < 1.0
                    cands = sorted([g for g in gpus if free[g] + 1e-6 >= share],
                                   key=lambda g: free[g] if whole_waiting else -free[g])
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
                    env["OTMOE_GPU_SHARE"] = f"{share:.4f}"   # memory cap of the job (utils/memory.py)
                log = open(os.path.join(log_dir, j.replace("/", "__") + ".log"), "a", encoding="utf-8")
                log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} GPUs {chosen}\n{shlex.join(cmd)}\n\n")
                log.flush()
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                locks = [ledger.claim(g, share, proc.pid, j) for g in chosen]
                with open(os.path.join(job.out_dir, RUNNING_FILE), "w", encoding="utf-8") as f:
                    json.dump({"pid": proc.pid, "host": socket.gethostname(), "gpus": chosen}, f)
            tries[j] += 1
            status[j] = "running"
            running[j] = Running(job, proc, chosen, log, locks)
            print_fn(f"[start] {j} on GPU {chosen}")
        if time.time() - last_beat > HEARTBEAT_S:   # keep RUNNING.json fresh for schedulers on other hosts
            last_beat = time.time()
            for r in running.values():
                try:
                    os.utime(os.path.join(r.job.out_dir, RUNNING_FILE))
                except OSError:
                    pass
        if not running and not any(ready(j) for j in jobs):
            break
        time.sleep(poll)
    return status
