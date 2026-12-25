#!/usr/bin/env python3
"""Run a whole experiment plan (all arms x tasks x seeds) on the GPUs of one machine.

    python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml --dry_run      # show the job graph
    python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml                # run / resume
    python scripts/run_plan.py --plan ... --only 'align/*'                              # a subset (+ its deps)
    python scripts/run_plan.py --plan ... --gpus 0,1,2,3 --slots_per_gpu 2
    python scripts/run_plan.py --plan ... --arms afp,nested_otmoe --tasks xnli,squad   # a slice of the plan
    python scripts/run_plan.py --plan ... --exclude 'zeroshot/*' 'zsselect/*'               # drop jobs (+ dependents)

Stages run one after the other (default): 1 alignment -> 2 representation + diagnostics -> 3 XTREME fine-tuning
+ evaluation -> 4 zero-shot benchmarks -> 5 final collect. A stage starts when every GPU job of the previous ones
has finished; inside a stage the jobs are queued and started as soon as their dependencies are done and a GPU share
is free (alignment: a whole GPU; other jobs: 1/slots_per_gpu), so they run in parallel on all GPUs.
    python scripts/run_plan.py --plan ... --stages 1          # only stage 1 (later: --stages 2,3 ...)
    python scripts/run_plan.py --plan ... --no_stage_barrier  # dependency-only scheduling (stages overlap)
 Several run_plan.py processes on one machine share the GPUs through lock files
(OTMOE_LOCK_DIR, default <tmp>/otmoe_gpu_locks): e.g. an ablation plan started next to the main plan only uses
what is free, and a second process of the SAME plan on other GPUs splits the queue with the first (a job running
in one is never started by the other).

Restarting the same command resumes: jobs with <out_dir>/DONE.json are skipped. Logs: <run_dir>/logs/.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from otmoe.pipeline import (build_jobs, exclude_jobs, load_plan, purge_stale, schedule, select_jobs,  # noqa: E402
                            stale_jobs, trained_arms)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", required=True)
    p.add_argument("--gpus", default=None, help="comma list (default: plan gpus, else all visible)")
    p.add_argument("--slots_per_gpu", type=int, default=None, help="concurrent evaluation/fine-tuning jobs per GPU")
    p.add_argument("--seeds", default=None, help="comma list overriding the plan seeds")
    p.add_argument("--only", nargs="*", default=None, help="glob patterns over job ids, e.g. 'ft/*/xnli/*'")
    p.add_argument("--exclude", nargs="*", default=None, help="glob patterns of jobs to drop (with their dependents)")
    p.add_argument("--arms", default=None, help="comma list: keep only these arms (trained, variants, inference); "
                                                 "'none' is always kept")
    p.add_argument("--tasks", default=None, help="comma list overriding the plan's XTREME tasks")
    p.add_argument("--benchmarks", default=None, help="comma list overriding the plan's zero-shot benchmarks")
    p.add_argument("--lock_dir", default=None, help="GPU lock directory shared by run_plan processes "
                                                     "(default $OTMOE_LOCK_DIR or <tmp>/otmoe_gpu_locks)")
    p.add_argument("--stages", default=None, help="comma list of stages to run (1 align, 2 represent/diag, "
                                                   "3 XTREME, 4 zero-shot, 5 collect); earlier stages must be done")
    p.add_argument("--no_stage_barrier", action="store_true",
                   help="let stages overlap (a job starts as soon as its own dependencies are done)")
    p.add_argument("--no_hub", action="store_true", help="debug: keep aligned adapters local (no Hub push)")
    p.add_argument("--max_retries", type=int, default=1)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--purge_stale", "--archive_stale", dest="purge_stale", action="store_true",
                   help="ERASE every result of the finished jobs that no longer match the alignment budget or "
                        "measurement protocol (and of the jobs built on them) so that they run again from scratch: "
                        "their local dirs, the Hub model repos of their adapters, their raw files and the "
                        "aggregates in the results repo (history squashed). Nothing of the old run is kept. "
                        "(--archive_stale is an old name of this flag.)")
    p.add_argument("--allow_stale", action="store_true",
                   help="keep finished jobs with another alignment budget (NOT comparable; for inspection only)")
    a = p.parse_args(argv)

    plan = load_plan(a.plan)
    if a.seeds:
        plan["seeds"] = [int(s) for s in a.seeds.split(",")]
    if a.slots_per_gpu:
        plan["slots_per_gpu"] = a.slots_per_gpu
    if a.tasks:
        plan["tasks"] = a.tasks.split(",")
    if a.benchmarks:
        plan["zeroshot_benchmarks"] = a.benchmarks.split(",")
    # the baseline pool of the plan (before any --arms slice): collect_and_analyze.py ignores results of other arms
    pool = ["none"] + list(plan["arms"].get("trained", [])) + list(plan.get("variants") or {}) + \
        list(plan["arms"].get("inference", []))
    if a.arms:
        keep = set(a.arms.split(","))
        known = set(plan["arms"].get("trained", [])) | set(plan.get("variants") or {}) | \
            set(plan["arms"].get("inference", [])) | {"none"}
        if keep - known:
            sys.exit(f"unknown arms {sorted(keep - known)}; plan has {sorted(known)}")
        plan["arms"] = {k: [x for x in v if x in keep] for k, v in plan["arms"].items()}
        plan["variants"] = {k: v for k, v in (plan.get("variants") or {}).items() if k in keep}
    use_hub = not a.no_hub
    if use_hub and str(plan["hub"].get("namespace", "CHANGE_ME")) in ("CHANGE_ME", "None", ""):
        sys.exit("set hub.namespace in the plan (your HF user/org), or pass --no_hub")
    if a.gpus:
        gpus = [int(g) for g in a.gpus.split(",")]
    elif plan.get("gpus"):
        gpus = list(plan["gpus"])
    else:
        try:
            import torch

            gpus = list(range(torch.cuda.device_count()))
        except Exception:  # noqa: BLE001
            gpus = []
    if not gpus and not a.dry_run:
        sys.exit("no GPU found")
    if plan["align_gpus"] > max(1, len(gpus)) and not a.dry_run:
        sys.exit(f"align_gpus={plan['align_gpus']} > {len(gpus)} GPUs")
    if plan["align_global_batch"] % plan["align_gpus"]:
        sys.exit("align_global_batch must be divisible by align_gpus")

    all_jobs = build_jobs(plan, use_hub)
    stale = stale_jobs(all_jobs)
    if stale and not a.allow_stale:
        for j, why in sorted(stale.items(), key=lambda x: (all_jobs[x[0]].stage, x[0])):
            print(f"[stale] {j}: {why}")
        if not a.purge_stale:
            sys.exit(f"{len(stale)} job(s) do not match the current alignment budget or measurement protocol (listed "
                     "above) and are not comparable with the jobs run now. Re-run with --purge_stale to ERASE their "
                     "results (local, Hub adapters, results repo) and run them again (or --allow_stale to keep them, "
                     "not recommended).")
        if not a.dry_run:
            token = None
            if use_hub:
                from otmoe.utils.common import load_hf_token
                token = load_hf_token(".env", None)
            results_repo = plan["hub"].get("results_repo") or (
                f"{plan['hub']['namespace']}/otmoe-results" if use_hub else None)
            purge_stale(all_jobs, stale, results_repo, plan["tag"], token)
            print(f"[stale] {len(stale)} job(s) erased; they will run again from scratch")
        else:   # dry run: nothing is deleted, but show the plan as it will run (stale jobs pending)
            for j in stale:
                all_jobs[j].pretend_pending = True
            print(f"[stale] dry run: the results of {len(stale)} job(s) would be ERASED (local dirs, Hub adapter "
                  "repos, results-repo files) and the jobs run again")
    jobs = exclude_jobs(select_jobs(all_jobs, a.only), a.exclude)
    if a.stages:
        want = {int(x) for x in a.stages.split(",")}
        kept = {j: job for j, job in jobs.items() if job.stage in want}
        # a job whose dependency belongs to a stage not run now needs that dependency already done
        missing = {j: [d for d in job.deps if d not in kept and d in jobs and not jobs[d].is_done()]
                   for j, job in kept.items()}
        missing = {j: m for j, m in missing.items() if m and kept[j].kind != "collect"}
        if missing:
            print(f"[skip] {len(missing)} job(s) need unfinished jobs of other stages, e.g. "
                  f"{next(iter(missing))} <- {missing[next(iter(missing))][:3]}")
        jobs = exclude_jobs(kept, list(missing))
        for job in jobs.values():
            job.deps = [d for d in job.deps if d in jobs]
    if not a.dry_run:   # arm -> alignment method, read by collect_and_analyze.py (variants = ablations)
        os.makedirs(plan["run_dir"], exist_ok=True)
        path = os.path.join(plan["run_dir"], "arms.json")
        arms = json.load(open(path)) if os.path.exists(path) else {}
        arms.update({k: v["method"] for k, v in trained_arms(plan).items()})
        with open(path, "w") as f:
            json.dump(arms, f, indent=1)
        protocol = {"align_set": plan["align_set"], "arms": pool}
        man = os.path.splitext(plan["align_set"])[0] + ".manifest.json"
        if os.path.exists(man):   # language set of the shared alignment set: declared language sets of the analysis
            with open(man) as f:
                m = json.load(f)
            protocol.update({"sha256_16": m.get("sha256_16"), "align_languages": m["languages"]})
        with open(os.path.join(plan["run_dir"], "protocol.json"), "w") as f:
            json.dump(protocol, f, indent=1)
    log_dir = os.path.join(plan["run_dir"], "logs")
    print(f"plan {a.plan}: {len(jobs)} jobs, GPUs {gpus}, {plan['slots_per_gpu']} slot(s)/GPU, seeds {plan['seeds']}")
    t0 = time.time()
    staged = not a.no_stage_barrier and plan.get("staged", True)
    status = schedule(jobs, gpus, plan["slots_per_gpu"], log_dir, dry_run=a.dry_run, max_retries=a.max_retries,
                      lock_dir=a.lock_dir, staged=staged)
    if a.dry_run:
        return
    bad = sorted(j for j, s in status.items() if s in ("failed", "skipped"))
    print(f"finished in {(time.time() - t0) / 3600:.2f} h; "
          f"{sum(s == 'done' for s in status.values())}/{len(status)} done")
    if bad:
        print("not done: " + ", ".join(bad))
        sys.exit(1)


if __name__ == "__main__":
    main()
