#!/usr/bin/env python3
"""Run a whole experiment plan (all arms x tasks x seeds) on the GPUs of one machine.

    python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml --dry_run      # show the job graph
    python scripts/run_plan.py --plan configs/plans/small_granite3b.yaml                # run / resume
    python scripts/run_plan.py --plan ... --only 'align/*'                              # a subset (+ its deps)
    python scripts/run_plan.py --plan ... --gpus 0,1,2,3 --slots_per_gpu 2

Restarting the same command resumes: jobs with <out_dir>/DONE.json are skipped. Logs: <run_dir>/logs/.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from otmoe.pipeline import build_jobs, load_plan, schedule, select_jobs  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", required=True)
    p.add_argument("--gpus", default=None, help="comma list (default: plan gpus, else all visible)")
    p.add_argument("--slots_per_gpu", type=int, default=None, help="concurrent evaluation/fine-tuning jobs per GPU")
    p.add_argument("--seeds", default=None, help="comma list overriding the plan seeds")
    p.add_argument("--only", nargs="*", default=None, help="glob patterns over job ids, e.g. 'ft/*/xnli/*'")
    p.add_argument("--no_hub", action="store_true", help="debug: keep aligned adapters local (no Hub push)")
    p.add_argument("--max_retries", type=int, default=1)
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args(argv)

    plan = load_plan(a.plan)
    if a.seeds:
        plan["seeds"] = [int(s) for s in a.seeds.split(",")]
    if a.slots_per_gpu:
        plan["slots_per_gpu"] = a.slots_per_gpu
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

    jobs = select_jobs(build_jobs(plan, use_hub), a.only)
    log_dir = os.path.join(plan["run_dir"], "logs")
    print(f"plan {a.plan}: {len(jobs)} jobs, GPUs {gpus}, {plan['slots_per_gpu']} slot(s)/GPU, seeds {plan['seeds']}")
    t0 = time.time()
    status = schedule(jobs, gpus, plan["slots_per_gpu"], log_dir, dry_run=a.dry_run, max_retries=a.max_retries)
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
