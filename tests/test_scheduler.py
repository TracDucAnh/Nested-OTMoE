"""Scheduler: queueing on N GPUs, shared GPU ledger between run_plan processes, no job run twice."""

import json
import os
import sys
import threading
from collections import defaultdict

import pytest

from otmoe.pipeline import Job, exclude_jobs, schedule

WORKER = r"""
import json, os, sys, time
out, events, share = sys.argv[1], sys.argv[2], float(sys.argv[3])
gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "")
with open(events, "a") as f:
    f.write(json.dumps({"job": out, "ev": "start", "t": time.time(), "gpus": gpus, "share": share}) + "\n")
time.sleep(0.4)
with open(events, "a") as f:
    f.write(json.dumps({"job": out, "ev": "end", "t": time.time(), "gpus": gpus, "share": share}) + "\n")
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "DONE.json"), "w").write("{}")
"""


def make_jobs(root, events, slots):
    jobs = {}

    def add(jid, deps, units, gpus=1):
        out = os.path.join(root, jid)
        jobs[jid] = Job(jid, jid.split("/")[0], out, deps,
                        lambda out=out, units=units: [sys.executable, "-c", WORKER, out, events, str(units / slots)],
                        gpus=gpus, units=units, priority=100 if jid.startswith("align") else 10)
    for a in ("a1", "a2", "a3", "a4"):
        add(f"align/{a}", [], slots)
        for t in ("x", "y"):
            add(f"ft/{a}/{t}", [f"align/{a}"], 1)
    for t in ("x", "y", "z"):
        add(f"ft/none/{t}", [], 1)
    return jobs


def check_capacity(events_path):
    evs = [json.loads(l) for l in open(events_path)]
    starts = defaultdict(int)
    for e in evs:
        if e["ev"] == "start":
            starts[e["job"]] += 1
    timeline = sorted(evs, key=lambda e: (e["t"], e["ev"] == "start"))   # ends before starts at equal times
    use = defaultdict(float)
    peak = defaultdict(float)
    for e in timeline:
        for g in e["gpus"].split(","):
            use[g] += e["share"] if e["ev"] == "start" else -e["share"]
            peak[g] = max(peak[g], use[g])
    return starts, peak


@pytest.mark.parametrize("n_gpus,slots", [(1, 1), (2, 2), (3, 2), (4, 1), (6, 2), (8, 2)])
def test_queue_on_any_number_of_gpus(tmp_path, n_gpus, slots):
    """Whatever the GPU count: every job runs once, no GPU over capacity, all GPUs used when there is work."""
    events = str(tmp_path / "events.jsonl")
    jobs = make_jobs(str(tmp_path / "run"), events, slots=slots)
    st = schedule(jobs, list(range(n_gpus)), slots, str(tmp_path / "logs"), poll=0.05,
                  lock_dir=str(tmp_path / "locks"), print_fn=lambda *_: None)
    assert all(v == "done" for v in st.values())
    starts, peak = check_capacity(events)
    assert set(starts.values()) == {1} and len(starts) == len(jobs)
    assert max(peak.values()) <= 1.0 + 1e-6
    assert set(peak) == {str(g) for g in range(n_gpus)}            # 11 jobs > GPUs: every GPU gets work
    assert not os.listdir(tmp_path / "locks") or os.listdir(tmp_path / "locks") == [".mutex"]


def test_two_schedulers_share_gpus_and_queue(tmp_path):
    """Two run_plan processes of the same plan on overlapping GPUs: capacity respected, every job runs once."""
    events = str(tmp_path / "events.jsonl")
    lock = str(tmp_path / "locks")
    results = {}

    def run(name, gpus):
        jobs = make_jobs(str(tmp_path / "run"), events, slots=2)
        results[name] = schedule(jobs, gpus, 2, str(tmp_path / f"logs_{name}"), poll=0.05, lock_dir=lock,
                                 print_fn=lambda *_: None)
    threads = [threading.Thread(target=run, args=("A", [0, 1])), threading.Thread(target=run, args=("B", [1, 2]))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert all(v == "done" for r in results.values() for v in r.values())
    starts, peak = check_capacity(events)
    assert set(starts.values()) == {1}, {k: v for k, v in starts.items() if v != 1}   # no job ran twice
    assert max(peak.values()) <= 1.0 + 1e-6


def test_exclude_drops_dependents(tmp_path):
    jobs = make_jobs(str(tmp_path), str(tmp_path / "e"), 2)
    jobs["collect"] = Job("collect", "collect", str(tmp_path / "c"), list(jobs), lambda: [], gpus=0, units=0)
    kept = exclude_jobs(jobs, ["align/a1"])
    assert "ft/a1/x" not in kept and "ft/a2/x" in kept and "collect" in kept
    assert "align/a1" not in kept["collect"].deps


def test_variants_and_slicing(tmp_path):
    """Plan variants = extra trained arms (method + flags); run_plan --arms / --tasks slice the plan."""
    import subprocess

    import yaml

    from otmoe.pipeline import build_jobs, load_plan

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plan = load_plan(os.path.join(root, "configs", "plans", "small_granite3b.yaml"))
    plan["variants"] = {"nested_otmoe_lot05": {"method": "nested_otmoe", "align": {"lambda_ot": 0.5}},
                        "afp_t01": {"method": "afp", "align": ["--afp_temperature", "0.1"]}}
    jobs = build_jobs(plan, use_hub=False)
    c = jobs["align/nested_otmoe_lot05/s42"].build()
    assert c[c.index("--method") + 1] == "nested_otmoe" and c[c.index("--lambda_ot") + 1] == "0.5"
    assert "ft/nested_otmoe_lot05/xnli/s42" in jobs and "zeroshot/afp_t01/s42" in jobs
    assert "diag/nested_otmoe_lot05/s42" not in jobs

    plan["run_dir"] = str(tmp_path / "run")
    plan["hub"]["namespace"] = None
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(plan))
    r = subprocess.run([sys.executable, "scripts/run_plan.py", "--plan", str(path), "--no_hub", "--dry_run",
                        "--arms", "nested_otmoe_lot05,router_steering", "--tasks", "xnli"],
                       cwd=root, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=os.path.join(root, "src")))
    assert r.returncode == 0, r.stderr
    ids = [l.split()[1] for l in r.stdout.splitlines() if l.startswith("[todo]")]
    assert "align/nested_otmoe_lot05/s42" in ids and "ft/none/xnli/s42" in ids and "ftint/router_steering/xnli/s42" in ids
    assert not any(i.startswith("align/afp") or "/pawsx/" in i or "incline" in i for i in ids)


@pytest.mark.parametrize("n_gpus", [2, 3])
def test_staged_scheduling_runs_stage_by_stage(tmp_path, n_gpus):
    """Default: a stage starts only after every GPU job of earlier stages ended; inside a stage, all GPUs are used."""
    events = str(tmp_path / "events.jsonl")
    jobs = make_jobs(str(tmp_path / "run"), events, slots=2)
    for t in ("p", "q", "r"):     # stage-4 jobs without dependencies: would start early without the barrier
        out = str(tmp_path / "run" / f"zeroshot_{t}")
        jobs[f"zeroshot/{t}"] = Job(f"zeroshot/{t}", "zeroshot", out, [],
                                    lambda out=out: [sys.executable, "-c", WORKER, out, events, "0.5"], units=1)
    st = schedule(jobs, list(range(n_gpus)), 2, str(tmp_path / "logs"), poll=0.05, lock_dir=str(tmp_path / "locks"),
                  print_fn=lambda *_: None)
    assert all(v == "done" for v in st.values())
    evs = [json.loads(l) for l in open(events)]
    by_job = {jobs[j].out_dir: jobs[j].stage for j in jobs}
    start = defaultdict(list)
    end = defaultdict(list)
    for e in evs:
        (start if e["ev"] == "start" else end)[by_job[e["job"]]].append(e["t"])
    stages = sorted(start)
    assert stages == [1, 3, 4]
    for a, b in zip(stages, stages[1:]):
        assert max(end[a]) <= min(start[b]) + 1e-3, (a, b)
    _, peak = check_capacity(events)
    assert set(peak) == {str(g) for g in range(n_gpus)} and max(peak.values()) <= 1.0 + 1e-6


def test_without_barrier_stages_overlap(tmp_path):
    events = str(tmp_path / "events.jsonl")
    jobs = make_jobs(str(tmp_path / "run"), events, slots=2)
    schedule(jobs, [0, 1, 2], 2, str(tmp_path / "logs"), poll=0.05, lock_dir=str(tmp_path / "locks"),
             print_fn=lambda *_: None, staged=False)
    evs = [json.loads(l) for l in open(events)]
    stage = {jobs[j].out_dir: jobs[j].stage for j in jobs}
    last_align_end = max(e["t"] for e in evs if e["ev"] == "end" and stage[e["job"]] == 1)
    first_ft_start = min(e["t"] for e in evs if e["ev"] == "start" and stage[e["job"]] == 3)
    assert first_ft_start < last_align_end          # ft/none/* overlaps the last alignment job


def test_stale_budget_detected_and_archived(tmp_path):
    """A finished align job trained with another budget (5 epochs, the protocol now says 3) and everything built on
    its adapter are reported; run_plan stops, --purge_stale erases them so that they run again."""
    import subprocess

    import yaml

    from otmoe.pipeline import build_jobs, load_plan, stale_jobs

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plan = load_plan(os.path.join(root, "configs", "plans", "small_granite3b.yaml"))
    plan["run_dir"] = str(tmp_path / "run")
    plan["hub"]["namespace"] = None
    jobs = build_jobs(plan, use_hub=False)
    with open(os.path.join(root, plan["align_config"])) as f:
        align_cfg = yaml.safe_load(f)
    epochs = align_cfg["num_train_epochs"]

    def finish(jid, cfg=None):
        d = jobs[jid].out_dir
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "DONE.json"), "w") as f:
            json.dump({"adapter_local": os.path.join(d, "final"), "adapter_hub": None}, f)
        if cfg is not None:
            c = jobs[jid].build()
            used = {"num_train_epochs": epochs, "learning_rate": 2e-4, "seed": 42,
                    "align_batch_size": int(c[c.index("--align_batch_size") + 1]), **cfg}
            with open(os.path.join(d, "config.yaml"), "w") as f:
                yaml.safe_dump(used, f)

    finish("align/cpt/s42", {"num_train_epochs": epochs + 2})       # old budget
    finish("ft/cpt/xnli/s42")                                       # built on the old adapter
    finish("align/afp/s42", {k: align_cfg[k] for k in ("afp_pooling", "afp_change_prob")})   # current budget
    finish("ft/afp/xnli/s42")
    stale = stale_jobs(jobs)
    assert set(stale) == {"align/cpt/s42", "ft/cpt/xnli/s42"}, stale
    assert "num_train_epochs" in stale["align/cpt/s42"]

    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(plan))
    env = dict(os.environ, PYTHONPATH=os.path.join(root, "src"))
    run = lambda *extra: subprocess.run([sys.executable, "scripts/run_plan.py", "--plan", str(path), "--no_hub",
                                         "--dry_run", *extra], cwd=root, capture_output=True, text=True, env=env)
    r = run()
    assert r.returncode != 0 and "[stale] align/cpt/s42" in r.stdout and "--purge_stale" in r.stderr
    r = run("--purge_stale", "--arms", "cpt", "--tasks", "xnli")
    assert r.returncode == 0, r.stderr
    assert os.path.exists(jobs["align/cpt/s42"].done_path)         # dry run: nothing deleted
    todo = [l.split()[1] for l in r.stdout.splitlines() if l.startswith("[todo]")]
    assert "align/cpt/s42" in todo and "ft/cpt/xnli/s42" in todo     # ...but listed as they will run again
    assert "align/afp/s42" not in todo                                # current budget: kept


def test_old_results_of_a_stale_job_are_deleted_once_it_finished_again(tmp_path):
    """--archive_stale keeps the old run as <dir>.stale-<time> until the re-run is done; then only the new stays."""
    from otmoe.pipeline import Job, drop_stale_archives

    out = tmp_path / "represent" / "afp" / "s42"
    old = tmp_path / "represent" / "afp" / "s42.stale-20261225-100000"
    old.mkdir(parents=True)
    (old / "results.json").write_text("{}")
    other = tmp_path / "represent" / "afp" / "s420.stale-20261225-100000"   # another job's archive: untouched
    other.mkdir()
    job = Job("represent/afp/s42", "represent", str(out), [], lambda: ["true"])
    assert drop_stale_archives(job) == [] and old.exists()          # re-run not finished: old results kept
    out.mkdir()
    (out / "DONE.json").write_text(json.dumps({"ok": True}))
    assert drop_stale_archives(job) == [str(old)]
    assert not old.exists() and out.exists() and other.exists()


def test_purge_erases_the_old_run_completely(tmp_path):
    """Clean-experiment rule: a job decided to run again keeps nothing of its old run (no .stale-* archive)."""
    from otmoe.pipeline import Job, purge_stale

    out = tmp_path / "align" / "afp" / "s42"
    (out / "final").mkdir(parents=True)
    (out / "DONE.json").write_text("{}")
    old = tmp_path / "align" / "afp" / "s42.stale-20261225-100000"
    old.mkdir()
    keep = tmp_path / "align" / "sara" / "s42"
    keep.mkdir(parents=True)
    jobs = {"align/afp/s42": Job("align/afp/s42", "align", str(out), [], lambda: ["true"]),
            "align/sara/s42": Job("align/sara/s42", "align", str(keep), [], lambda: ["true"])}
    removed = purge_stale(jobs, {"align/afp/s42": "afp_pooling mean != last"})
    assert set(removed) == {str(out), str(old)}
    assert not out.exists() and not old.exists() and keep.exists()
