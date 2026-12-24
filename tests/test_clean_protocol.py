"""End-to-end smoke test of the clean protocol on tiny random MoE models (CPU, a few minutes).

    pytest -q tests/test_clean_protocol.py
"""

import json
import os
import subprocess
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _align(c, method, model, out):
    import align

    align.main(["--config", c["align_cfg"], "--method", method, "--model_name_or_path", model, "--align_set",
                c["align_set"], "--output_dir", out, "--device", "cpu"])
    done = json.load(open(os.path.join(out, "DONE.json")))
    assert os.path.exists(os.path.join(done["adapter_local"], "adapter_config.json"))
    return done


def test_alignment_set_is_shared_and_deterministic(clean, tiny):
    from otmoe.align.data import build_alignment_set, load_alignment_set

    a = load_alignment_set(clean["align_set"])
    b = build_alignment_set(os.path.join(tiny["data"], "processed_alignment"), ["flores", "ntrex", "ted"],
                            ["eng_Latn", "deu_Latn", "fra_Latn", "vie_Latn", "zho_Hans"], 6, 42)
    assert a["manifest"]["sha256_16"] == b["manifest"]["sha256_16"]
    assert all(t != "eng_Latn" for _, t in a["items"])


@pytest.mark.parametrize("method", ["cpt", "afp", "sara", "router_align", "hidden_ot", "nested_otmoe", "nested_otmoe_en"])
def test_every_alignment_arm_runs(clean, method):
    _align(clean, method, clean["model"], os.path.join(clean["root"], "align", method))


def test_nested_resume_keeps_the_anchor_mixture(clean):
    """A resumed Nested-OTMoE run reuses the mixture it trained with (no re-discovery on the half-trained model)."""
    import align

    out = os.path.join(clean["root"], "align", "nested_resume")
    args = ["--config", clean["align_cfg"], "--method", "nested_otmoe", "--model_name_or_path", clean["model"],
            "--align_set", clean["align_set"], "--output_dir", out, "--device", "cpu",
            "--resume_from_checkpoint", "auto"]
    align.main(args)
    init = os.path.join(out, "mixture", "mixture_initial.json")
    before = (os.path.getmtime(init), open(init).read())
    os.remove(os.path.join(out, "DONE.json"))
    align.main(args)                                   # resumes from the last checkpoint
    assert (os.path.getmtime(init), open(init).read()) == before
    budget = json.load(open(os.path.join(out, "DONE.json")))["budget"]
    assert budget["protocol_deviation"] is False and budget["configured_micro_batch_size"] == 2


def test_granite_fused_experts_align_and_finetune(clean):
    import finetune_eval

    from otmoe.modeling import load_backbone

    out = os.path.join(clean["root"], "granite_align")
    done = _align(clean, "afp", clean["granite"], out)
    # merged backbone differs from the base model (the adapter touched attention + fused experts)
    import torch

    base = load_backbone(clean["granite"], None, "float32")
    merged = load_backbone(clean["granite"], done["adapter_local"], "float32")
    diff = max((p1 - p2).abs().max().item() for (n1, p1), (n2, p2) in
               zip(base.named_parameters(), merged.named_parameters()) if "input_linear" in n1)
    assert diff > 0
    del base, merged
    torch.manual_seed(0)
    ft = os.path.join(clean["root"], "granite_ft")
    finetune_eval.main(["--task", "xnli", "--model", clean["granite"], "--init_adapter", done["adapter_local"],
                        "--config", clean["ft_cfg"], "--data_dir", clean["xtreme"], "--out_dir", ft,
                        "--dtype", "float32", "--align_set", clean["align_set"]])
    res = json.load(open(os.path.join(ft, "results.json")))
    assert set(res["tests"]["xnli"]) == {"en", "de", "fr", "vi", "zh"}


def test_full_plan_on_cpu(clean):
    """run_plan.py: align -> represent / zero-shot / fine-tune -> select -> interventions -> collect."""
    run = os.path.join(clean["root"], "run")
    x = clean["xtreme"]
    zs = ["--xtreme_dir", x, "--mmmlu_dir", os.path.join(clean["root"], "mmmlu"),
          "--mmlu_en", os.path.join(clean["root"], "mmlu_en.json"),
          "--mmlu_en_dev", os.path.join(clean["root"], "mmlu_en_dev.json"), "--dtype", "float32", "--batch_size", "4"]
    plan = {"tag": "tiny", "model": clean["model"], "run_dir": run, "seeds": [42], "gpus": [0], "slots_per_gpu": 4,
            "align_gpus": 1, "align_global_batch": 4, "align_config": clean["align_cfg"],
            "finetune_config": clean["ft_cfg"], "align_set": clean["align_set"], "hub": {"namespace": None},
            "arms": {"trained": ["afp", "nested_otmoe"], "inference": ["router_steering", "incline"]},
            "tasks": ["xnli", "udpos", "squad"],
            "extra": {"align": ["--device", "cpu"],
                      "finetune": ["--data_dir", x, "--dtype", "float32"],
                      "represent": ["--data_dir", x, "--dtype", "float32", "--viz_langs", "de", "fr", "zh",
                                    "--viz_n", "10"],
                      "diagnose": ["--dtype", "float32", "--n_per_lang", "4", "--sample_langs", "vi", "zh"],
                      "zeroshot": zs}}
    path = os.path.join(clean["root"], "plan.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(plan, f)
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    dry = subprocess.run([sys.executable, "scripts/run_plan.py", "--plan", path, "--no_hub", "--dry_run"],
                         cwd=ROOT, env=env, capture_output=True, text=True)
    assert dry.returncode == 0, dry.stderr
    assert "ftint/incline/xnli/s42" in dry.stdout and "ftint/incline/udpos/s42" not in dry.stdout
    # leftovers of an old run: an arm removed from the pool and an archived (stale) job -> both ignored by collect
    for d in ("zeroshot/midalign/s42", "zeroshot/afp/s42.stale-20260101-000000"):
        os.makedirs(os.path.join(run, d), exist_ok=True)
        with open(os.path.join(run, d, "results.json"), "w") as f:
            json.dump({"benchmarks": {"xcopa": {"vi": {"accuracy": 99.0}}}}, f)
    r = subprocess.run([sys.executable, "scripts/run_plan.py", "--plan", path, "--no_hub", "--max_retries", "0"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    logs = os.path.join(run, "logs")
    if r.returncode != 0:
        tails = ""
        for name in sorted(os.listdir(logs)):
            txt = open(os.path.join(logs, name)).read()
            if "Traceback" in txt:
                tails += f"\n===== {name}\n" + txt[-3000:]
        pytest.fail(r.stdout[-3000:] + r.stderr[-3000:] + tails)
    an = os.path.join(run, "analysis")
    summary = json.load(open(os.path.join(an, "tables", "summary.json")))
    assert summary["xtreme"]["nested_otmoe"]["xnli"][0] is not None
    assert summary["xtreme"]["incline"]["xnli"][0] is not None
    assert summary["xtreme"]["incline"]["udpos"][0] is None            # not applicable (last-token method)
    assert summary["zeroshot"]["router_steering"]["xcopa"][0] is not None
    # pre-declared language sets: XCOPA ht is outside the alignment set -> not in the main score, reported apart
    assert summary["declared_languages"]["xcopa"] == ["vi", "zh"] and summary["unseen_languages"]["xcopa"] == ["ht"]
    assert "ht" in summary["not_applicable"]["incline|xcopa"]          # INCLINE not applied -> N/A, not backbone
    assert summary["unseen_scores"]["xcopa"]["incline"]["ht"] is None
    assert summary["unseen_scores"]["xcopa"]["nested_otmoe"]["ht"] is not None
    assert summary["align_budget"]["nested_otmoe/s42"]["optimizer_steps"] > 0
    sig = summary["significance"]["xnli"]["nested_otmoe_vs_none"]
    assert set(sig) >= {"diff", "p", "ci95", "per_seed", "seeds"}
    assert summary["representation"]["afp"]["tatoeba"][0] is not None
    assert "midalign" not in summary["zeroshot"] and "midalign" not in summary["xtreme"]
    assert "xnli" in summary["significance"]
    for f in ("README.md", "tables/report.md", "tables/tables.tex", "tables/results_tidy.csv",
              "figures/main/xtreme_by_dataset.png", "figures/main/gain_by_language_xnli.png",
              "figures/representation/tsne_de-fr-zh.png", "figures/representation/alignment_uniformity.png",
              "figures/representation/routing_divergence_by_layer.png",
              "figures/training/align_curves_nested_otmoe.png", "figures/training/finetune_dev_curves.png",
              "figures/nested_otmoe/macro_anchor_weights.png", "figures/nested_otmoe/sample_ot_plan_zh.png",
              "figures/nested_otmoe/micro_ot_per_language.png"):
        assert os.path.exists(os.path.join(an, f)), f
    assert os.path.exists(os.path.join(run, "analysis_represent", "figures", "representation",
                                       "tsne_de-fr-zh.png"))   # stage-2 analysis (pushed early when Hub is on)
    assert "geometry" in summary and "nested_otmoe" in summary["geometry"]


def test_batch_knobs_and_sticky_oom(monkeypatch):
    """80 GB batch settings: length grouping, batch_scale (memory only), OOM halving kept for the whole run."""
    import random

    import torch

    import finetune_eval
    from otmoe.pipeline import build_jobs, load_plan
    from otmoe.xtreme import finetune as ft

    # length grouping: every index once per epoch, batches of bs, far less padding than random batches
    lengths = [random.Random(i).randint(5, 200) for i in range(1000)]
    batches = ft.length_grouped_batches(lengths, 64, random.Random(0))
    assert sorted(i for b in batches for i in b) == list(range(1000)) and len(batches) == 16
    pad = lambda bs: sum(max(lengths[i] for i in b) * len(b) - sum(lengths[i] for i in b) for b in bs)  # noqa: E731
    assert pad(batches) < 0.2 * pad(ft.length_grouped_batches(lengths, 64, random.Random(0), group=False))

    # batch_scale changes micro / eval batches only, never the effective batch
    cfg = finetune_eval.scale_batches({"batch_size": 64, "micro_batch_size": 64, "eval_batch_size": 256}, 0.5)
    assert cfg == {"batch_size": 64, "micro_batch_size": 32, "eval_batch_size": 128}
    assert finetune_eval.scale_batches({"batch_size": 64, "micro_batch_size": 64}, 2.0)["micro_batch_size"] == 64

    # sticky OOM: a micro-batch > 4 "OOMs"; after the first step every step runs at 4 without failing again
    model = torch.nn.Module()
    model.w = torch.nn.Parameter(torch.zeros(1))
    model.head = torch.nn.Linear(1, 1)
    model.kind = "seqcls"
    model.trainable_state = lambda: {}
    model.load_trainable_state = lambda s: None
    calls = []

    def fake_loss(m, chunk, pad_id, device):
        calls.append(len(chunk))
        if len(chunk) > 4:
            raise RuntimeError("CUDA out of memory (simulated)")
        loss = (model.w * 0 + model.head.weight.sum() * 0).sum() + 1.0
        return loss, {"loss": loss.detach()}

    monkeypatch.setattr(ft, "_loss", fake_loss)
    feats = [{"input_ids": [1] * (1 + i % 7)} for i in range(64)]
    log = ft.train(model, feats, lambda: 1.0, {"batch_size": 16, "micro_batch_size": 16, "epochs": 1, "lr": 0.1},
                   0, "cpu", 0)
    assert log["micro_batch_size_final"] == 4 and log["memory_fit"]["micro"] == 4
    # the memory probe finds micro 4 BEFORE training (16 OOM, 8 OOM, 4 ok); then no step OOMs: 4 steps x 4 chunks
    assert calls.count(16) == 1 and calls.count(8) == 1 and calls.count(4) == 1 + 16

    # plans pass batch_scale to fine-tuning and scaled batch sizes to the evaluation jobs
    plan = load_plan(os.path.join(ROOT, "configs", "plans", "large_qwen15moe.yaml"))
    jobs = build_jobs(plan, use_hub=False)
    ftc = jobs["ft/none/xnli/s42"].build()
    assert ftc[ftc.index("--batch_scale") + 1] == "0.5"
    zsc = jobs["zeroshot/none/s42"].build()
    assert zsc[zsc.index("--batch_size") + 1] == "32"            # EVAL_BATCH["zeroshot"] 64 x 0.5


def test_resume_under_another_budget_is_refused(clean, tmp_path):
    """A partly trained align run (checkpoints present) is never resumed under another budget, e.g. 5 epochs ->
    3: the first steps would follow the old LR schedule / micro-batch. Same budget -> resume as usual."""
    import align

    out = str(tmp_path / "cpt")
    base = ["--config", clean["align_cfg"], "--method", "cpt", "--model_name_or_path", clean["granite"],
            "--align_set", clean["align_set"], "--output_dir", out, "--device", "cpu",
            "--save_steps", "1", "--resume_from_checkpoint", "auto"]
    align.main(base + ["--num_train_epochs", "2"])
    with pytest.raises(RuntimeError, match="another budget"):
        align.main(base + ["--num_train_epochs", "1"])
    align.main(base + ["--num_train_epochs", "2"])       # unchanged budget: resumes
