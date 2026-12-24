"""Fixes of the protocol review: steering prompts never from test splits, exact OOM accumulation for token
losses, hierarchical multi-seed bootstrap."""

import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_router_steering_prompts_never_come_from_test(tmp_path):
    import eval_zeroshot

    from otmoe.zeroshot import build_benchmarks

    x = tmp_path / "x"
    story = lambda c: {"context": c, "question": None, "choices": ["a", "b"], "label": 0}  # noqa: E731
    _jsonl(f"{x}/xstorycloze/test.en.jsonl", [story(f"test story {i}") for i in range(5)])
    mm = lambda q: {"question": q, "choices": ["a", "b", "c", "d"], "answer": 0, "subject": "x"}  # noqa: E731
    (tmp_path / "test.json").write_text(json.dumps([mm(f"test q {i}") for i in range(5)]))
    benches = build_benchmarks(str(x), str(tmp_path / "nommmlu"), str(tmp_path / "test.json"))
    with pytest.raises(SystemExit):                    # no train split -> refuse (never fall back to test)
        eval_zeroshot.steering_prompts(benches, str(tmp_path / "validation.json"), 0)
    # train/validation present; one train story duplicates a test story -> dropped
    _jsonl(f"{x}/xstorycloze/train.en.jsonl", [story(f"train story {i}") for i in range(5)] + [story("test story 0")])
    (tmp_path / "validation.json").write_text(json.dumps([mm(f"val q {i}") for i in range(5)]))
    prompts = eval_zeroshot.steering_prompts(benches, str(tmp_path / "validation.json"), 0)
    test = {it["prompt"] for it in benches["xstorycloze"].items("en")} | {it["prompt"] for it in benches["mmlu_en"].items("en")}
    assert len(prompts) == 10 and not set(prompts) & test


def test_oom_split_accumulation_is_exact_for_token_losses():
    """POS/NER: loss = mean over labelled tokens; any micro-batch split must give the full-batch gradient."""
    from otmoe.training.objective import accumulate_with_oom_retry
    from otmoe.xtreme.finetune import _loss_weight

    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 3)
    feats = [{"x": torch.randn(n, 4), "labels": [int(torch.randint(0, 3, ()).item()) if i % 3 else -100
                                                 for i in range(n)]} for n in (2, 9, 5, 1, 7, 3)]

    def loss_fn(chunk):
        x = torch.cat([f["x"] for f in chunk])
        y = torch.tensor([l for f in chunk for l in f["labels"]])
        loss = F.cross_entropy(lin(x), y, ignore_index=-100)
        return loss, {"loss": loss.detach()}

    params = list(lin.parameters())
    full = accumulate_with_oom_retry(feats, 6, params, loss_fn, ("loss",), weight_fn=_loss_weight("tokcls"))
    g_full = [p.grad.clone() for p in params]
    split = accumulate_with_oom_retry(feats, 1, params, loss_fn, ("loss",), weight_fn=_loss_weight("tokcls"))
    for p, g in zip(params, g_full):
        assert torch.allclose(p.grad, g, atol=1e-6)
    assert abs(full["loss"] - split["loss"]) < 1e-6
    accumulate_with_oom_retry(feats, 1, params, loss_fn, ("loss",))     # old behaviour (weights = examples): not exact
    assert not all(torch.allclose(p.grad, g, atol=1e-6) for p, g in zip(params, g_full))


def test_bootstrap_uses_every_shared_seed(tmp_path):
    import collect_and_analyze as C

    rng = np.random.default_rng(0)
    units = {}
    for arm, acc in (("a", 0.7), ("b", 0.6)):
        for s in (42, 43, 44):
            for lang in ("de", "zh"):
                p = tmp_path / f"{arm}.{s}.{lang}.jsonl"
                p.write_text("".join(json.dumps({"correct": int(rng.random() < acc)}) + "\n" for _ in range(300)))
                units[(arm, s, "xnli", lang)] = str(p)
    res = C.paired_bootstrap(units, "a", "b", [42, 43, 44], "xnli", ["de", "zh"], n_boot=500)
    assert set(res["per_seed"]) == {"42", "43", "44"} and res["n_langs"] == 2
    assert abs(res["diff"] - np.mean(list(res["per_seed"].values()))) < 1e-9
    assert res["ci95"][0] < res["diff"] < res["ci95"][1] and res["p"] < 0.05
    one = C.paired_bootstrap(units, "a", "b", [42], "xnli", ["de", "zh"], n_boot=500)
    assert list(one["per_seed"]) == ["42"]
