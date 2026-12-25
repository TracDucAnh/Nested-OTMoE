"""Nested-OTMoE anchor selection: competence = log PPL per English token of the same content (ppl_unit parallel),
the least competent quarter never teaches, a teacher is more competent than its target (docs/CLEAN_PROTOCOL.md §11)."""

import json
import os

import numpy as np
import torch
import yaml

from otmoe.config import budget_diff
from otmoe.data.parallel import probe_texts_from_records
from otmoe.methods.nested_otmoe.macro import MacroConfig, build_mixture
from otmoe.methods.nested_otmoe.probing import ProbeResult, probe_languages

# a strong language with HIGH routing entropy and a byte-split one with a LOW per-token perplexity (as measured)
LANGS = ["eng_Latn", "deu_Latn", "fra_Latn", "vie_Latn", "hin_Deva", "swh_Latn", "yor_Latn", "mya_Mymr"]
H = np.array([3.63, 3.61, 3.62, 3.57, 3.56, 3.50, 3.52, 3.50])           # routing entropy
P = np.array([2.6, 3.0, 3.1, 3.6, 4.4, 5.5, 6.0, 7.5])                  # log PPL per English token (parallel)


def _probe(log_ppl=P, entropy=H):
    n, E = len(LANGS), 4
    return ProbeResult(list(LANGS), [0], np.full((n, 1, E), 1.0 / E), np.asarray(entropy), np.asarray(log_ppl),
                       np.full(n, 100))


def _D():
    rng = np.random.default_rng(0)
    D = rng.uniform(0.5, 1.5, (len(LANGS), len(LANGS)))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    return D


def test_competence_rule_teachers_are_more_competent():
    mix = build_mixture(_probe(), _D(), MacroConfig())
    eta = np.quantile(P, 0.75)
    assert mix.eta == eta
    assert mix.eligible == [bool(p <= eta) for p in P]          # the least competent quarter never teaches
    assert "eng_Latn" in [l for l, e in zip(LANGS, mix.eligible) if e]
    for ti, t in enumerate(LANGS):
        for x in mix.weights[t]:
            xi = LANGS.index(x)
            assert mix.eligible[xi] and P[xi] < P[ti] and x != t
        assert abs(sum(mix.weights[t].values()) - 1.0) < 1e-9 if mix.weights[t] else True
    assert mix.weights["eng_Latn"] == {} and mix.significant["eng_Latn"] == []   # the strongest has no teacher
    assert mix.significant["deu_Latn"] == ["eng_Latn"]
    assert "eng_Latn" in mix.weights["mya_Mymr"] and len(mix.significant["mya_Mymr"]) >= 2   # multi-anchor
    assert mix.anchors_for("eng_Latn", set(LANGS)) == {}        # English items keep only the LM term


def test_tau_has_a_floor():
    """deu has a single candidate teacher (eng): IQR = 0, so tau falls back to the floor tau_min."""
    mix = build_mixture(_probe(), _D(), MacroConfig(tau_min=0.1))
    assert mix.significant["deu_Latn"] == ["eng_Latn"] and mix.tau["deu_Latn"] == 0.1
    assert all(mix.tau[t] >= 0.1 for t in LANGS if mix.significant[t])


def test_probe_texts_return_the_parallel_reference():
    recs = [{"eng_Latn": f"en {i}", "deu_Latn": f"de {i}", "vie_Latn": f"vi {i}"} for i in range(10)]
    texts, refs = probe_texts_from_records(recs, ["deu_Latn", "vie_Latn", "eng_Latn"], 4, 0, reference="eng_Latn")
    for l in texts:
        assert len(texts[l]) == len(refs[l]) == 4
        assert [t.split()[1] for t in texts[l]] == [r.split()[1] for r in refs[l]]
    assert texts["eng_Latn"] == refs["eng_Latn"]
    assert probe_texts_from_records(recs, ["deu_Latn"], 4, 0) == {"deu_Latn": texts["deu_Latn"]}   # v1 unchanged


def test_parallel_perplexity_divides_by_the_english_tokens(clean):
    from otmoe.modeling.loading import load_model, load_tokenizer
    from otmoe.modeling.moe import get_decoder, get_lm_head, get_router_gates

    tok = load_tokenizer(clean["granite"], padding_side="right")
    lm = load_model(clean["granite"], "float32", device=torch.device("cpu")).eval()
    gates = get_router_gates(lm)
    layer = sorted(gates)[:1]
    en = ["the cat sleeps on the mat", "a dog runs in the park"]
    de = ["die katze schläft auf der matte und träumt", "ein hund rennt im park"]
    run = lambda unit, refs=None: probe_languages(lm, get_decoder(lm), get_lm_head(lm), tok, gates, layer,  # noqa: E731
                                                  {"eng_Latn": en, "deu_Latn": de}, torch.device("cpu"),
                                                  ppl_unit=unit, refs_by_lang=refs)
    tokp = run("token")
    par = run("parallel", {"eng_Latn": en, "deu_Latn": en})
    assert np.isclose(par.log_ppl[0], tokp.log_ppl[0])          # English: parallel == per token
    n = lambda xs: sum(len(tok(x, truncation=True, max_length=256)["input_ids"]) - 1 for x in xs)  # noqa: E731
    assert np.isclose(par.log_ppl[1], tokp.log_ppl[1] * n(de) / n(en))   # same total NLL, English denominator


def test_runs_from_before_the_current_method_are_another_version():
    old = {"method": "nested_otmoe", "ppl_unit": "token", "alpha": 1.0, "num_train_epochs": 3}   # v1: no tau_min
    new = {"method": "nested_otmoe", "ppl_unit": "parallel", "tau_min": 0.1, "num_train_epochs": 3}
    diff = budget_diff(old, new)
    assert set(diff) == {"ppl_unit", "tau_min"} and diff["tau_min"] == (0.0, 0.1)
    assert budget_diff(new, new) == {}


def test_old_nested_arm_and_its_downstream_jobs_rerun(tmp_path):
    """Archiving itself: test_scheduler.test_stale_budget_detected_and_archived."""
    from otmoe.pipeline import build_jobs, load_plan, stale_jobs

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plan = load_plan(os.path.join(root, "configs", "plans", "small_granite3b.yaml"))
    plan["run_dir"] = str(tmp_path / "run")
    plan["hub"]["namespace"] = None
    jobs = build_jobs(plan, use_hub=False)
    assert not any("nested_otmoe_en" in j for j in jobs)          # the EN-anchor ablation is gone
    with open(os.path.join(root, plan["align_config"])) as f:
        proto = yaml.safe_load(f)

    def finish(jid, cfg=None):
        d = jobs[jid].out_dir
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "DONE.json"), "w") as f:
            json.dump({"adapter_local": os.path.join(d, "final"), "adapter_hub": None}, f)
        if cfg is not None:
            with open(os.path.join(d, "config.yaml"), "w") as f:
                yaml.safe_dump({"num_train_epochs": proto["num_train_epochs"], **cfg}, f)

    finish("align/nested_otmoe/s42", {"method": "nested_otmoe", "ppl_unit": "token", "alpha": 1.0, "beta": 1.0,
                                      "eta_quantile": 0.75})
    finish("diag/nested_otmoe/s42")
    finish("ft/nested_otmoe/xnli/s42")
    finish("align/sara/s42", {"method": "sara"})
    stale = stale_jobs(jobs)
    assert {"align/nested_otmoe/s42", "diag/nested_otmoe/s42", "ft/nested_otmoe/xnli/s42"} <= set(stale), stale
    assert "tau_min 0.0 != 0.1" in stale["align/nested_otmoe/s42"]
    assert "align/sara/s42" not in stale


def test_hidden_ot_without_lm_term_reruns(tmp_path):
    """Hidden-OT runs from before the LM term (no hidden_ot_lm in config.yaml) are re-run with their downstream."""
    from otmoe.pipeline import build_jobs, load_plan, stale_jobs

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plan = load_plan(os.path.join(root, "configs", "plans", "small_granite3b.yaml"))
    plan["run_dir"] = str(tmp_path / "run")
    plan["hub"]["namespace"] = None
    jobs = build_jobs(plan, use_hub=False)
    with open(os.path.join(root, plan["align_config"])) as f:
        proto = yaml.safe_load(f)
    for jid, cfg in (("align/hidden_ot/s42", {"method": "hidden_ot"}), ("represent/hidden_ot/s42", None),
                     ("align/sara/s42", {"method": "sara"})):
        d = jobs[jid].out_dir
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "DONE.json"), "w") as f:
            json.dump({"adapter_local": os.path.join(d, "final"), "adapter_hub": None}, f)
        if cfg is not None:
            with open(os.path.join(d, "config.yaml"), "w") as f:
                yaml.safe_dump({"num_train_epochs": proto["num_train_epochs"], **cfg}, f)
    stale = stale_jobs(jobs)
    assert {"align/hidden_ot/s42", "represent/hidden_ot/s42"} <= set(stale), stale
    assert "hidden_ot_lambda_reg 0.0 != 50.0" in stale["align/hidden_ot/s42"]
    assert "align/sara/s42" not in stale


def test_first_afp_reproduction_reruns(tmp_path):
    from otmoe.config import budget_diff

    old = {"method": "afp", "afp_layer": 0, "afp_alpha": 1.5}
    new = {**old, "afp_pooling": "last", "afp_change_prob": 0.5}
    assert set(budget_diff(old, new)) == {"afp_pooling", "afp_change_prob"} and budget_diff(new, new) == {}
