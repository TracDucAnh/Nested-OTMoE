"""Token classification (UD-POS / PAN-X): labels on the last sub-word piece, and runs of the old rule re-run."""

import json
import os

import yaml

from otmoe.xtreme.features import tokcls_features


class _Tok:
    """Splits a word into pieces of 2 characters (a leading space stays on the first piece)."""
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [hash(text[i:i + 2]) % 1000 for i in range(0, len(text), 2)]}


def test_label_sits_on_the_last_piece_of_each_word():
    f = tokcls_features([{"tokens": ["Paris", "is"], "labels": [5, 0]}], _Tok(), "en", 64)[0]
    # "Paris" -> 3 pieces, " is" -> 2 pieces
    assert f["labels"] == [-100, -100, 5, -100, 0]
    assert f["word_ids"] == [-1, -1, 0, -1, 1]


def test_tagging_jobs_of_the_first_piece_rule_rerun(tmp_path):
    from otmoe.pipeline import build_jobs, load_plan, stale_jobs

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plan = load_plan(os.path.join(root, "configs", "plans", "small_granite3b.yaml"))
    plan["run_dir"] = str(tmp_path / "run")
    plan["hub"]["namespace"] = None
    jobs = build_jobs(plan, use_hub=False)

    def finish(jid, res):
        d = jobs[jid].out_dir
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "DONE.json"), "w") as f:
            json.dump({"ok": True}, f)
        with open(os.path.join(d, "results.json"), "w") as f:
            json.dump(res, f)

    finish("ft/none/panx/s42", {"task": "panx"})                                   # first-piece rule (v1)
    finish("ft/none/udpos/s42", {"task": "udpos", "tokcls_protocol": "v2-lastpiece"})
    finish("ft/none/xnli/s42", {"task": "xnli"})
    stale = stale_jobs(jobs)
    assert "token-classification protocol v1-firstpiece" in stale["ft/none/panx/s42"]
    assert "ft/none/udpos/s42" not in stale and "ft/none/xnli/s42" not in stale
    assert yaml is not None
