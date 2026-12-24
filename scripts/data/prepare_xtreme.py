#!/usr/bin/env python3
"""Download XTREME (+ the multilingual LLM zero-shot sets) and write them in one normalized JSONL layout.

    python scripts/data/prepare_xtreme.py                 # everything
    python scripts/data/prepare_xtreme.py --tasks xnli pawsx

Layout: data/xtreme/<task>/<split>.<lang>.jsonl
    xnli, pawsx        {"text_a", "text_b", "label"}                 train.en (MNLI / PAWS), dev.<l>, test.<l>
    udpos, panx        {"tokens", "labels"}                          train.en, dev.en, test.<l>
    squad              {"id", "context", "question", "answers"}      train.en, dev.en   (SQuAD v1.1)
    xquad, mlqa        same                                          test.<l>
    tydiqa             same                                          train.en, dev.en, test.<l>   (GoldP)
    tatoeba, bucc      {"src", "tgt"} (tgt = English)                test.<l>
    xcopa, xstorycloze {"context", "question", "choices", "label"}   test.<l>, xcopa also dev.<l> (validation),
                                                                    xstorycloze also train.en (Router Steering
                                                                    prompts only: never the test split)
Sources: google/xtreme (parquet), facebook/xnli (English MNLI train), cambridgeltl/xcopa, juletxara/xstory_cloze.
No benchmark built on FLORES-200 is used (FLORES is part of the alignment data).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from otmoe.xtreme.languages import TATOEBA_TO_ISO, UDPOS_NAME_TO_ISO  # noqa: E402

XTREME = "google/xtreme"
NLI_LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}
TYDI_PREFIX = {"arabic": "ar", "bengali": "bn", "english": "en", "finnish": "fi", "indonesian": "id",
               "korean": "ko", "russian": "ru", "swahili": "sw", "telugu": "te"}
XCOPA_LANGS = ["et", "ht", "id", "it", "qu", "sw", "ta", "th", "tr", "vi", "zh"]
XSTORY_LANGS = ["en", "ar", "es", "eu", "hi", "id", "my", "ru", "sw", "te", "zh"]


def write(out_dir, task, split, lang, rows):
    path = os.path.join(out_dir, task, f"{split}.{lang}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    print(f"  {task}/{split}.{lang}: {n}")


def configs(prefix):
    from datasets import get_dataset_config_names

    return [c for c in get_dataset_config_names(XTREME) if c.split(".")[0] == prefix]


def load(cfg, split, repo=XTREME):
    from datasets import load_dataset

    return load_dataset(repo, cfg, split=split)


def qa_row(ex):
    a = ex["answers"]
    return {"id": ex["id"], "context": ex["context"], "question": ex["question"],
            "answers": {"text": list(a["text"]), "answer_start": [int(s) for s in a["answer_start"]]}}


def prep_xnli(out):
    write(out, "xnli", "train", "en", ({"text_a": e["premise"], "text_b": e["hypothesis"], "label": int(e["label"])}
                                       for e in load("en", "train", "facebook/xnli")))
    for split, name in (("validation", "dev"), ("test", "test")):
        by = {}
        for e in load("XNLI", split):
            by.setdefault(e["language"], []).append(
                {"text_a": e["sentence1"], "text_b": e["sentence2"], "label": NLI_LABELS[e["gold_label"]]})
        for lang, rows in sorted(by.items()):
            write(out, "xnli", name, lang, rows)


def prep_pawsx(out):
    for cfg in configs("PAWS-X"):
        lang = cfg.split(".")[1]
        splits = [("train", "train"), ("validation", "dev"), ("test", "test")] if lang == "en" else \
            [("validation", "dev"), ("test", "test")]
        for split, name in splits:
            write(out, "pawsx", name, lang, ({"text_a": e["sentence1"], "text_b": e["sentence2"],
                                              "label": int(e["label"])} for e in load(cfg, split)))


def prep_tagging(out, task, prefix, field, lang_of):
    for cfg in configs(prefix):
        lang = lang_of(cfg.split(".", 1)[1])
        if lang is None:
            continue
        splits = [("train", "train"), ("validation", "dev"), ("test", "test")] if lang == "en" else [("test", "test")]
        for split, name in splits:
            try:
                ds = load(cfg, split)
            except Exception as e:  # a few UD treebanks have no test split
                print(f"  skip {cfg}/{split}: {e}")
                continue
            write(out, task, name, lang, ({"tokens": list(e["tokens"]), "labels": [int(t) for t in e[field]]}
                                          for e in ds if len(e["tokens"])))


def prep_qa(out):
    write(out, "squad", "train", "en", (qa_row(e) for e in load("SQuAD", "train")))
    write(out, "squad", "dev", "en", (qa_row(e) for e in load("SQuAD", "validation")))
    for cfg in configs("XQuAD"):
        write(out, "xquad", "test", cfg.split(".")[1], (qa_row(e) for e in load(cfg, "validation")))
    for cfg in configs("MLQA"):
        _, c, q = cfg.split(".")
        if c == q:
            write(out, "mlqa", "test", c, (qa_row(e) for e in load(cfg, "test")))
    train = [qa_row(e) for e in load("tydiqa", "train") if e["id"].split("-")[0] == "english"]
    n_dev = max(1, len(train) // 10)  # TyDiQA-GoldP has no English dev: hold out 10% of the English train set
    write(out, "tydiqa", "train", "en", train[n_dev:])
    write(out, "tydiqa", "dev", "en", train[:n_dev])
    by = {}
    for e in load("tydiqa", "validation"):
        lang = TYDI_PREFIX.get(e["id"].split("-")[0])
        if lang:
            by.setdefault(lang, []).append(qa_row(e))
    for lang, rows in sorted(by.items()):
        write(out, "tydiqa", "test", lang, rows)


def prep_retrieval(out):
    for cfg in configs("tatoeba"):
        lang = TATOEBA_TO_ISO.get(cfg.split(".")[1])
        if lang:
            write(out, "tatoeba", "test", lang, ({"src": e["source_sentence"].strip(), "tgt": e["target_sentence"].strip()}
                                                 for e in load(cfg, "validation")))
    for cfg in configs("bucc18"):
        write(out, "bucc", "test", cfg.split(".")[1], ({"src": e["source_sentence"].strip(), "tgt": e["target_sentence"].strip()}
                                                       for e in load(cfg, "test")))


def prep_zeroshot(out):
    for lang in XCOPA_LANGS:
        for split, name in (("test", "test"), ("validation", "dev")):   # dev: zero-shot intervention selection only
            write(out, "xcopa", name, lang, ({"context": e["premise"], "question": e["question"],
                                              "choices": [e["choice1"], e["choice2"]], "label": int(e["label"])}
                                             for e in load(lang, split, "cambridgeltl/xcopa")))
    def story(e):
        return {"context": " ".join(e[f"input_sentence_{i}"] for i in range(1, 5)), "question": None,
                "choices": [e["sentence_quiz1"], e["sentence_quiz2"]], "label": int(e["answer_right_ending"]) - 1}

    for lang in XSTORY_LANGS:
        write(out, "xstorycloze", "test", lang, (story(e) for e in load(lang, "eval", "juletxara/xstory_cloze")))
    # English train split (360 stories, disjoint from eval): task prompts for Router Steering's expert identification
    write(out, "xstorycloze", "train", "en", (story(e) for e in load("en", "train", "juletxara/xstory_cloze")))


TASKS = {
    "xnli": prep_xnli,
    "pawsx": prep_pawsx,
    "udpos": lambda o: prep_tagging(o, "udpos", "udpos", "pos_tags", UDPOS_NAME_TO_ISO.get),
    "panx": lambda o: prep_tagging(o, "panx", "PAN-X", "ner_tags", lambda l: l),
    "qa": prep_qa,
    "retrieval": prep_retrieval,
    "zeroshot": prep_zeroshot,
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default="data/xtreme")
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    a = p.parse_args()
    for t in a.tasks:
        print(f"[{t}]")
        TASKS[t](a.out_dir)


if __name__ == "__main__":
    main()
