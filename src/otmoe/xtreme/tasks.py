"""XTREME task table for the fine-tuning stage. The same spec is used for every arm; budgets come from
configs/protocol/finetune.yaml (they can override max_train / epochs / max_length per task)."""

import glob
import json
import os
from dataclasses import dataclass
from typing import List, Optional

NLI_LABELS = ["entailment", "neutral", "contradiction"]
PAWS_LABELS = ["different", "paraphrase"]
UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT",
        "SCONJ", "SYM", "VERB", "X"]
PANX = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


@dataclass
class TaskSpec:
    name: str
    kind: str                     # seqcls | tokcls | qa
    labels: Optional[List[str]]
    metric: str                   # accuracy | f1 (entity / span)
    train: str                    # dataset folder holding train.en / dev.en
    tests: List[str]              # dataset folders evaluated after fine-tuning on this task
    template: Optional[tuple] = None  # seqcls: (prefix_a, prefix_b)


TASKS = {
    "xnli": TaskSpec("xnli", "seqcls", NLI_LABELS, "accuracy", "xnli", ["xnli"], ("Premise: ", "\nHypothesis: ")),
    "pawsx": TaskSpec("pawsx", "seqcls", PAWS_LABELS, "accuracy", "pawsx", ["pawsx"], ("Sentence 1: ", "\nSentence 2: ")),
    "udpos": TaskSpec("udpos", "tokcls", UPOS, "accuracy", "udpos", ["udpos"]),
    "panx": TaskSpec("panx", "tokcls", PANX, "f1", "panx", ["panx"]),
    # one SQuAD v1.1 fine-tuning serves XQuAD and MLQA (XTREME protocol)
    "squad": TaskSpec("squad", "qa", None, "f1", "squad", ["xquad", "mlqa"]),
    "tydiqa": TaskSpec("tydiqa", "qa", None, "f1", "tydiqa", ["tydiqa"]),
}


def read_jsonl(path: str, limit: Optional[int] = None) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def split_path(data_dir: str, folder: str, split: str, lang: str) -> str:
    return os.path.join(data_dir, folder, f"{split}.{lang}.jsonl")


def test_languages(data_dir: str, folder: str) -> List[str]:
    return sorted(os.path.basename(p)[len("test."):-len(".jsonl")]
                  for p in glob.glob(os.path.join(data_dir, folder, "test.*.jsonl")))
