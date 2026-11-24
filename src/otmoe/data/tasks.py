"""English task SFT data (SNLI + SQuAD + MMLU) for the task step.

Each example is tokenized once: {"input_ids": int32[L], "prompt_len", "n_lab", "task"}; the loss is
computed only on the answer tokens ("<answer><eos>"). Examples longer than `max_length` are dropped
(SQuAD contexts are first windowed around the answer), never truncated, so labels are never cut off.
"""

import random
import re
from typing import Dict, List, Sequence

import numpy as np
from tqdm.auto import tqdm

from otmoe.data.prompts import CHOICE_LETTERS, NLI_LABELS, mcq_prompt, nli_prompt, qa_prompt
from otmoe.utils.common import get_logger, read_json_records

logger = get_logger(__name__)

ALL_TASKS = ("snli", "squad", "mmlu")
DATA_FORMAT_VERSION = 1  # bump when prompts / example building change (invalidates caches)
WORD_SPAN_PATTERN = re.compile(r"\S+")


# ----------------------------------------------------------------------------------------- SNLI
def load_snli_records(path: str) -> List[Dict]:
    records, skipped = [], 0
    for rec in read_json_records(path):
        try:
            label = int(rec["label"])
            premise, hypothesis = rec["premise"], rec["hypothesis"]
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if premise is None or hypothesis is None or not 0 <= label < len(NLI_LABELS):  # SNLI uses -1 for no-consensus
            skipped += 1
            continue
        records.append({"premise": str(premise).strip(), "hypothesis": str(hypothesis).strip(), "label": label})
    logger.info(f"[snli] {len(records)} examples ({skipped} skipped) from {path}")
    return records


def build_snli_examples(records, tokenizer, eos: str, max_length: int) -> List[Dict]:
    out = []
    for r in records:
        prompt = nli_prompt(r["premise"], r["hypothesis"], "sft")
        out.append({"prompt": prompt, "full_text": f"{prompt} {NLI_LABELS[r['label']]}{eos}"})
    return out


# ---------------------------------------------------------------------------------------- SQuAD
def load_squad_records(path: str) -> List[Dict]:
    records, skipped = [], 0
    for rec in read_json_records(path):
        if not isinstance(rec, dict):
            skipped += 1
            continue
        context, question, answers = rec.get("context"), rec.get("question"), rec.get("answers")
        if context is None or question is None or not isinstance(answers, dict):
            skipped += 1
            continue
        texts, starts = answers.get("text") or [], answers.get("answer_start") or []
        if not texts or not starts or not str(texts[0]).strip():  # unanswerable
            skipped += 1
            continue
        answer = str(texts[0]).strip()
        try:
            start = int(starts[0])
        except (TypeError, ValueError):
            skipped += 1
            continue
        context = str(context)
        if context[start:start + len(answer)].strip() != answer:
            start = context.find(answer)
            if start == -1:
                skipped += 1
                continue
        records.append({"context": context.strip(), "question": str(question).strip(),
                        "answer_text": answer, "answer_start": start})
    logger.info(f"[squad] {len(records)} examples ({skipped} skipped) from {path}")
    return records


def _select_context_window(context: str, answer_start: int, answer_text: str, tokenizer, budget: int) -> str:
    """Grow a window of whole words around the answer until it no longer fits `budget` tokens."""
    spans = [m.span() for m in WORD_SPAN_PATTERN.finditer(context)]
    if not spans:
        return context
    answer_end = answer_start + len(answer_text)
    left = right = None
    for i, (s, e) in enumerate(spans):
        if e > answer_start and left is None:
            left = i
        if s < answer_end:
            right = i
    lo, hi = (left, right) if left is not None and right is not None else (0, 0)

    def text(a, b):
        return context[spans[a][0]:spans[b][1]]

    def n_tok(s):
        return len(tokenizer(s, add_special_tokens=False)["input_ids"])

    cur = text(lo, hi)
    if n_tok(cur) > budget:
        return cur  # caller drops it
    while True:
        moved = False
        if lo > 0 and n_tok(text(lo - 1, hi)) <= budget:
            lo -= 1
            cur, moved = text(lo, hi), True
        if hi < len(spans) - 1 and n_tok(text(lo, hi + 1)) <= budget:
            hi += 1
            cur, moved = text(lo, hi), True
        if not moved:
            return cur


def _token_lengths(tokenizer, texts: Sequence[str], chunk: int = 1000) -> List[int]:
    out = []
    for i in tqdm(range(0, len(texts), chunk), desc="[squad] token lengths"):
        out.extend(len(x) for x in tokenizer(list(texts[i:i + chunk]), add_special_tokens=True)["input_ids"])
    return out


def build_squad_examples(records, tokenizer, eos: str, max_length: int) -> List[Dict]:
    naive = []
    for r in records:
        prompt = qa_prompt(r["context"], r["question"], "sft")
        naive.append((r, prompt, f"{prompt} {r['answer_text']}{eos}"))
    lengths = _token_lengths(tokenizer, [n[2] for n in naive])
    out, n_windowed, n_dropped = [], 0, 0
    for (r, prompt, full), length in zip(naive, lengths):
        if length <= max_length:
            out.append({"prompt": prompt, "full_text": full})
            continue
        overhead = len(tokenizer(f"Context: \nQuestion: {r['question']}\nAnswer: {r['answer_text']}{eos}",
                                 add_special_tokens=True)["input_ids"])
        budget = max_length - overhead - 8
        if budget <= 0:
            n_dropped += 1
            continue
        ctx = _select_context_window(r["context"], r["answer_start"], r["answer_text"], tokenizer, budget)
        prompt = qa_prompt(ctx, r["question"], "sft")
        full = f"{prompt} {r['answer_text']}{eos}"
        if len(tokenizer(full, add_special_tokens=True)["input_ids"]) > max_length:
            n_dropped += 1
            continue
        out.append({"prompt": prompt, "full_text": full})
        n_windowed += 1
    logger.info(f"[squad] kept {len(out)} ({n_windowed} windowed), dropped {n_dropped} too long")
    return out


# ----------------------------------------------------------------------------------------- MMLU
def load_mmlu_records(path: str) -> List[Dict]:
    records, skipped = [], 0
    for rec in read_json_records(path):
        if not isinstance(rec, dict):
            skipped += 1
            continue
        question, choices, answer = rec.get("question"), rec.get("choices"), rec.get("answer")
        if question is None or not isinstance(choices, list) or len(choices) < 2 or answer is None:
            skipped += 1
            continue
        try:
            answer = int(answer)
        except (TypeError, ValueError):
            skipped += 1
            continue
        if not 0 <= answer < len(choices) or len(choices) > len(CHOICE_LETTERS):
            skipped += 1
            continue
        records.append({"question": str(question).strip(), "choices": [str(c).strip() for c in choices],
                        "answer": answer, "subject": str(rec.get("subject") or "").strip()})
    logger.info(f"[mmlu] {len(records)} examples ({skipped} skipped) from {path}")
    return records


def build_mmlu_examples(records, tokenizer, eos: str, max_length: int) -> List[Dict]:
    out = []
    for r in records:
        prompt = mcq_prompt(r["question"], r["choices"], r["subject"], "sft")
        out.append({"prompt": prompt, "full_text": f"{prompt} {CHOICE_LETTERS[r['answer']]}{eos}"})
    return out


TASK_REGISTRY = {
    "snli": (load_snli_records, build_snli_examples),
    "squad": (load_squad_records, build_squad_examples),
    "mmlu": (load_mmlu_records, build_mmlu_examples),
}


def parse_tasks(spec) -> List[str]:
    """'snli,squad,mmlu' / list / '' / 'none' -> list (empty = no task step)."""
    if spec is None:
        return []
    items = spec if isinstance(spec, (list, tuple)) else str(spec).split(",")
    tasks = [t.strip().lower() for t in items if t.strip() and t.strip().lower() != "none"]
    unknown = [t for t in tasks if t not in TASK_REGISTRY]
    if unknown or len(set(tasks)) != len(tasks):
        raise ValueError(f"invalid tasks {tasks}; choose from {ALL_TASKS}")
    return tasks


def tokenize_examples(examples: List[Dict], tokenizer, max_length: int, task_id: int, name: str,
                      chunk: int = 2000) -> List[Dict]:
    out, too_long, no_label = [], 0, 0
    for i in tqdm(range(0, len(examples), chunk), desc=f"[{name}] tokenize"):
        part = examples[i:i + chunk]
        full = tokenizer([e["full_text"] for e in part], add_special_tokens=True)["input_ids"]
        prompts = tokenizer([e["prompt"] for e in part], add_special_tokens=True)["input_ids"]
        for f_ids, p_ids in zip(full, prompts):
            if len(f_ids) > max_length:
                too_long += 1
                continue
            if len(p_ids) < 1 or len(p_ids) >= len(f_ids):
                no_label += 1
                continue
            out.append({"input_ids": np.asarray(f_ids, dtype=np.int32), "prompt_len": len(p_ids),
                        "n_lab": len(f_ids) - len(p_ids), "task": task_id})
    logger.info(f"[{name}] kept {len(out)}/{len(examples)} (too long: {too_long}, no label: {no_label})")
    return out


def build_task_mixture(tasks: List[str], files: Dict[str, str], tokenizer, max_length: int,
                       max_samples_per_task=None, seed: int = 42) -> List[Dict]:
    examples = []
    for task_id, name in enumerate(tasks):
        loader, builder = TASK_REGISTRY[name]
        records = loader(files[name])
        if max_samples_per_task and len(records) > max_samples_per_task:
            random.Random(seed + task_id).shuffle(records)
            records = records[:max_samples_per_task]
        if not records:
            raise RuntimeError(f"task {name}: no usable example in {files[name]}")
        tokenized = tokenize_examples(builder(records, tokenizer, tokenizer.eos_token, max_length),
                                      tokenizer, max_length, task_id, name)
        if not tokenized:
            raise RuntimeError(f"task {name}: nothing left after length filtering (raise task_max_length)")
        examples.extend(tokenized)
    return examples
