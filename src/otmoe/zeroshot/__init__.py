"""Zero-shot multilingual LLM benchmarks (no English training split -> no fine-tuning, protocol stage 4).

All benchmarks are scored the same way: length-normalized log-likelihood of each candidate continuation given
the prompt (the standard lm-eval-harness `acc_norm`-style choice), zero-shot, no chat template.

    xcopa        11 languages, 500 test / 100 dev (dev only for selecting inference-time interventions)
    xstorycloze  11 languages (incl. en), 1511 eval items each
    mmmlu        14 languages (OpenAI MMMLU, local copy), 4-way MCQ
    mmlu_en      English MMLU test: retention of English ability after alignment

None of them is built on FLORES (FLORES is part of the shared alignment data, so FLORES-derived benchmarks such
as Belebele are excluded from the protocol).
"""

import glob
import json
import os
import random
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from otmoe.data.prompts import mcq_prompt
from otmoe.evaluation.scoring import run_oom_safe
from otmoe.utils.common import read_json_records

XCOPA_CONNECTIVE = {"cause": "What was the cause?", "effect": "What happened as a result?"}


# ----------------------------------------------------------------------------------------------- loaders
def _jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _mmlu_item(ex: dict) -> dict:
    if "Question" in ex:
        q, ch, ans, subj = ex["Question"], [ex[k] for k in "ABCD"], "ABCD".index(str(ex["Answer"]).strip()), ex.get("Subject", "")
    else:
        q, ch, ans, subj = ex["question"], ex["choices"], ex["answer"], ex.get("subject", "")
        ans = "ABCD".index(ans) if isinstance(ans, str) else int(ans)
    return {"prompt": mcq_prompt(q, ch, subj, "sft"), "choices": [" A", " B", " C", " D"], "label": ans,
            "subject": subj}


class Benchmark:
    """name, languages(), items(lang, split) -> [{"prompt", "choices", "label"}]."""

    def __init__(self, name: str, root: str):
        self.name, self.root = name, root

    def languages(self) -> List[str]:
        raise NotImplementedError

    def items(self, lang: str, split: str = "test") -> List[dict]:
        raise NotImplementedError


class XCOPA(Benchmark):
    def languages(self):
        return sorted(os.path.basename(p)[5:-6] for p in glob.glob(os.path.join(self.root, "xcopa", "test.*.jsonl")))

    def items(self, lang, split="test"):
        out = []
        for r in _jsonl(os.path.join(self.root, "xcopa", f"{split}.{lang}.jsonl")):
            prompt = f"{r['context'].strip()}\nQuestion: {XCOPA_CONNECTIVE[r['question']]}\nAnswer:"
            out.append({"prompt": prompt, "choices": [" " + c.strip() for c in r["choices"]], "label": r["label"]})
        return out


class XStoryCloze(Benchmark):
    def languages(self):
        return sorted(os.path.basename(p)[5:-6] for p in glob.glob(os.path.join(self.root, "xstorycloze", "test.*.jsonl")))

    def items(self, lang, split="test"):
        return [{"prompt": r["context"].strip(), "choices": [" " + c.strip() for c in r["choices"]], "label": r["label"]}
                for r in _jsonl(os.path.join(self.root, "xstorycloze", f"{split}.{lang}.jsonl"))]


class MMMLU(Benchmark):
    """Local OpenAI MMMLU copy: <root>/<XX_YY>/test.json; reported under the ISO code (xx)."""

    def _dirs(self):
        return {d.split("_")[0].lower(): d for d in sorted(os.listdir(self.root))
                if os.path.exists(os.path.join(self.root, d, "test.json"))}

    def languages(self):
        return sorted(self._dirs())

    def items(self, lang, split="test"):
        return [_mmlu_item(ex) for ex in read_json_records(os.path.join(self.root, self._dirs()[lang], "test.json"))]


class MMLUEnglish(Benchmark):
    """root = the test file; other splits are read from an explicit path (items(lang, path_or_split))."""

    def languages(self):
        return ["en"]

    def items(self, lang, split="test"):
        path = self.root if split == "test" else split
        return [_mmlu_item(ex) for ex in read_json_records(path)]


def build_benchmarks(xtreme_dir="data/xtreme", mmmlu_dir="data/downstream/mmmlu",
                     mmlu_en="data/english_task/mmlu/test.json") -> Dict[str, Benchmark]:
    return {"xcopa": XCOPA("xcopa", xtreme_dir), "xstorycloze": XStoryCloze("xstorycloze", xtreme_dir),
            "mmmlu": MMMLU("mmmlu", mmmlu_dir), "mmlu_en": MMLUEnglish("mmlu_en", mmlu_en)}


def subsample(items: List[dict], n: Optional[int], seed: int) -> List[dict]:
    """Same seeded subset for every arm (indices depend only on len(items), n and seed)."""
    if not n or len(items) <= n:
        return items
    idx = sorted(random.Random(seed).sample(range(len(items)), n))
    return [items[i] for i in idx]


# ----------------------------------------------------------------------------------------------- scoring
@torch.no_grad()
def score_items(model, tokenizer, items: Sequence[dict], device, batch_size: int = 16, max_length: int = 2048,
                before_forward: Optional[Callable[[dict], None]] = None,
                max_batch_tokens: Optional[int] = None, return_scores: bool = False):
    """Predicted choice per item (None if the item OOMs even alone). A choice is scored by the mean log-probability
    of its tokens given the prompt. `before_forward(batch)` receives {"ctx_last": LongTensor[N]} = index of the last
    prompt token of every row (INCLINE intervenes there).

    Efficiency (same scores as scoring every (prompt + choice) row on the full vocabulary at every position):
      * logits are computed only at the positions that predict choice tokens (`logits_to_keep`), not [B, T, V];
      * an item whose choices are all ONE token appended to the prompt (MMLU-style " A"/" B"/...) is a single row:
        the prompt is run once and every choice is read from the same next-token distribution;
      * rows are length-sorted and batched under a token budget (batch_size rows, max_batch_tokens tokens)."""
    prompts = [it["prompt"] for it in items]
    p_tok = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    full_texts = [it["prompt"] + c for it in items for c in it["choices"]]
    f_tok = tokenizer(full_texts, add_special_tokens=False)["input_ids"] if full_texts else []
    rows = []          # (item, ids, ctx, cand) ; cand = list of token ids (single-token row) or None
    k = 0
    for i, it in enumerate(items):
        p_ids = p_tok[i]
        c_list = [f_tok[k + j][len(p_ids):] for j in range(len(it["choices"]))]
        k += len(it["choices"])
        if c_list and all(len(c) == 1 for c in c_list):
            ids = p_ids[-(max_length - 1):] if max_length > 1 else p_ids[-1:]
            rows.append((i, ids, len(ids), [c[0] for c in c_list]))
        else:
            for c_ids in c_list:
                ids = (p_ids + c_ids)[-max_length:]
                rows.append((i, ids, max(1, len(ids) - len(c_ids)), None))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    budget = max_batch_tokens or batch_size * 1024

    def run(idx):
        T = max(len(rows[r][1]) for r in idx)
        ids = torch.full((len(idx), T), pad, dtype=torch.long)
        mask = torch.zeros((len(idx), T), dtype=torch.long)
        for j, r in enumerate(idx):
            ids[j, :len(rows[r][1])] = torch.tensor(rows[r][1])
            mask[j, :len(rows[r][1])] = 1
        ids, mask = ids.to(device), mask.to(device)
        ctx = torch.tensor([rows[r][2] for r in idx], device=device)
        real = mask.sum(1)
        if before_forward is not None:
            before_forward({"ctx_last": ctx - 1, "attention_mask": mask})
        # positions whose next-token distribution is needed: [ctx-1, real-1) (multi-token) or ctx-1 (single-token)
        need = []
        for j, r in enumerate(idx):
            c, n = int(ctx[j]), int(real[j])
            need.append([c - 1] if rows[r][3] is not None else list(range(c - 1, n - 1)))
        keep = sorted({q for ps in need for q in ps})
        col = {q: m for m, q in enumerate(keep)}
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False,
                       logits_to_keep=torch.tensor(keep, device=device)).logits          # [B, K, V]
        lsm = F.log_softmax(logits.float(), -1)
        out = []
        for j, r in enumerate(idx):
            if rows[r][3] is not None:
                out.append(lsm[j, col[need[j][0]], rows[r][3]].tolist())
            else:
                cols = torch.tensor([col[q] for q in need[j]], device=device)
                tgt = ids[j, torch.tensor(need[j], device=device) + 1]
                out.append(float(lsm[j, cols].gather(-1, tgt[:, None]).mean()) if need[j] else float("-inf"))
        return out

    order = sorted(range(len(rows)), key=lambda r: len(rows[r][1]))
    batches, cur, cur_max = [], [], 0
    for r in order:
        L = len(rows[r][1])
        if cur and (len(cur) + 1 > batch_size or (len(cur) + 1) * max(cur_max, L) > budget):
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(r)
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    scores = [None] * len(rows)
    for idx in reversed(batches):              # heaviest batch first: a memory problem shows (and is split) at once
        for r, v in zip(idx, run_oom_safe(idx, run)):
            scores[r] = v
    per_item: Dict[int, List] = {}
    for (i, _, _, cand), v in zip(rows, scores):
        if cand is not None:
            per_item[i] = [None] * len(cand) if v is None else list(v)
        else:
            per_item.setdefault(i, []).append(v)
    preds = []
    for i in range(len(items)):
        v = per_item.get(i, [None])
        preds.append(None if any(x is None for x in v) else int(np.argmax(v)))
    if return_scores:
        return preds, [per_item.get(i) for i in range(len(items))]
    return preds
