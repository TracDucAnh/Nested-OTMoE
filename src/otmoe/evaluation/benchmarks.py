"""XNLI / MMMLU (log-likelihood multiple choice), XQuAD (generative QA), MT (generative translation).

Every benchmark implements:
    languages(root)                         -> evaluable language folders / pairs
    load(root, lang)                        -> list of records
    evaluate(model, tok, records, lang, cfg) -> (metrics dict, per-example predictions)
    overall(per_lang)                       -> aggregated metrics (macro average over languages)
    english_prompts(cfg)                    -> English in-task prompts (Router Steering identification)
`cfg` is an EvalConfig (prompt style, batch sizes, device, ...).
"""

import json
import os
import random
import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from tqdm.auto import tqdm

from otmoe.data import prompts as P
from otmoe.evaluation.scoring import generate, length_sorted_batches, run_oom_safe, score_candidates
from otmoe.utils.common import read_json_records


@dataclass
class EvalConfig:
    prompt_style: str
    device: object
    batch_size: int = 8
    gen_batch_size: int = 16
    min_batch_size: int = 1
    max_new_tokens: int = 32
    max_examples: Optional[int] = None
    use_chat_template: bool = False
    seed: int = 42
    n_identify: int = 1000
    mmlu_english_path: str = "data/english_task/mmlu/test.json"
    mt_max_new_tokens: int = 256
    mt_repetition_penalty: float = 1.3
    mt_no_repeat_ngram_size: int = 4
    comet_model: Optional[str] = None
    bleu_tokenize: str = "flores200"  # spBLEU; downloads the FLORES-200 SPM model on first use


def _subdirs(root: str) -> List[str]:
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))) if os.path.isdir(root) else []


def _sample(items: list, n: Optional[int], seed: int) -> list:
    return random.Random(seed).sample(items, n) if n is not None and len(items) > n else list(items)


def _macro(per_lang: Dict[str, Dict], keys) -> Dict:
    out = {"num_examples": int(sum(r["num_examples"] for r in per_lang.values()))}
    for k in keys:
        vals = [r[k] for r in per_lang.values() if r.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else None
    return out


class MultipleChoiceBenchmark:
    """Shared loop: pick the candidate with the highest length-normalized log-likelihood."""

    name = "mc"
    metric_keys = ("accuracy",)

    def prompt(self, ex: dict, cfg: EvalConfig) -> str:
        raise NotImplementedError

    def candidates(self, cfg: EvalConfig) -> List[str]:
        raise NotImplementedError

    def gold(self, ex: dict) -> int:
        raise NotImplementedError

    def evaluate(self, model, tok, records, lang, cfg: EvalConfig):
        records = records[:cfg.max_examples] if cfg.max_examples else records
        cands = self.candidates(cfg)
        prompts = [P.wrap_chat(self.prompt(ex, cfg), tok, cfg.use_chat_template) for ex in records]
        preds: List[Optional[int]] = [None] * len(records)
        for idx in tqdm(length_sorted_batches(len(records), [len(p) for p in prompts], cfg.batch_size),
                        desc=f"{self.name}[{lang}]"):
            scores = run_oom_safe(idx, lambda ids: list(score_candidates(model, tok, [prompts[i] for i in ids], cands,
                                                                         cfg.device)), cfg.min_batch_size)
            for i, s in zip(idx, scores):
                preds[i] = None if s is None else int(np.argmax(s))
        rows, correct, n = [], 0, 0
        for ex, pr in zip(records, preds):
            g = self.gold(ex)
            if pr is not None:
                n += 1
                correct += int(pr == g)
            rows.append({"gold": g, "pred": pr, "correct": None if pr is None else int(pr == g), **self.extra(ex)})
        metrics = {"accuracy": 100.0 * correct / n if n else 0.0, "num_examples": n,
                   "num_skipped": len(records) - n}
        return metrics, rows

    def extra(self, ex: dict) -> dict:
        return {}

    def overall(self, per_lang):
        out = _macro(per_lang, self.metric_keys)
        total = sum(r["num_examples"] for r in per_lang.values())
        out["micro_accuracy"] = (sum(r["accuracy"] * r["num_examples"] for r in per_lang.values()) / total
                                 if total else None)
        return out


# --------------------------------------------------------------------------------------------- XNLI
class XNLI(MultipleChoiceBenchmark):
    name, default_root = "xnli", "data/downstream/xnli"

    def languages(self, root):
        return [d for d in _subdirs(root) if os.path.exists(os.path.join(root, d, "test.json"))]

    def load(self, root, lang):
        return read_json_records(os.path.join(root, lang, "test.json"))

    def prompt(self, ex, cfg):
        return P.nli_prompt(ex["premise"], ex["hypothesis"], cfg.prompt_style)

    def candidates(self, cfg):
        return P.NLI_CANDIDATES[cfg.prompt_style]

    def gold(self, ex):
        return int(ex["label"])

    def english_prompts(self, cfg, root):
        data = self.load(root, "en")
        return _sample([self.prompt(ex, cfg) for ex in data], cfg.n_identify, cfg.seed)


# -------------------------------------------------------------------------------------------- MMMLU
def _mmlu_fields(ex: dict) -> dict:
    """Normalize MMLU-style records ({Question, A..D, Answer, Subject} or {question, choices, answer, subject})."""
    if all(k in ex for k in ("Question", "A", "B", "C", "D")):
        return ex
    low = {k.lower(): v for k, v in ex.items()}
    ch = low.get("choices")
    if "question" in low and isinstance(ch, list) and len(ch) >= 4:
        ans = low.get("answer")
        return {"Question": low["question"], "A": ch[0], "B": ch[1], "C": ch[2], "D": ch[3],
                "Answer": "ABCD"[int(ans)] if isinstance(ans, int) else ans, "Subject": low.get("subject", "")}
    raise KeyError(f"unrecognized MMLU record fields: {list(ex)}")


class MMMLU(MultipleChoiceBenchmark):
    name, default_root = "mmmlu", "data/downstream/mmmlu"

    def languages(self, root):
        return [d for d in _subdirs(root) if os.path.exists(os.path.join(root, d, "test.json"))]

    def load(self, root, lang):
        return [_mmlu_fields(ex) for ex in read_json_records(os.path.join(root, lang, "test.json"))]

    def prompt(self, ex, cfg):
        return P.mcq_prompt(ex["Question"], [ex[k] for k in "ABCD"], ex.get("Subject", ""), cfg.prompt_style)

    def candidates(self, cfg):
        return P.mcq_candidates(4)

    def gold(self, ex):
        return "ABCD".index(str(ex["Answer"]).strip())

    def extra(self, ex):
        return {"subject": ex.get("Subject", "")}

    def english_prompts(self, cfg, root):
        data = [_mmlu_fields(ex) for ex in read_json_records(cfg.mmlu_english_path)]
        return _sample([self.prompt(ex, cfg) for ex in data], cfg.n_identify, cfg.seed)


# -------------------------------------------------------------------------------------------- XQuAD
MIXED_SEGMENTATION_LANGS = {"zh", "th"}  # F1 over characters (official XQuAD / MLQA convention)


def _normalize_answer(text: str, lang: str) -> str:
    text = text.lower()
    exclude = set(string.punctuation + "¿？，。！？：；、《》「」『』…—“”‘’·")
    text = "".join(ch for ch in text if ch not in exclude)
    if lang == "en":
        text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _f1_tokens(text: str, lang: str) -> List[str]:
    return [c for c in text if not c.isspace()] if lang in MIXED_SEGMENTATION_LANGS else text.split()


def qa_scores(pred: str, golds: List[str], lang: str):
    def f1(g):
        p, t = _f1_tokens(_normalize_answer(pred, lang), lang), _f1_tokens(_normalize_answer(g, lang), lang)
        if not p or not t:
            return float(p == t)
        common = sum((Counter(p) & Counter(t)).values())
        if common == 0:
            return 0.0
        prec, rec = common / len(p), common / len(t)
        return 2 * prec * rec / (prec + rec)

    em = max(int(_normalize_answer(pred, lang) == _normalize_answer(g, lang)) for g in golds)
    return em, max(f1(g) for g in golds)


def _clean_answer(text: str) -> str:
    text = text.strip().split("\n")[0].strip()
    for marker in ("Question:", "Context:", "Explanation:"):
        text = text.split(marker)[0].strip()
    return text.strip("\"'“”‘’ ")


def _load_squad_like(path: str) -> List[dict]:
    """Flat list of {id, context, question, answers} or the original nested SQuAD format."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return raw
    out = []
    for art in raw["data"]:
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                ans = qa["answers"]
                if not isinstance(ans, dict):
                    ans = {"text": [a["text"] for a in ans], "answer_start": [a["answer_start"] for a in ans]}
                out.append({"id": qa["id"], "context": para["context"], "question": qa["question"], "answers": ans})
    return out


class XQuAD:
    name, default_root = "xquad", "data/downstream/xquad"
    metric_keys = ("f1", "em")

    def languages(self, root):
        return [d for d in _subdirs(root) if os.path.exists(os.path.join(root, d, "validation.json"))]

    def load(self, root, lang):
        return _load_squad_like(os.path.join(root, lang, "validation.json"))

    def prompt(self, ex, cfg):
        return P.qa_prompt(ex["context"], ex["question"], cfg.prompt_style)

    def evaluate(self, model, tok, records, lang, cfg: EvalConfig):
        records = records[:cfg.max_examples] if cfg.max_examples else records
        prompts = [P.wrap_chat(self.prompt(r, cfg), tok, cfg.use_chat_template) for r in records]
        preds: List[Optional[str]] = [None] * len(records)
        for idx in tqdm(length_sorted_batches(len(records), [len(p) for p in prompts], cfg.gen_batch_size),
                        desc=f"xquad[{lang}]"):
            outs = run_oom_safe(idx, lambda ids: generate(model, tok, [prompts[i] for i in ids], cfg.device,
                                                          cfg.max_new_tokens), cfg.min_batch_size)
            for i, o in zip(idx, outs):
                preds[i] = None if o is None else _clean_answer(o)
        rows, em_sum, f1_sum, n = [], 0.0, 0.0, 0
        for r, p in zip(records, preds):
            golds = r["answers"]["text"]
            if p is None:
                rows.append({"id": r["id"], "pred": None, "gold": golds})
                continue
            em, f1 = qa_scores(p, golds, lang)
            em_sum, f1_sum, n = em_sum + em, f1_sum + f1, n + 1
            rows.append({"id": r["id"], "pred": p, "gold": golds, "em": em, "f1": f1})
        metrics = {"f1": 100.0 * f1_sum / n if n else 0.0, "em": 100.0 * em_sum / n if n else 0.0,
                   "num_examples": n, "num_skipped": len(records) - n}
        return metrics, rows

    def overall(self, per_lang):
        return _macro(per_lang, self.metric_keys)

    def english_prompts(self, cfg, root):
        return _sample([self.prompt(r, cfg) for r in self.load(root, "en")], cfg.n_identify, cfg.seed)


# ----------------------------------------------------------------------------------------------- MT
def _clean_translation(text: str) -> str:
    text = re.sub(r"^[A-Za-zÀ-ÖØ-öø-ÿ ]{2,20}:\s*", "", text.strip(), count=1)
    return text.split("\n\n")[0].strip().strip("\"'“”‘’ ")


class MT:
    """Zero-shot translation, corpus spBLEU (flores200 SPM) + chrF++ (+ COMET if --comet_model is set)."""

    name, default_root = "mt", "data/mt_translation"
    metric_keys = ("spbleu", "chrf++", "comet")

    def languages(self, root):
        return sorted(f[:-5] for f in os.listdir(root) if f.endswith(".json") and "-" in f) if os.path.isdir(root) else []

    def load(self, root, pair):
        return read_json_records(os.path.join(root, f"{pair}.json"), list_keys=("data", "records", "examples"))

    def evaluate(self, model, tok, records, pair, cfg: EvalConfig):
        import sacrebleu

        src, tgt = pair.split("-")
        records = records[:cfg.max_examples] if cfg.max_examples else records
        prompts = [P.mt_prompt(r[src], src, tgt, tok, cfg.use_chat_template) for r in records]
        gen_kwargs = {"repetition_penalty": cfg.mt_repetition_penalty,
                      "no_repeat_ngram_size": cfg.mt_no_repeat_ngram_size}
        hyps: List[Optional[str]] = [None] * len(records)
        for idx in tqdm(length_sorted_batches(len(records), [len(p) for p in prompts], cfg.gen_batch_size),
                        desc=f"mt[{pair}]"):
            outs = run_oom_safe(idx, lambda ids: generate(model, tok, [prompts[i] for i in ids], cfg.device,
                                                          cfg.mt_max_new_tokens, **gen_kwargs), cfg.min_batch_size)
            for i, o in zip(idx, outs):
                hyps[i] = None if o is None else _clean_translation(o)
        keep = [i for i, h in enumerate(hyps) if h is not None]
        h, refs = [hyps[i] for i in keep], [records[i][tgt] for i in keep]
        metrics = {"spbleu": sacrebleu.corpus_bleu(h, [refs], tokenize=cfg.bleu_tokenize).score if h else 0.0,
                   "chrf++": sacrebleu.corpus_chrf(h, [refs], word_order=2).score if h else 0.0,
                   "comet": None, "num_examples": len(keep), "num_skipped": len(records) - len(keep)}
        if cfg.comet_model and h:
            from comet import download_model, load_from_checkpoint

            comet = load_from_checkpoint(download_model(cfg.comet_model))
            data = [{"src": records[i][src], "mt": hyps[i], "ref": records[i][tgt]} for i in keep]
            metrics["comet"] = 100.0 * float(comet.predict(data, batch_size=32, gpus=1 if str(cfg.device).startswith("cuda") else 0).system_score)
        rows = [{"id": r.get("id"), "src": r[src], "ref": r[tgt], "hyp": hy} for r, hy in zip(records, hyps)]
        return metrics, rows

    def overall(self, per_lang):
        return _macro(per_lang, self.metric_keys)

    def english_prompts(self, cfg, root):
        raise NotImplementedError("Router Steering identification is not defined for MT")


BENCHMARKS = {"xnli": XNLI(), "xquad": XQuAD(), "mmmlu": MMMLU(), "mt": MT()}
