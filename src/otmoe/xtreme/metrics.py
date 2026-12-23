"""Metrics, computed from per-example units so collect_and_analyze.py can bootstrap them.

accuracy (XNLI, PAWS-X)   unit {"correct": 0/1}
accuracy (UD-POS)         unit {"correct": #correct words, "total": #words}        (word-level accuracy)
f1 (PAN-X)                unit {"tp", "fp", "fn"} per sentence                       (entity-level, IOB2)
f1 / em (QA)              unit {"f1", "em"} per question (SQuAD conventions; F1 on characters for zh/th/ja)
"""

from typing import Dict, List, Sequence

from otmoe.evaluation.benchmarks import qa_scores

CHAR_F1_ALIAS = {"ja": "zh"}  # Japanese is also scored on characters (zh/th already are in qa_scores)


def iob_spans(tags: Sequence[str]) -> set:
    """Entity spans (type, start, end) from IOB2 tags; an I- without a matching opener starts a new span."""
    spans, start, typ = set(), None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != typ):
            if start is not None:
                spans.add((typ, start, i))
            start, typ = (i, t[2:]) if t != "O" else (None, None)
    return spans


def ner_unit(gold: List[str], pred: List[str]) -> Dict[str, int]:
    g, p = iob_spans(gold), iob_spans(pred)
    return {"tp": len(g & p), "fp": len(p - g), "fn": len(g - p)}


def aggregate(units: List[dict], metric: str) -> Dict[str, float]:
    if not units:
        return {}
    if "tp" in units[0]:
        tp, fp, fn = (sum(u[k] for u in units) for k in ("tp", "fp", "fn"))
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        return {"f1": 100.0 * (2 * p * r / (p + r) if p + r else 0.0), "n": len(units)}
    if "total" in units[0]:
        return {"accuracy": 100.0 * sum(u["correct"] for u in units) / max(sum(u["total"] for u in units), 1),
                "n": len(units)}
    if "f1" in units[0]:
        return {"f1": 100.0 * sum(u["f1"] for u in units) / len(units),
                "em": 100.0 * sum(u["em"] for u in units) / len(units), "n": len(units)}
    return {"accuracy": 100.0 * sum(u["correct"] for u in units) / len(units), "n": len(units)}


def qa_unit(pred: str, golds: List[str], lang: str) -> Dict[str, float]:
    em, f1 = qa_scores(pred, golds or [""], CHAR_F1_ALIAS.get(lang, lang))
    return {"f1": f1, "em": float(em)}
