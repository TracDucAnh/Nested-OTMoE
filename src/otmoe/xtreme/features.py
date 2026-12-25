"""Tokenization for the three head types (decoder-only backbone, right padding, no special tokens added).

seqcls : "<prefix_a><a><prefix_b><b>" -- the first segment is truncated so the second always fits; the head
         reads the LAST token (it has seen the whole input under causal attention).
tokcls : each pre-tokenized word is tokenized on its own (preceded by a space except for the first word and for
         scripts written without spaces); the label sits on the word's LAST piece: under causal attention it is
         the only piece that has seen the whole word (protocol TOKCLS_PROTOCOL; v1 used the first piece).
qa     : "Question: <q>\\nContext: " + context window; the context is cut into overlapping windows (doc stride)
         so the question precedes every context token; start/end labels are token positions in the window
         (0 = answer not in this window).
"""

from typing import Dict, List

from otmoe.xtreme.languages import NO_SPACE_LANGS


def _ids(tok, text: str) -> List[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def seqcls_features(rows, tok, template, max_length: int) -> List[Dict]:
    pa, pb = template
    out = []
    for r in rows:
        b = _ids(tok, pb + str(r["text_b"]).strip())[: max_length // 2]
        a = _ids(tok, pa + str(r["text_a"]).strip())[: max(1, max_length - len(b))]
        out.append({"input_ids": a + b, "label": int(r["label"])})
    return out


def tokcls_features(rows, tok, lang: str, max_length: int) -> List[Dict]:
    sep = "" if lang in NO_SPACE_LANGS else " "
    out = []
    for r in rows:
        ids, labels, word_ids = [], [], []
        for wi, (w, lab) in enumerate(zip(r["tokens"], r["labels"])):
            pieces = _ids(tok, (sep if wi else "") + w) or _ids(tok, " " + w)
            if not pieces or len(ids) + len(pieces) > max_length:
                break
            labels.extend([-100] * (len(pieces) - 1) + [int(lab)])
            word_ids.extend([-1] * (len(pieces) - 1) + [wi])
            ids.extend(pieces)
        # words cut by max_length keep their gold label and count as errors (predicted: label 0)
        out.append({"input_ids": ids, "labels": labels, "word_ids": word_ids, "gold": [int(x) for x in r["labels"]]})
    return out


def qa_features(rows, tok, max_length: int, doc_stride: int = 128, train: bool = False) -> List[Dict]:
    out = []
    for ei, r in enumerate(rows):
        q = _ids(tok, "Question: " + str(r["question"]).strip() + "\nContext:")[:64]
        enc = tok(" " + r["context"], add_special_tokens=False, return_offsets_mapping=True)
        ctx_ids = enc["input_ids"]
        offsets = [(max(0, s - 1), max(0, e - 1)) for s, e in enc["offset_mapping"]]  # undo the leading space
        budget = max(16, max_length - len(q))
        ans_s = ans_e = None
        if r["answers"]["text"]:
            ans_s = r["answers"]["answer_start"][0]
            ans_e = ans_s + len(r["answers"]["text"][0])
        start = 0
        while True:
            end = min(start + budget, len(ctx_ids))
            feat = {"input_ids": q + ctx_ids[start:end], "example": ei, "ctx_start": len(q),
                    "offsets": offsets[start:end]}
            s_pos = e_pos = 0
            if ans_s is not None:
                toks = [i for i, (a, b) in enumerate(offsets[start:end]) if b > ans_s and a < ans_e]
                if toks and offsets[start + toks[0]][0] <= ans_s + 1 and offsets[start + toks[-1]][1] >= ans_e - 1:
                    s_pos, e_pos = len(q) + toks[0], len(q) + toks[-1]
            feat["start"], feat["end"] = s_pos, e_pos
            if not train or s_pos > 0 or end == len(ctx_ids):
                out.append(feat)
            if end == len(ctx_ids):
                break
            start += doc_stride
    return out
