"""Synthetic data in the clean-protocol layouts (data/xtreme/*, alignment set, MMMLU) + a tiny GraniteMoE, so the
clean pipeline (align -> represent / zero-shot / fine-tune -> interventions -> collect) runs on CPU in minutes."""

import json
import os
import random

from fixtures import WORDS, _sentence

ISO = {"eng_Latn": "en", "deu_Latn": "de", "fra_Latn": "fr", "vie_Latn": "vi", "zho_Hans": "zh"}


def _jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _qa(lang, rng):
    ctx = _sentence(lang, rng, 30)
    words = ctx.split() if lang != "zho_Hans" else list(ctx)
    ans = words[5]
    return {"id": str(rng.random()), "context": ctx, "question": _sentence(lang, rng, 4),
            "answers": {"text": [ans], "answer_start": [ctx.index(ans)]}}


def make_xtreme(root: str) -> str:
    rng = random.Random(3)
    x = os.path.join(root, "xtreme")
    langs = [l for l in WORDS if l != "eng_Latn"]

    def seq(lang, n):
        return [{"text_a": _sentence(lang, rng), "text_b": _sentence(lang, rng, 4), "label": i % 3} for i in range(n)]

    _jsonl(f"{x}/xnli/train.en.jsonl", seq("eng_Latn", 48))
    for l in WORDS:
        _jsonl(f"{x}/xnli/dev.{ISO[l]}.jsonl", seq(l, 12))
        _jsonl(f"{x}/xnli/test.{ISO[l]}.jsonl", seq(l, 12))
    _jsonl(f"{x}/pawsx/train.en.jsonl", [dict(r, label=r["label"] % 2) for r in seq("eng_Latn", 32)])
    _jsonl(f"{x}/pawsx/dev.en.jsonl", [dict(r, label=r["label"] % 2) for r in seq("eng_Latn", 8)])
    for l in langs[:2]:
        _jsonl(f"{x}/pawsx/test.{ISO[l]}.jsonl", [dict(r, label=r["label"] % 2) for r in seq(l, 8)])

    def tag(lang, n, k):
        rows = []
        for _ in range(n):
            toks = _sentence(lang, rng, 6).split() if lang != "zho_Hans" else list(_sentence(lang, rng, 6))
            rows.append({"tokens": toks, "labels": [rng.randrange(k) for _ in toks]})
        return rows

    for task, k in (("udpos", 17), ("panx", 7)):
        _jsonl(f"{x}/{task}/train.en.jsonl", tag("eng_Latn", 32, k))
        _jsonl(f"{x}/{task}/dev.en.jsonl", tag("eng_Latn", 8, k))
        for l in langs:
            _jsonl(f"{x}/{task}/test.{ISO[l]}.jsonl", tag(l, 8, k))
    _jsonl(f"{x}/squad/train.en.jsonl", [_qa("eng_Latn", rng) for _ in range(24)])
    _jsonl(f"{x}/squad/dev.en.jsonl", [_qa("eng_Latn", rng) for _ in range(6)])
    for d in ("xquad", "mlqa"):
        for l in ("deu_Latn", "zho_Hans"):
            _jsonl(f"{x}/{d}/test.{ISO[l]}.jsonl", [_qa(l, rng) for _ in range(6)])
    _jsonl(f"{x}/tydiqa/train.en.jsonl", [_qa("eng_Latn", rng) for _ in range(16)])
    _jsonl(f"{x}/tydiqa/dev.en.jsonl", [_qa("eng_Latn", rng) for _ in range(4)])
    _jsonl(f"{x}/tydiqa/test.vi.jsonl", [_qa("vie_Latn", rng) for _ in range(4)])
    for d, ls in (("tatoeba", langs), ("bucc", langs[:2])):
        for l in ls:
            _jsonl(f"{x}/{d}/test.{ISO[l]}.jsonl",
                   [{"src": _sentence(l, rng), "tgt": _sentence("eng_Latn", rng)} for _ in range(10)])
    for l in ("vie_Latn", "zho_Hans"):
        for split in ("test", "dev"):
            _jsonl(f"{x}/xcopa/{split}.{ISO[l]}.jsonl",
                   [{"context": _sentence(l, rng), "question": ("cause", "effect")[i % 2],
                     "choices": [_sentence(l, rng, 4), _sentence(l, rng, 4)], "label": i % 2} for i in range(8)])
    # a test language outside the alignment set (like XCOPA ht/qu): reported apart, INCLINE N/A there
    _jsonl(f"{x}/xcopa/test.ht.jsonl", [{"context": _sentence("eng_Latn", rng), "question": ("cause", "effect")[i % 2],
                                        "choices": [_sentence("eng_Latn", rng, 4), _sentence("eng_Latn", rng, 4)],
                                        "label": i % 2} for i in range(8)])
    for l, split in (("eng_Latn", "test"), ("zho_Hans", "test"), ("eng_Latn", "train")):
        _jsonl(f"{x}/xstorycloze/{split}.{ISO[l]}.jsonl",
               [{"context": _sentence(l, rng, 12), "question": None,
                 "choices": [_sentence(l, rng, 4), _sentence(l, rng, 4)], "label": i % 2} for i in range(8)])
    mm = os.path.join(root, "mmmlu", "DE_DE")
    os.makedirs(mm, exist_ok=True)
    with open(os.path.join(mm, "test.json"), "w", encoding="utf-8") as f:
        json.dump([{"Question": _sentence("deu_Latn", rng, 6), "A": "a", "B": "b", "C": "c", "D": "d",
                    "Answer": "ABCD"[i % 4], "Subject": "biology"} for i in range(8)], f)
    for name in ("mmlu_en.json", "mmlu_en_dev.json"):
        with open(os.path.join(root, name), "w", encoding="utf-8") as f:
            json.dump([{"question": _sentence("eng_Latn", rng, 6), "choices": ["a", "b", "c", "d"], "answer": i % 4,
                        "subject": "biology"} for i in range(8)], f)
    return x


def make_tiny_granite(path: str, tokenizer_dir: str) -> str:
    from transformers import AutoTokenizer, GraniteMoeConfig, GraniteMoeForCausalLM

    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    tok.save_pretrained(path)
    cfg = GraniteMoeConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=16, num_hidden_layers=4,
                           num_attention_heads=4, num_key_value_heads=2, num_local_experts=6, num_experts_per_tok=2,
                           max_position_embeddings=512, tie_word_embeddings=True, pad_token_id=tok.pad_token_id,
                           eos_token_id=tok.eos_token_id, bos_token_id=tok.eos_token_id,
                           logits_scaling=6.0)       # as granite-3.1-3b-a800m: logits = lm_head(h) / 6
    GraniteMoeForCausalLM(cfg).save_pretrained(path)
    return path


FT_CONFIG = """defaults:
  lora_r: 4
  lora_alpha: 8
  lora_dropout: 0.0
  lr: 1.0e-3
  head_lr: 1.0e-2
  batch_size: 8
  micro_batch_size: 4
  eval_batch_size: 8
  max_length: 96
  epochs: 1
squad:
  max_length: 64
  doc_stride: 32
tydiqa:
  max_length: 64
  doc_stride: 32
"""

ALIGN_CONFIG = """dtype: float32
tasks: none
lb_loss_coef: 0.01
align_batch_size: 4
align_micro_batch_size: 2
align_max_length: 32
num_train_epochs: 1
learning_rate: 1.0e-3
warmup_ratio: 0.0
layers: all
lora_router: false
include_shared_expert: true
lora_r_attn: 4
lora_r_expert: 4
lora_r_router: 4
lora_alpha: 8
lora_dropout: 0.0
save_steps: 1000
probe_samples: 6
macro_iters: 20
micro_iters: 5
"""
