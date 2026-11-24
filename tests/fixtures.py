"""Tiny random Qwen2-MoE + byte-level tokenizer + synthetic data with the real file layouts, so the whole
pipeline (train / probe / evaluate) runs on CPU in seconds."""

import json
import os
import random

LANGS = {  # FLORES-style code -> short code used by XNLI/XQuAD folders
    "eng_Latn": "en", "deu_Latn": "de", "fra_Latn": "fr", "vie_Latn": "vi", "zho_Hans": "zh",
}
WORDS = {
    "eng_Latn": "the cat sees a dog in the house today and then runs away fast".split(),
    "deu_Latn": "die katze sieht einen hund im haus heute und dann rennt sie schnell weg".split(),
    "fra_Latn": "le chat voit un chien dans la maison aujourd hui et puis court vite".split(),
    "vie_Latn": "con mèo nhìn thấy một con chó trong nhà hôm nay rồi chạy nhanh".split(),
    "zho_Hans": list("猫今天在房子里看到一只狗然后跑得很快"),
}


def _sentence(lang, rng, n=8):
    sep = "" if lang == "zho_Hans" else " "
    return sep.join(rng.choice(WORDS[lang]) for _ in range(n))


def _dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def make_tiny_model(path: str) -> str:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2MoeConfig, Qwen2MoeForCausalLM

    rng = random.Random(0)
    corpus = [_sentence(l, rng, 12) for l in WORDS for _ in range(50)]
    corpus += ["Premise: Hypothesis: Question: Answer: Context: entailment neutral contradiction True False Neither "
               "A B C D The following are multiple choice questions (with answers) about Translate"]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"],
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    hf_tok.save_pretrained(path)
    config = Qwen2MoeConfig(vocab_size=len(hf_tok), hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                            shared_expert_intermediate_size=32, num_hidden_layers=6, num_attention_heads=4,
                            num_key_value_heads=2, num_experts=8, num_experts_per_tok=2, max_position_embeddings=512,
                            decoder_sparse_step=1, mlp_only_layers=[], tie_word_embeddings=False)
    Qwen2MoeForCausalLM(config).save_pretrained(path)
    return path


def make_data(root: str) -> str:
    rng = random.Random(1)
    # N-way parallel sources (TED uses alias codes on purpose: ara/swa-style canonicalization path)
    for src, n in (("flores", 30), ("ntrex", 20), ("ted", 20)):
        recs = []
        for i in range(n):
            rec = {"id": f"{src}_{i}"}
            for lang in WORDS:
                if src == "ted" and lang == "zho_Hans" and i % 2:
                    continue
                rec[lang] = _sentence(lang, rng)
            recs.append(rec)
        _dump(os.path.join(root, "processed_alignment", f"{src}.json"), recs)
    # English task SFT
    _dump(os.path.join(root, "english_task/snli/train.json"),
          [{"premise": _sentence("eng_Latn", rng), "hypothesis": _sentence("eng_Latn", rng, 4), "label": i % 3}
           for i in range(40)])
    squad = []
    for i in range(40):
        ctx = _sentence("eng_Latn", rng, 20)
        ans = ctx.split()[3]
        squad.append({"id": str(i), "context": ctx, "question": "what is it", "answers": {
            "text": [ans], "answer_start": [ctx.index(ans)]}})
    _dump(os.path.join(root, "english_task/squad/train.json"), squad)
    mmlu = [{"question": _sentence("eng_Latn", rng, 6), "choices": [_sentence("eng_Latn", rng, 2) for _ in range(4)],
             "answer": i % 4, "subject": "high_school_biology"} for i in range(40)]
    _dump(os.path.join(root, "english_task/mmlu/auxiliary_train.json"), mmlu)
    _dump(os.path.join(root, "english_task/mmlu/test.json"), mmlu[:10])
    # downstream
    for code in ("eng_Latn", "deu_Latn"):
        short = LANGS[code]
        _dump(os.path.join(root, f"downstream/xnli/{short}/test.json"),
              [{"premise": _sentence(code, rng), "hypothesis": _sentence(code, rng, 4), "label": i % 3}
               for i in range(6)])
        qa = []
        for i in range(4):
            ctx = _sentence(code, rng, 12)
            ans = ctx.split()[2]
            qa.append({"id": f"{short}{i}", "context": ctx, "question": _sentence(code, rng, 3),
                       "answers": {"text": [ans], "answer_start": [ctx.index(ans)]}})
        _dump(os.path.join(root, f"downstream/xquad/{short}/validation.json"), qa)
    _dump(os.path.join(root, "downstream/mmmlu/DE_DE/test.json"),
          [{"Question": _sentence("deu_Latn", rng, 6), "A": "a", "B": "b", "C": "c", "D": "d", "Answer": "ABCD"[i % 4],
            "Subject": "abstract_algebra"} for i in range(6)])
    _dump(os.path.join(root, "mt_translation/vi-zh.json"),
          [{"id": f"m{i}", "vi": _sentence("vie_Latn", rng), "zh": _sentence("zho_Hans", rng)} for i in range(4)])
    return root
