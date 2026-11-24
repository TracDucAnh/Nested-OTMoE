"""Every prompt template of the project, used by BOTH training and evaluation.

Two styles:
    "sft"  -- the format the English task step trains on (SNLI / SQuAD / MMLU). Use it to evaluate any
              model trained by `scripts/train.py` (English-Task-SFT, MidAlign, Nested-OTMoE).
    "base" -- zero-shot prompts for the untouched backbone (Vanilla, Router Steering).

Numbers obtained with different styles are not comparable; result files record the style used.
"""

import string

PROMPT_STYLES = ("base", "sft")
CHOICE_LETTERS = string.ascii_uppercase

# ---------------------------------------------------------------------------------------------- NLI
NLI_LABELS = ["entailment", "neutral", "contradiction"]  # label ids 0, 1, 2
NLI_CANDIDATES = {
    "sft": [" entailment", " neutral", " contradiction"],
    "base": [" True", " Neither", " False"],
}


def nli_prompt(premise: str, hypothesis: str, style: str) -> str:
    # sft strips fields like the training loader; base keeps them byte-identical to the original eval
    if style == "sft":
        premise, hypothesis = str(premise).strip(), str(hypothesis).strip()
        return (
            f"Premise: {premise}\n"
            f"Hypothesis: {hypothesis}\n"
            f"Question: What is the relationship between the premise and the hypothesis? "
            f"Choose one: entailment, neutral, or contradiction.\n"
            f"Answer:"
        )
    return f"{premise}\nQuestion: {hypothesis} True, False, or Neither?\nAnswer:"


# ----------------------------------------------------------------------------------- extractive QA
def qa_prompt(context: str, question: str, style: str) -> str:
    if style == "sft":
        context, question = str(context).strip(), str(question).strip()
        return f"Context: {context}\nQuestion: {question}\nAnswer:"
    return (
        "Answer the question using only the information in the context below. "
        "Give the shortest possible answer, copied verbatim from the context, "
        "with no explanation.\n\n"
        f"Context: {context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


# ---------------------------------------------------------------------------------- multiple choice
def mcq_candidates(n_choices: int = 4):
    return [f" {CHOICE_LETTERS[i]}" for i in range(n_choices)]


def mcq_prompt(question: str, choices, subject: str, style: str) -> str:
    if style == "sft":
        question = str(question).strip()
        choices = [str(c).strip() for c in choices]
    lines = "\n".join(f"{CHOICE_LETTERS[i]}. {c}" for i, c in enumerate(choices))
    if style == "sft":
        subject = str(subject or "").strip()
        if subject:
            header = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
        else:
            header = "The following are multiple choice questions (with answers).\n\n"
        return f"{header}{question}\n{lines}\nAnswer:"
    return f"{question}\n{lines}\nAnswer:"


# ------------------------------------------------------------------------------------- translation
LANG_NAMES = {
    "vi": "Vietnamese", "zh": "Chinese", "sw": "Swahili", "ar": "Arabic", "ht": "Haitian Creole",
    "fr": "French", "wo": "Wolof", "hi": "Hindi", "ur": "Urdu", "en": "English", "de": "German",
    "ja": "Japanese", "es": "Spanish", "ru": "Russian",
}


def mt_prompt(text: str, src: str, tgt: str, tokenizer=None, use_chat_template: bool = False) -> str:
    src_name, tgt_name = LANG_NAMES.get(src, src), LANG_NAMES.get(tgt, tgt)
    content = (
        f"Translate the following text from {src_name} to {tgt_name}. "
        "Output only the translation, with no explanation, notes, or additional text.\n\n"
        f"{src_name}: {text}"
    )
    if use_chat_template and tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True)
    return f"{content}\n{tgt_name}:"


def wrap_chat(prompt: str, tokenizer, use_chat_template: bool) -> str:
    """Optionally wrap a completion prompt in the tokenizer's chat template (instruct backbones)."""
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True)
    return prompt
