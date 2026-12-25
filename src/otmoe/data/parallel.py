"""N-way parallel data (data/processed_alignment/{flores,ntrex,ted}.json).

Each file is a list of records {"id": ..., "<iso639-3>_<Script>": sentence, ...}. The three sources do
not agree on every code (Swahili is swh_Latn in FLORES but swa_Latn in NTREX, TED writes Arabic as
ara_Arab and some Japanese as jpn_Hira), so codes are canonicalized with LANG_ALIASES before any
per-language bookkeeping.
"""

import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from otmoe.utils.common import get_logger

logger = get_logger(__name__)

SOURCE_FILES = {"flores": "flores.json", "ntrex": "ntrex.json", "ted": "ted.json"}

LANG_ALIASES = {
    "swa_Latn": "swh_Latn",
    "ara_Arab": "arb_Arab",
    "jpn_Hira": "jpn_Jpan",
    "jpn_Kana": "jpn_Jpan",
    "fas_Arab": "pes_Arab",
    "zho_Hani": "zho_Hans",
    "msa_Latn": "zsm_Latn",
    "zlm_Latn": "zsm_Latn",
    "fil_Latn": "tgl_Latn",
}


def canonical_lang(code: str) -> str:
    return LANG_ALIASES.get(code, code)


def _load_records(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return list(data.values()) if isinstance(data, dict) else data


def _record_texts(rec: dict, languages: Optional[set] = None) -> Dict[str, str]:
    """Non-empty sentences of a record keyed by canonical code (first occurrence wins on alias clashes)."""
    out: Dict[str, str] = {}
    for k, v in rec.items():
        if k == "id" or not isinstance(v, str) or not v.strip():
            continue
        lang = canonical_lang(k)
        if languages is not None and lang not in languages:
            continue
        out.setdefault(lang, v.strip())
    return out


def source_paths(data_dir: str, sources: Sequence[str]) -> List[str]:
    paths = []
    for s in sources:
        if s not in SOURCE_FILES:
            raise ValueError(f"unknown alignment source '{s}' (choose from {sorted(SOURCE_FILES)})")
        paths.append(os.path.join(data_dir, SOURCE_FILES[s]))
    return paths


# ------------------------------------------------------------------------------------- MidAlign
def load_bitext_pairs(data_dir: str, sources: Sequence[str], anchor_lang: str = "eng_Latn",
                      pairs_per_lang: Optional[int] = 500, seed: int = 42
                      ) -> Tuple[List[Tuple[str, str, str]], np.ndarray]:
    """(anchor, other, lang) pairs. With pairs_per_lang > 0, each language keeps a uniform random sample of
    `pairs_per_lang` pairs over the union of the sources (reservoir sampling, reproducible given `seed`).
    Returns (pairs, source_index_per_pair)."""
    use_res = bool(pairs_per_lang) and pairs_per_lang > 0
    anchor_lang = canonical_lang(anchor_lang)
    rng = random.Random(seed)
    pairs, src_ids = [], []
    reservoir: Dict[str, List[Tuple[str, str, int]]] = {}
    seen: Dict[str, int] = {}
    for fi, path in enumerate(source_paths(data_dir, sources)):
        if not os.path.exists(path):
            logger.warning(f"missing {path}, skipped")
            continue
        n_valid = 0
        for rec in _load_records(path):
            texts = _record_texts(rec) if isinstance(rec, dict) else {}
            anchor = texts.pop(anchor_lang, None)
            if anchor is None:
                continue
            for lang, other in texts.items():
                n_valid += 1
                if not use_res:
                    pairs.append((anchor, other, lang))
                    src_ids.append(fi)
                    continue
                n = seen.get(lang, 0) + 1
                seen[lang] = n
                bucket = reservoir.setdefault(lang, [])
                if len(bucket) < pairs_per_lang:
                    bucket.append((anchor, other, fi))
                else:
                    j = rng.randrange(n)
                    if j < pairs_per_lang:
                        bucket[j] = (anchor, other, fi)
        logger.info(f"{os.path.basename(path)}: {n_valid} valid {anchor_lang}-x pairs")
    if use_res:
        for lang in sorted(reservoir):
            for a, o, fi in reservoir[lang]:
                pairs.append((a, o, lang))
                src_ids.append(fi)
        logger.info(f"bitext pool: {len(pairs)} pairs over {len(reservoir)} languages "
                    f"(<= {pairs_per_lang} per language, seed {seed})")
    return pairs, np.asarray(src_ids, dtype=np.uint8)


# --------------------------------------------------------------------------------- Nested-OTMoE
def load_nway_records(data_dir: str, sources: Sequence[str], languages: Sequence[str], min_langs: int = 2,
                      max_records: Optional[Dict[str, int]] = None, seed: int = 42) -> List[Dict[str, str]]:
    """N-way tuples restricted to `languages`: list of {lang: sentence} with >= min_langs languages.
    `max_records[source]` caps (uniformly at random) the number of tuples kept from a source."""
    lang_set = {canonical_lang(l) for l in languages}
    out: List[Dict[str, str]] = []
    for name, path in zip(sources, source_paths(data_dir, sources)):
        if not os.path.exists(path):
            logger.warning(f"missing {path}, skipped")
            continue
        recs = []
        for rec in _load_records(path):
            if isinstance(rec, dict):
                texts = _record_texts(rec, lang_set)
                if len(texts) >= min_langs:
                    recs.append(texts)
        cap = (max_records or {}).get(name)
        n_all = len(recs)
        if cap and n_all > cap:
            idx = sorted(random.Random(seed).sample(range(n_all), cap))
            recs = [recs[i] for i in idx]
        sizes = [len(r) for r in recs] or [0]
        logger.info(f"[{name}] {len(recs)}/{n_all} N-way tuples kept (languages per tuple: "
                    f"mean {np.mean(sizes):.1f}, min {min(sizes)}, max {max(sizes)})")
        out.extend(recs)
    return out


def load_probe_texts(data_dir: str, source: str, languages: Sequence[str], n_per_lang: int,
                     seed: int = 42, reference: Optional[str] = None):
    """Unlabeled sentences per language for Stage-0 probing. Taken from the SAME parallel records for every
    language (FLORES covers all), so routing signatures / perplexities are compared on equal content.
    reference: see probe_texts_from_records."""
    langs = [canonical_lang(l) for l in languages]
    keep = set(langs) | ({canonical_lang(reference)} if reference else set())
    records = [_record_texts(r, keep) for r in _load_records(source_paths(data_dir, [source])[0])
               if isinstance(r, dict)]
    return probe_texts_from_records(records, langs, n_per_lang, seed, source, reference)


def probe_texts_from_records(records: Sequence[Dict[str, str]], languages: Sequence[str], n_per_lang: int,
                             seed: int = 42, source: str = "records", reference: Optional[str] = None):
    """Same selection as load_probe_texts, over given N-way records (clean protocol: the shared alignment set,
    so Nested-OTMoE reads no sentence outside the set every arm is trained on). Records covering every language
    (the FLORES part of the set) are preferred, so all languages are probed on the same content.
    reference (e.g. eng_Latn): also return, for every probe sentence, the reference-language sentence of the same
    record -> (texts, refs) with refs[l][i] parallel to texts[l][i] (only records holding the reference are used;
    the parallel-normalized perplexity of Stage 0 divides by the reference length)."""
    langs = [canonical_lang(l) for l in languages]
    ref = canonical_lang(reference) if reference else None
    records = [{l: r[l] for l in set(langs) | ({ref} if ref else set()) if l in r} for r in records]
    if ref:
        records = [r for r in records if ref in r]
    full = [r for r in records if all(l in r for l in langs)]
    pool = full if len(full) >= n_per_lang else records
    order = list(range(len(pool)))
    random.Random(seed).shuffle(order)
    out = {l: [] for l in langs}
    refs = {l: [] for l in langs}
    for i in order:
        for l in langs:
            if len(out[l]) < n_per_lang and l in pool[i]:
                out[l].append(pool[i][l])
                if ref:
                    refs[l].append(pool[i][ref])
        if all(len(v) >= n_per_lang for v in out.values()):
            break
    missing = [l for l, v in out.items() if not v]
    if missing:
        raise ValueError(f"no probe sentence for {missing} in {source}")
    if ref:
        return out, refs
    return out
