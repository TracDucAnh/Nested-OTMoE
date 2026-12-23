"""The shared alignment set: ONE fixed list of (N-way record, target language) items used by every alignment
method, in the same order, so no method sees different or more parallel data than another.

    records : list of {FLORES code: sentence}, restricted to the alignment languages, English always present
    items   : list of [record index, target code] with target != English; per target language at most
              `per_lang` items, drawn uniformly (seeded) from every record of the sources that has both
              English and the target

English-anchored methods use (record[eng], record[target]); Nested-OTMoE uses the whole record (its other
languages are candidate anchors); continued pre-training uses record[target].
"""

import hashlib
import json
import os
import random
from typing import Dict, List, Sequence

from otmoe.data.parallel import _load_records, _record_texts, canonical_lang, source_paths
from otmoe.utils.common import atomic_write_json, get_logger

logger = get_logger(__name__)

ENGLISH = "eng_Latn"


def build_alignment_set(data_dir: str, sources: Sequence[str], languages: Sequence[str], per_lang: int,
                        seed: int = 42) -> Dict:
    langs = sorted({canonical_lang(l) for l in languages} | {ENGLISH})
    lang_set = set(langs)
    records: List[Dict[str, str]] = []
    origin: List[str] = []
    for name, path in zip(sources, source_paths(data_dir, sources)):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        n0 = len(records)
        for rec in _load_records(path):
            if isinstance(rec, dict):
                texts = _record_texts(rec, lang_set)
                if ENGLISH in texts and len(texts) >= 2:
                    records.append(texts)
                    origin.append(name)
        logger.info(f"[{name}] {len(records) - n0} records with English + another alignment language")

    rng = random.Random(seed)
    by_lang: Dict[str, List[int]] = {l: [] for l in langs if l != ENGLISH}
    for ri, rec in enumerate(records):
        for l in rec:
            if l != ENGLISH:
                by_lang[l].append(ri)
    items, used = [], set()
    for l in sorted(by_lang):
        pool = by_lang[l]
        chosen = sorted(rng.sample(pool, per_lang)) if len(pool) > per_lang else pool
        items.extend([ri, l] for ri in chosen)
        used.update(chosen)
    rng.shuffle(items)

    # keep only the records that are used, re-indexed
    remap = {ri: k for k, ri in enumerate(sorted(used))}
    kept = [records[ri] for ri in sorted(used)]
    kept_origin = [origin[ri] for ri in sorted(used)]
    items = [[remap[ri], l] for ri, l in items]
    counts = {l: 0 for l in by_lang}
    for _, l in items:
        counts[l] += 1
    src_counts = {s: kept_origin.count(s) for s in sources}
    missing = sorted(l for l, c in counts.items() if c == 0)
    body = {"records": kept, "items": items}
    digest = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    manifest = {"sources": list(sources), "languages": langs, "per_lang": per_lang, "seed": seed,
                "n_records": len(kept), "n_items": len(items), "items_per_lang": counts,
                "records_per_source": src_counts, "languages_without_data": missing, "sha256_16": digest}
    return {"manifest": manifest, **body}


def save_alignment_set(obj: Dict, path: str) -> None:
    atomic_write_json(path, obj, indent=None)
    atomic_write_json(os.path.splitext(path)[0] + ".manifest.json", obj["manifest"])


def load_alignment_set(path: str) -> Dict:
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    m = obj["manifest"]
    logger.info(f"alignment set {path}: {m['n_items']} items, {m['n_records']} records, "
                f"{len(m['items_per_lang'])} target languages, sha256 {m['sha256_16']}")
    return obj
