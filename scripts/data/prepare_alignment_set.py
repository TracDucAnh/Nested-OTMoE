#!/usr/bin/env python3
"""Build the shared alignment set ONCE; every alignment arm reads this exact file.

    python scripts/data/prepare_alignment_set.py                       # FLORES + NTREX + TED, 40 XTREME languages
    python scripts/data/prepare_alignment_set.py --per_lang 2000 --out data/alignment_set/xtreme40.json

Input: data/processed_alignment/{flores,ntrex,ted}.json (scripts/data/process_data.py).
Output: <out> (records + items) and <out>.manifest.json (counts, sha256 -- quote it in the paper).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from otmoe.align.data import build_alignment_set, save_alignment_set  # noqa: E402
from otmoe.xtreme.languages import ISO_TO_FLORES  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="data/processed_alignment")
    p.add_argument("--sources", nargs="+", default=["flores", "ntrex", "ted"])
    p.add_argument("--languages", nargs="+", default=list(ISO_TO_FLORES.values()),
                   help="FLORES codes (default: the 40 XTREME languages)")
    p.add_argument("--per_lang", type=int, default=2000, help="items per target language")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/alignment_set/xtreme40.json")
    a = p.parse_args()
    obj = build_alignment_set(a.data_dir, a.sources, a.languages, a.per_lang, a.seed)
    save_alignment_set(obj, a.out)
    m = obj["manifest"]
    print(f"saved {a.out}: {m['n_items']} items / {m['n_records']} records, sha256 {m['sha256_16']}")
    print("records per source:", m["records_per_source"])
    print("languages without any parallel data:", m["languages_without_data"] or "none")


if __name__ == "__main__":
    main()
