#!/usr/bin/env python3
"""Collect evaluation runs into paper-style tables (one row per run, one column per language + Overall).

    python scripts/collect_results.py results/qwen15_moe                 # markdown on stdout
    python scripts/collect_results.py results/qwen15_moe --latex --order vanilla router_steering sft midalign nested_otmoe

Every sub-directory of the given root that contains a run.json (written by scripts/evaluate.py) is a run.
XQuAD cells are "F1/EM"; the best value of each column is bold.
"""

import argparse
import json
import os

METRIC = {"xnli": ("accuracy",), "mmmlu": ("accuracy",), "xquad": ("f1", "em"), "mt": ("spbleu", "chrf++")}


def load_runs(root):
    runs = {}
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not os.path.exists(os.path.join(path, "run.json")):
            continue
        with open(os.path.join(path, "run.json")) as f:
            label = json.load(f).get("run_name") or name
        benches = {}
        for bench in METRIC:
            s = os.path.join(path, bench, "summary.json")
            if os.path.exists(s):
                with open(s) as f:
                    benches[bench] = json.load(f)
        runs[label] = benches
    return runs


def table(runs, bench, order, latex):
    keys = METRIC[bench]
    langs = sorted({l for r in runs.values() if bench in r for l in r[bench]["per_language"]})
    names = [n for n in order if n in runs] + [n for n in runs if n not in order]
    names = [n for n in names if bench in runs[n]]
    if not names:
        return ""
    cols = langs + ["Overall"]

    def value(name, col):
        s = runs[name][bench]
        m = s["overall"] if col == "Overall" else s["per_language"].get(col)
        return None if not m else tuple(m.get(k) for k in keys)

    best = {}
    for c in cols:
        vals = [value(n, c) for n in names]
        vals = [v[0] for v in vals if v and v[0] is not None]
        best[c] = max(vals) if vals else None

    def cell(name, col):
        v = value(name, col)
        if not v or v[0] is None:
            return "–"
        txt = "/".join(f"{x:.2f}" for x in v if x is not None)
        if best[col] is not None and abs(v[0] - best[col]) < 1e-9:
            txt = f"\\textbf{{{txt}}}" if latex else f"**{txt}**"
        return txt

    title = f"{bench.upper()} ({'/'.join(keys)})"
    if latex:
        lines = [f"% {title}", "\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
                 " & ".join(["Method"] + cols) + " \\\\", "\\midrule"]
        lines += [" & ".join([n.replace("_", "\\_")] + [cell(n, c) for c in cols]) + " \\\\" for n in names]
        lines += ["\\bottomrule", "\\end{tabular}"]
    else:
        lines = [f"### {title}", "| Method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        lines += ["| " + " | ".join([n] + [cell(n, c) for c in cols]) + " |" for n in names]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--latex", action="store_true")
    p.add_argument("--order", nargs="*", default=["vanilla", "router_steering", "sft", "midalign", "nested_otmoe"])
    p.add_argument("--benchmarks", nargs="*", default=list(METRIC))
    args = p.parse_args()
    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"no run.json under {args.root}")
    print("\n\n".join(t for t in (table(runs, b, args.order, args.latex) for b in args.benchmarks) if t))


if __name__ == "__main__":
    main()
