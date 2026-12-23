"""Push analysed results (tables + figures + raw result JSONs, NO checkpoints) to a Hugging Face DATASET repo that
only stores results. Layout of the repo:

    README.md                          index of every run tag in the repo (regenerated on each push)
    <tag>/README.md                    tables + every figure inline (from collect_and_analyze.py)
    <tag>/tables/                      report.md, tables.tex, summary.json, results_tidy.csv
    <tag>/figures/{main,representation,training,nested_otmoe}/*.png|pdf
    <tag>/raw/<stage>/<arm>/[<task>/]s<seed>/results.json (+ selected.json, DONE.json, config.yaml,
                                                         diagnostics/train_log.jsonl, diag.json)

Each push replaces the whole <tag>/ folder in one commit (stale figures never survive), other tags are untouched.
"""

import glob
import os
import shutil
import tempfile

from otmoe.utils.common import get_logger, load_hf_token

logger = get_logger(__name__)

RAW_PATTERNS = ("*/*/s*/results.json", "*/*/*/s*/results.json", "*/*/s*/selected.json", "align/*/s*/DONE.json",
                "align/*/s*/config.yaml", "align/*/s*/diagnostics/train_log.jsonl", "align/*/s*/mixture/*.json",
                "diag/*/s*/diag.json")


def stage_folder(analysis_dir: str, run_dir: str, dst: str) -> None:
    shutil.copytree(analysis_dir, dst, ignore=shutil.ignore_patterns("DONE.json"), dirs_exist_ok=True)
    for pat in RAW_PATTERNS:
        for f in glob.glob(os.path.join(run_dir, pat)):
            rel = os.path.relpath(f, run_dir)
            if rel.startswith(("analysis", "logs")):
                continue
            os.makedirs(os.path.dirname(os.path.join(dst, "raw", rel)), exist_ok=True)
            shutil.copy2(f, os.path.join(dst, "raw", rel))


def root_readme(repo_id: str, tags, stages) -> str:
    lines = [f"# {repo_id.split('/')[-1]}: results of the OT-MoE clean protocol\n",
             "Results only (tables, figures, raw metric JSONs). Model checkpoints live in their own repos.\n",
             "| run tag | stage | page |", "|---|---|---|"]
    for t in sorted(tags):
        lines.append(f"| `{t}` | {stages.get(t, '')} | [{t}/README.md]({t}/README.md) |")
    return "\n".join(lines) + "\n"


def push_results(analysis_dir: str, run_dir: str, repo_id: str, tag: str, private: bool = True,
                 env_file: str = ".env", stage: str = "final") -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=load_hf_token(env_file, None))
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        dst = os.path.join(tmp, tag)
        stage_folder(analysis_dir, run_dir, dst)
        api.upload_folder(folder_path=dst, repo_id=repo_id, repo_type="dataset", path_in_repo=tag,
                          delete_patterns=["*"], commit_message=f"{tag}: {stage} results")
    files = api.list_repo_files(repo_id, repo_type="dataset")
    tags = sorted({f.split("/")[0] for f in files if "/" in f})
    stages = {}
    for t in tags:   # stage label from each tag's README second line
        try:
            p = api.hf_hub_download(repo_id, f"{t}/README.md", repo_type="dataset")
            with open(p, encoding="utf-8") as f:
                txt = f.read()
            stages[t] = txt.split("Stage: **", 1)[1].split("**", 1)[0] if "Stage: **" in txt else ""
        except Exception:  # noqa: BLE001
            stages[t] = ""
    api.upload_file(path_or_fileobj=root_readme(repo_id, tags, stages).encode(), path_in_repo="README.md",
                    repo_id=repo_id, repo_type="dataset", commit_message="update index")
    url = f"https://huggingface.co/datasets/{repo_id}/tree/main/{tag}"
    logger.info(f"results pushed: {url}")
    return url
