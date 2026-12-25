# modal_runs/app.py
# ─────────────────────────────────────────────────────────────────────────────
# Small OT-MoE diagnostics on Modal (1× A100-80GB) — for checks the Mac cannot run (no disk / no GPU).
# The real experiments still run on the lab servers with scripts/run_plan.py.
# Everything persists in the Modal Volume "otmoe": /vol/hf_cache (models + datasets), /vol/diag (outputs).
#
#   export MODAL_PROFILE=<profile>                    # see ~/.modal.toml; never change the active profile here
#   modal run modal_runs/app.py::diag                 # Stage-2 retrieval measurement on the base model
#   modal run modal_runs/app.py::diag --n 200 --langs de,fr,ar --tag smoke   # a few minutes
#   modal run modal_runs/app.py::anchors              # Nested-OTMoE anchor mixture (FLORES-200)
#   modal run modal_runs/app.py::micro                # sharpness of the micro-OT token plan per eps (after ::anchors)
#
# Output: results/modal_diag/<tag>.json on this machine (and /vol/diag/<tag>.json).
# Only public data is used (base model, XTREME Tatoeba, FLORES-200 public tarball): no HF token is sent to Modal, `.env` is not uploaded.
# Cost control: hard timeouts, no retries.
# ─────────────────────────────────────────────────────────────────────────────

import json
import subprocess
from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parent.parent
VOL = modal.Volume.from_name("otmoe", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0", "transformers==4.56.0", "peft==0.20.0", "accelerate", "safetensors",
                 "sentencepiece", "datasets>=2.19.0,<4.0.0", "huggingface_hub", "numpy", "pyyaml",
                 "python-dotenv", "scipy")
    .env({"HF_HOME": "/vol/hf_cache", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTHONPATH": "/root/project/src"})
    .add_local_dir(PROJECT, "/root/project",
                   ignore=[".env", "**/.env", "venv", ".venv", "data", "runs", "results", "checkpoints", ".git",
                           "**/__pycache__", "*.pdf", "*.png", "docs", "tests"])
)
app = modal.App("otmoe-diag", image=image)
GPU = dict(gpu="A100-80GB", cpu=4, memory=32 * 1024, volumes={"/vol": VOL})


@app.function(**GPU, timeout=45 * 60)
def diag_represent(tag: str = "base", n: int = 1000, langs: str = "", layers: str = "") -> str:
    out = f"/vol/diag/{tag}.json"
    cmd = ["python", "modal_runs/diag_represent.py", "--out", out, "--n", str(n)]
    if langs:
        cmd += ["--langs", langs]
    if layers:
        cmd += ["--layers", layers]
    print("$", " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, cwd="/root/project", check=True)
    finally:
        VOL.commit()
    return Path(out).read_text()


@app.function(**GPU, timeout=30 * 60)
def diag_anchors_remote(n_probe: int = 200) -> str:
    out = "/vol/diag/anchors"
    cmd = ["python", "modal_runs/diag_anchors.py", "--out_dir", out, "--n_probe", str(n_probe)]
    print("$", " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, cwd="/root/project", check=True)
    finally:
        VOL.commit()
    return json.dumps({name: Path(out, name).read_text()
                       for name in ("summary.json", "mixture.json")})


@app.function(**GPU, timeout=30 * 60)
def diag_micro_remote(n: int = 48, mixture: str = "") -> str:
    out = "/vol/diag/micro.json"
    if mixture:                                   # the local results/modal_diag/anchors/mixture.json
        Path("/vol/diag/anchors").mkdir(parents=True, exist_ok=True)
        Path("/vol/diag/anchors/mixture.json").write_text(mixture)
    try:
        subprocess.run(["python", "modal_runs/diag_micro.py", "--out", out, "--n", str(n)], cwd="/root/project",
                       check=True)
    finally:
        VOL.commit()
    return Path(out).read_text()


@app.local_entrypoint()
def micro(n: int = 48):
    """Sharpness of the Nested-OTMoE token plan per eps setting (base model, anchors of ::anchors)."""
    dst = PROJECT / "results" / "modal_diag" / "micro.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    mix = PROJECT / "results" / "modal_diag" / "anchors" / "mixture.json"
    dst.write_text(diag_micro_remote.remote(n=n, mixture=mix.read_text() if mix.exists() else ""))
    print(f"saved {dst}")


@app.function(cpu=4, memory=16 * 1024, volumes={"/vol": VOL}, timeout=20 * 60)
def diag_tokens_remote() -> str:
    out = "/vol/diag/tokens.json"
    try:
        subprocess.run(["python", "modal_runs/diag_tokens.py", "--out", out], cwd="/root/project", check=True)
    finally:
        VOL.commit()
    return Path(out).read_text()


@app.local_entrypoint()
def tokens():
    """Probe-sentence lengths per language on every backbone tokenizer (CPU only, no model download)."""
    dst = PROJECT / "results" / "modal_diag" / "tokens.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(diag_tokens_remote.remote())
    print(f"saved {dst}")


@app.local_entrypoint()
def anchors(n_probe: int = 200):
    """Nested-OTMoE Step 0/1 on Granite-3.1-3B: the anchor mixture of the protocol config."""
    files = json.loads(diag_anchors_remote.remote(n_probe=n_probe))
    dst = PROJECT / "results" / "modal_diag" / "anchors"
    dst.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (dst / name).write_text(text)
    print(f"saved {dst}")


@app.local_entrypoint()
def diag(tag: str = "base", n: int = 1000, langs: str = "", layers: str = ""):
    text = diag_represent.remote(tag=tag, n=n, langs=langs, layers=layers)
    dst = PROJECT / "results" / "modal_diag" / f"{tag}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)
    print(f"saved {dst} ({len(json.loads(text)['langs'])} languages)")
