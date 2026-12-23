"""Small helpers shared by every entry point (no torch.distributed here, see `dist.py`)."""

import gc
import json
import logging
import os
import random
import tempfile
from typing import List, Optional, Sequence

import numpy as np
import torch

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_HF_TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def get_logger(name: str = "otmoe") -> logging.Logger:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format=_LOG_FORMAT)
    return logging.getLogger(name)


logger = get_logger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_oom_error(err: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(err, oom_cls):
        return True
    msg = str(err).lower()
    return isinstance(err, RuntimeError) and ("out of memory" in msg or ("cuda error" in msg and "memory" in msg))


def load_hf_token(env_file: Optional[str] = ".env", cli_token: Optional[str] = None) -> Optional[str]:
    """Priority: --hf_token > environment variable > `.env` file (python-dotenv)."""
    if cli_token:
        return cli_token
    for var in _HF_TOKEN_ENV_VARS:
        if os.environ.get(var):
            return os.environ[var]
    if env_file and os.path.exists(env_file):
        try:
            from dotenv import load_dotenv
        except ImportError:
            logger.warning(f"Found {env_file} but python-dotenv is not installed; HF token not loaded.")
            return None
        load_dotenv(env_file, override=False)
        for var in _HF_TOKEN_ENV_VARS:
            if os.environ.get(var):
                return os.environ[var]
    return None


def read_json_records(path: str, list_keys=("data", "examples", "rows", "train", "test", "validation")) -> list:
    """Read a json file that is either a list of records or a dict wrapping one."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in list_keys:
            if isinstance(data.get(key), list):
                return data[key]
        raise ValueError(f"{path}: dict without any list under keys {list_keys}")
    if not isinstance(data, list):
        raise ValueError(f"{path}: unrecognized json structure")
    return data


def atomic_write_json(path: str, obj, indent: int = 2) -> None:
    """Write json via temp file + os.replace, so a crash never leaves a truncated file."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=indent)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def file_signature(paths: Sequence[str]) -> List:
    """(path, size, mtime) of each file -- part of cache keys, so editing a data file invalidates caches."""
    sig = []
    for p in paths:
        try:
            st = os.stat(p)
            sig.append([os.path.abspath(p), st.st_size, int(st.st_mtime)])
        except OSError:
            sig.append([os.path.abspath(p), None, None])
    return sig


def parse_layers(spec: Optional[str], num_layers: int) -> Optional[List[int]]:
    """'8,9,10' | '8-15' | '0-3,10,12-14' | 'all' (inclusive ranges, 0-indexed blocks) -> sorted list.
    None / '' -> None (caller picks a default)."""
    if spec is None or str(spec).strip() == "":
        return None
    if str(spec).strip().lower() == "all":
        return list(range(num_layers))
    if isinstance(spec, (list, tuple)):
        spec = ",".join(str(s) for s in spec)
    indices = set()
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            if lo > hi:
                raise ValueError(f"layer range '{part}': start > end")
            indices.update(range(lo, hi + 1))
        else:
            indices.add(int(part))
    bad = sorted(i for i in indices if i < 0 or i >= num_layers)
    if bad:
        raise ValueError(f"layers {bad} out of range [0, {num_layers - 1}]")
    if not indices:
        raise ValueError(f"layer spec '{spec}' selects no layer")
    return sorted(indices)


def format_layers(layers: Sequence[int]) -> str:
    """[8, 9, 10, 12] -> '8-10,12'."""
    parts, start, prev = [], None, None
    for i in sorted(layers):
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            parts.append(f"{start}-{prev}" if prev > start else f"{start}")
            start = prev = i
    if start is not None:
        parts.append(f"{start}-{prev}" if prev > start else f"{start}")
    return ",".join(parts)
