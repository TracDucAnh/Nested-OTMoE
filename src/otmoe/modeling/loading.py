"""Tokenizer / model / adapter loading."""

from typing import Optional

import torch

from otmoe.utils.common import get_logger, load_hf_token

logger = get_logger(__name__)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _transformers_at_least(version: str) -> bool:
    import transformers
    from packaging.version import Version

    return Version(transformers.__version__.split("+")[0]) >= Version(version)


def load_tokenizer(name_or_path: str, padding_side: str = "right", trust_remote_code: bool = True):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


def load_model(name_or_path: str, dtype: str = "bfloat16", device: Optional[torch.device] = None,
               device_map: Optional[str] = None, attn_implementation: Optional[str] = "sdpa",
               trust_remote_code: bool = True):
    """`device_map="auto"` (evaluation, may shard over GPUs) or `device` (training: one full copy per rank,
    loaded straight onto that GPU to avoid a CPU copy per rank)."""
    from transformers import AutoModelForCausalLM

    kwargs = dict(trust_remote_code=trust_remote_code)
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    kwargs["dtype" if _transformers_at_least("4.56.0") else "torch_dtype"] = DTYPES[dtype]
    if device_map is not None:
        return AutoModelForCausalLM.from_pretrained(name_or_path, device_map=device_map, **kwargs)
    model = None
    if device is not None and device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        try:
            model = AutoModelForCausalLM.from_pretrained(name_or_path, device_map={"": idx}, **kwargs)
        except (ImportError, ValueError) as e:
            logger.warning(f"direct GPU load failed ({e}); loading on CPU first")
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(name_or_path, **kwargs)
    if device is not None:
        model.to(device)
    return model


def attach_adapter(model, adapter: str, revision: Optional[str] = None, merge: bool = False,
                   env_file: str = ".env", hf_token: Optional[str] = None):
    """Attach a trained LoRA adapter (local checkpoint dir or Hugging Face Hub repo id)."""
    from peft import PeftModel

    token = load_hf_token(env_file, hf_token)
    logger.info(f"attaching adapter {adapter} (revision={revision or 'main'})")
    model = PeftModel.from_pretrained(model, adapter, revision=revision, token=token)
    if merge:
        model = model.merge_and_unload()
    return model


def load_backbone(name_or_path: str, init_adapter: Optional[str] = None, dtype: str = "bfloat16",
                  device: Optional[torch.device] = None, device_map: Optional[str] = None,
                  attn_implementation: Optional[str] = "sdpa", revision: Optional[str] = None,
                  env_file: str = ".env", hf_token: Optional[str] = None):
    """Backbone for the downstream stages: the base model, with an alignment adapter (local dir or Hub repo)
    merged into its weights when `init_adapter` is given. The result is a plain causal LM."""
    model = load_model(name_or_path, dtype, device=device, device_map=device_map,
                       attn_implementation=attn_implementation)
    if init_adapter:
        model = attach_adapter(model, init_adapter, revision=revision, merge=True, env_file=env_file,
                               hf_token=hf_token)
    return model
