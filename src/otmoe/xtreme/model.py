"""Task heads on top of the decoder of a (LoRA-wrapped) causal LM. Identical for every arm."""

import os
from typing import Dict, List

import torch
import torch.nn as nn

from otmoe.modeling.moe import get_decoder


class HeadModel(nn.Module):
    def __init__(self, lm, kind: str, num_labels: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lm, self.kind = lm, kind
        self.decoder = get_decoder(lm)
        hidden = self.decoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 2 if kind == "qa" else num_labels)

    def forward(self, input_ids, attention_mask):
        h = self.decoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        h = self.dropout(h.float())
        if self.kind == "seqcls":
            last = attention_mask.sum(1) - 1                                  # right padding
            return self.head(h[torch.arange(h.shape[0], device=h.device), last])
        return self.head(h)                                                   # [B, T, labels] or [B, T, 2]

    # only LoRA + head are trained; this is what a fine-tuned arm saves locally
    def trainable_state(self) -> Dict[str, torch.Tensor]:
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if k in names}

    def load_trainable_state(self, state: Dict[str, torch.Tensor]) -> None:
        missing = [k for k in state if k not in self.state_dict()]
        if missing:
            raise KeyError(f"unknown parameters in saved state: {missing[:3]}")
        self.load_state_dict(state, strict=False)


def collate(feats: List[dict], pad_id: int, device, keys=("label",)):
    n, T = len(feats), max(len(f["input_ids"]) for f in feats)
    ids = torch.full((n, T), pad_id, dtype=torch.long)
    mask = torch.zeros((n, T), dtype=torch.long)
    for i, f in enumerate(feats):
        ids[i, :len(f["input_ids"])] = torch.tensor(f["input_ids"])
        mask[i, :len(f["input_ids"])] = 1
    batch = {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
    if "labels" in keys:
        lab = torch.full((n, T), -100, dtype=torch.long)
        for i, f in enumerate(feats):
            lab[i, :len(f["labels"])] = torch.tensor(f["labels"], dtype=torch.long)
        batch["labels"] = lab.to(device)
    if "label" in keys:
        batch["label"] = torch.tensor([f["label"] for f in feats], device=device)
    if "start" in keys:
        batch["start"] = torch.tensor([f["start"] for f in feats], device=device)
        batch["end"] = torch.tensor([f["end"] for f in feats], device=device)
    return batch


def save_finetuned(model: HeadModel, out_dir: str, meta: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    torch.save({"state": model.trainable_state(), "meta": meta}, os.path.join(out_dir, "finetuned.pt"))


def load_finetuned(model: HeadModel, out_dir: str) -> dict:
    blob = torch.load(os.path.join(out_dir, "finetuned.pt"), map_location="cpu")
    model.load_trainable_state(blob["state"])
    return blob["meta"]
