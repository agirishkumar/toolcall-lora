"""LoRA written from scratch, saved in PEFT's on-disk format so vLLM can serve the adapter unmodified.

A wrapped layer computes  W x + (alpha / r) * B(A(dropout(x)))  with W frozen, A random and B zero, so
training starts exactly at the base model.
"""
import contextlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.functional import linear

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout=0.0):
        super().__init__()
        self.base, self.scale = base, alpha / r
        kw = {"device": base.weight.device, "dtype": torch.float32}  # weights and optimiser state stay in fp32
        self.A = nn.Parameter(torch.empty(r, base.in_features, **kw))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, **kw))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)
        self.on = True

    def forward(self, x):
        if not self.on:
            return self.base(x)
        # compute in the model's dtype: an fp32 copy of every input would not fit 6 GB without checkpointing
        h = linear(self.drop(x), self.A.to(x.dtype))
        return self.base(x) + self.scale * linear(h, self.B.to(x.dtype))


def inject(model, r=16, alpha=32, dropout=0.0, targets=TARGETS):
    """Freeze the model and wrap every target linear layer. Returns the trainable parameters."""
    model.requires_grad_(False)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, r, alpha, dropout))
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no target layers found")
    return params


def _wrapped(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


@contextlib.contextmanager
def off(model):
    """Inside the block the model is the frozen base again: the teacher for a distillation loss."""
    wrapped = list(_wrapped(model).values())
    for m in wrapped:
        m.on = False
    try:
        yield model
    finally:
        for m in wrapped:
            m.on = True


def save_adapter(model, path, base_name, r, alpha):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, m in _wrapped(model).items():
        tensors[f"base_model.model.{name}.lora_A.weight"] = m.A.detach().cpu().contiguous()
        tensors[f"base_model.model.{name}.lora_B.weight"] = m.B.detach().cpu().contiguous()
    save_file(tensors, path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_name, "r": r,
        "lora_alpha": alpha, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
        "inference_mode": True, "modules_to_save": None, "use_rslora": False, "use_dora": False,
        "target_modules": sorted({n.rsplit(".", 1)[-1] for n in _wrapped(model)})}, indent=2) + "\n")


def load_adapter(model, path):
    t = load_file(Path(path) / "adapter_model.safetensors")
    for name, m in _wrapped(model).items():
        m.A.data.copy_(t.pop(f"base_model.model.{name}.lora_A.weight"))
        m.B.data.copy_(t.pop(f"base_model.model.{name}.lora_B.weight"))
    if t:
        raise ValueError(f"unused adapter tensors: {list(t)[:3]}")


@torch.no_grad()
def merge(model):
    """Fold every adapter into its base weight and put the plain linear layer back."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                w = child.base.weight
                w.copy_((w.float() + child.scale * child.B @ child.A).to(w.dtype))
                setattr(parent, name, child.base)
    return model
