"""Fold an adapter into the base weights: python -m tcl.merge_adapter runs/toolace_s0 (writes runs/toolace_s0/merged)."""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import lora
from .common import BASE_MODEL, REVISION

if __name__ == "__main__":
    run = Path(sys.argv[1])
    cfg = json.loads((run / "adapter/adapter_config.json").read_text())
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REVISION, dtype=torch.bfloat16)
    lora.inject(model, cfg["r"], cfg["lora_alpha"])
    lora.load_adapter(model, run / "adapter")
    lora.merge(model).save_pretrained(run / "merged")
    AutoTokenizer.from_pretrained(BASE_MODEL, revision=REVISION).save_pretrained(run / "merged")
