"""Paths and the generation settings shared by every evaluation."""
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS, RUNS, LOGS = (ROOT / d for d in ("data", "results", "runs", "logs"))
BASE_MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
# Greedy, thinking off, fixed seed: identical for the base model and every adapter.
GEN = {"temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + "\n")
