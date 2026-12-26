"""Fine-tune the base model with LoRA on prepared tool-calling examples.

python -m tcl.train --train data/train.jsonl --val data/val.jsonl --out runs/r16_s0 --seed 0

Each example is {"messages": [...], "tools": [...], "target": "..."}. The prompt is rendered with the model's
own chat template (thinking off), exactly as vLLM renders it when serving. Loss covers the target only.

With --plain and --plain-val (examples without tools, from tcl.plain), every step also pulls the adapted
model's next-token distribution towards the base model's on one plain batch, so the adapter learns to
change nothing when no tool is offered.
"""
import argparse
import math
import random
import time
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import lora
from .common import BASE_MODEL, REVISION, jsonl, log, write_json, write_jsonl


def encode(tok, ex, max_len):
    """(token ids, index of the first target token), or None when the example is too long."""
    prompt = tok.apply_chat_template(ex["messages"], tools=ex["tools"] or None, tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(ex["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return (p + t, len(p)) if len(p) + len(t) <= max_len else None


def batches(data, token_budget, rng):
    """Group similar lengths under a padded-token budget, then shuffle the groups."""
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]) + rng.random() * 32)
    groups, cur = [], []
    for i in order:
        if cur and len(data[i][0]) * (len(cur) + 1) > token_budget:
            groups.append(cur)
            cur = []
        cur.append(i)
    groups.append(cur)
    rng.shuffle(groups)
    return groups


def tensors(data, idx, pad, device):
    """Padded token ids, attention mask, and the positions whose next token belongs to the target."""
    n = max(len(data[i][0]) for i in idx)
    ids = torch.full((len(idx), n), pad)
    att = torch.zeros((len(idx), n), dtype=torch.long)
    keep = torch.zeros((len(idx), n), dtype=torch.bool)
    for row, i in enumerate(idx):
        seq, start = data[i]
        ids[row, :len(seq)] = torch.tensor(seq)
        att[row, :len(seq)] = 1
        keep[row, start - 1:len(seq) - 1] = True  # position t predicts token t + 1
    return ids.to(device), att.to(device), keep.to(device)


def loss_sum(model, data, idx, pad, device):
    """(summed cross-entropy, token count) over target tokens; logits are computed for those positions only."""
    ids, att, keep = tensors(data, idx, pad, device)
    hidden = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[keep]).float()
    return cross_entropy(logits, ids.roll(-1, 1)[keep], reduction="sum"), int(keep.sum())


def kl_backward(model, data, idx, pad, device, weight=1.0, chunk=256):
    """(summed KL(base || adapted), position count) over target positions, adding weight * its gradient.

    The vocabulary is 152k wide, so the logits of a long plain answer do not fit beside the activations. The
    loss is taken a few hundred positions at a time against detached hidden states, and the gradient
    collected there is pushed through the network once. Under torch.no_grad() it only measures.
    """
    ids, att, keep = tensors(data, idx, pad, device)
    with torch.no_grad(), lora.off(model):
        teacher = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[keep]
    hidden = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[keep]
    leaf = hidden.detach().requires_grad_(hidden.requires_grad)
    total = 0.0
    for i in range(0, len(leaf), chunk):
        with torch.no_grad():
            t = model.lm_head(teacher[i:i + chunk]).float().log_softmax(-1)
        s = model.lm_head(leaf[i:i + chunk]).float().log_softmax(-1)
        kl = (t.exp() * (t - s)).sum()
        if leaf.requires_grad:
            kl.backward()
        total += kl.item()
    if leaf.requires_grad:
        hidden.backward(leaf.grad * weight)
    return total, len(leaf)


@torch.no_grad()
def validate(model, data, pad, device, budget, measure=loss_sum):
    model.eval()
    tot = n = 0
    for g in batches(data, budget, random.Random(0)):
        s, c = measure(model, data, g, pad, device)
        tot, n = tot + float(s), n + c
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    for k, t, d in (("train", str, None), ("val", str, None), ("out", str, None), ("seed", int, 0), ("r", int, 16),
                    ("alpha", int, 32), ("dropout", float, 0.0), ("lr", float, 2e-4), ("epochs", float, 1.0),
                    ("token_budget", int, 2048), ("accum", int, 8), ("max_len", int, 2048), ("evals", int, 4),
                    ("max_steps", int, 0)):
        ap.add_argument("--" + k.replace("_", "-"), type=t, default=d, required=d is None)
    ap.add_argument("--ckpt-every", type=int, default=2, help="checkpoint every Nth layer (1 = all, 0 = none)")
    ap.add_argument("--check-only", action="store_true", help="stop after the memory check")
    ap.add_argument("--plain", help="examples without tools on which the adapter is held to the base model")
    ap.add_argument("--plain-val", help="held-out examples of the same kind; required with --plain")
    ap.add_argument("--plain-weight", type=float, default=1.0, help="weight of the per-token KL to the base model")
    ap.add_argument("--plain-budget", type=int, default=1024, help="padded tokens in the one plain batch per step")
    a = ap.parse_args()
    if bool(a.plain) != bool(a.plain_val):
        ap.error("--plain and --plain-val go together")
    torch.manual_seed(a.seed)
    rng, dev, out = random.Random(a.seed), "cuda", Path(a.out)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=REVISION)
    raw = {s: jsonl(getattr(a, s)) for s in ("train", "val") + (("plain", "plain_val") if a.plain else ())}
    data = {s: [e for e in (encode(tok, x, a.max_len) for x in raw[s]) if e] for s in raw}
    log(", ".join(f"{s} {len(data[s])}/{len(raw[s])}" for s in raw) + f" fit {a.max_len} tokens")

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REVISION, dtype=torch.bfloat16).to(dev)
    params = lora.inject(model, a.r, a.alpha, a.dropout)
    if a.ckpt_every:  # trade a little speed for memory on part of the layers only
        model.gradient_checkpointing_enable({"use_reentrant": False})
        for i, layer in enumerate(model.model.layers):
            layer.gradient_checkpointing = i % a.ckpt_every == 0
    model.train()
    log(f"{sum(p.numel() for p in params) / 1e6:.2f} M trainable of {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    plan = []
    for _ in range(math.ceil(a.epochs)):
        plan += batches(data["train"], a.token_budget, rng)
    plan = plan[:int(len(plan) * a.epochs / math.ceil(a.epochs))]
    pad = tok.pad_token_id
    size = lambda g: len(g) * max(len(data["train"][i][0]) for i in g)
    targets = lambda g: sum(len(data["train"][i][0]) - data["train"][i][1] for i in g)
    for g in sorted(plan, key=size)[-3:] + sorted(plan, key=targets)[-3:]:  # fail now, not an hour in
        s, _ = loss_sum(model, data["train"], g, pad, dev)
        s.backward()
    total = max(len(plan) // a.accum, 1)
    total = min(total, a.max_steps) if a.max_steps else total
    plain_plan = []
    while a.plain and len(plain_plan) < total:  # one plain batch per step, cycling through the set
        plain_plan += batches(data["plain"], a.plain_budget, rng)
    for g in sorted(plain_plan, key=lambda g: len(g) * max(len(data["plain"][i][0]) for i in g))[-3:]:
        kl_backward(model, data["plain"], g, pad, dev)
    opt.zero_grad(set_to_none=True)
    log(f"largest batches fit: peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    if a.check_only:
        return

    def measure():
        """Validation numbers and the score a checkpoint is chosen by: the training objective on held-out data."""
        row = {"val_loss": validate(model, data["val"], pad, dev, a.token_budget)}
        if a.plain:
            row["val_kl"] = validate(model, data["plain_val"], pad, dev, a.plain_budget, kl_backward)
        return row, row["val_loss"] + a.plain_weight * row.get("val_kl", 0.0)

    warm = max(total // 20, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * s / total))))
    every = max(total // a.evals, 1)
    at_best, best = measure()
    hist = [{"step": 0, **at_best}]
    log(f"step 0/{total} val {hist[0]['val_loss']:.4f}")
    seen, t0 = 0, time.time()
    for step in range(1, total + 1):
        micro = plan[(step - 1) * a.accum:step * a.accum]
        n_tok = sum(len(data["train"][i][0]) - data["train"][i][1] for g in micro for i in g)
        tr = 0.0
        for g in micro:
            s, _ = loss_sum(model, data["train"], g, pad, dev)
            (s / n_tok).backward()  # per-token mean over the whole accumulated batch
            tr += s.item() / n_tok
            seen += sum(len(data["train"][i][0]) for i in g)
        kl = None
        if a.plain:
            g = plain_plan[step - 1]
            n_pos = sum(len(data["plain"][i][0]) - data["plain"][i][1] for i in g)
            kl = kl_backward(model, data["plain"], g, pad, dev, a.plain_weight / n_pos)[0] / n_pos
            seen += sum(len(data["plain"][i][0]) for i in g)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        row = {"step": step, "train_loss": tr, "grad_norm": norm, "tok_s": seen / (time.time() - t0)}
        if kl is not None:
            row["train_kl"] = kl
        if step % every == 0 or step == total:
            vals, score = measure()
            row.update(vals)
            if score < best:
                at_best, best = vals, score
                lora.save_adapter(model, out / "adapter", BASE_MODEL, a.r, a.alpha)
        if step % 10 == 0 or "val_loss" in row:
            log(" ".join(f"{k} {v:.4g}" for k, v in row.items()) + f" /{total}")
        hist.append(row)
    write_jsonl(out / "history.jsonl", hist)
    write_json(out / "run.json", {**vars(a), "steps": total, **{"best_" + k: v for k, v in at_best.items()},
                                  "minutes": (time.time() - t0) / 60,
                                  "train_examples": len(data["train"]), "val_examples": len(data["val"]),
                                  "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20})
    log(f"done in {(time.time() - t0) / 60:.1f} min, best {at_best}, peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
