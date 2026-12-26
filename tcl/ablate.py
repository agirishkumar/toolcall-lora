"""Switch parts of a trained adapter off and measure what each part was doing.

python -m tcl.ablate runs/toolace_s0/adapter

The layers are cut into four depth quarters and all 16 on/off combinations are evaluated on BFCL and IFEval,
plus attention-only and MLP-only. A part is switched off by zeroing its B matrix, so every variant is an
ordinary PEFT adapter and one vLLM server holds them all. Raw answers go to runs/ablate, the summary to
results/ablation.json.

The all-off variant is the base model and the all-on variant is the adapter as trained, so comparing them with
the earlier runs of those two (--base, --full) shows how much a score moves between two runs of the same weights.

With --dev-val and --dev-plain each variant also gets two numbers that need no test set: the tool-calling loss
on held-out training data and the KL to the base model on plain prompts. Their rank agreement with the test
scores says whether a variant could have been chosen without looking at the tests.
"""
import argparse
import itertools
import json
import re
import shutil
from math import factorial
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import compare, lora, train
from .common import BASE_MODEL, RESULTS, REVISION, RUNS, jsonl, log, write_json, write_jsonl
from .evaluate import eval_bfcl, eval_ifeval
from .server import VLLMServer

QUARTERS = 4
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
TESTS = ("BFCL simple", "BFCL multiple", "BFCL irrelevance", "BFCL all", "IFEval strict prompt")


def part(key):
    """(layer, module) of one adapter tensor name."""
    m = re.search(r"layers\.(\d+)\.\w+\.(\w+)\.lora_[AB]\.weight$", key)
    return int(m[1]), m[2]


def variants(n_layers):
    """{name: keep(layer, module)}. d1010 keeps depth quarters 1 and 3; d1111 is the whole adapter."""
    out = {}
    for bits in itertools.product((0, 1), repeat=QUARTERS):
        out["d" + "".join(map(str, bits))] = lambda layer, _, bits=bits: bool(bits[layer * QUARTERS // n_layers])
    out["attn"] = lambda _, module: module in ATTN
    out["mlp"] = lambda _, module: module not in ATTN
    return out


def write_variant(src, dst, keep):
    """Copy an adapter with B zeroed wherever keep(layer, module) is false. Returns how many matrices stay on."""
    src, dst = Path(src), Path(dst)
    tensors, on = load_file(src / "adapter_model.safetensors"), 0
    for k in tensors:
        if k.endswith("lora_B.weight"):
            if keep(*part(k)):
                on += 1
            else:
                tensors[k] = tensors[k] * 0
    dst.mkdir(parents=True, exist_ok=True)
    save_file(tensors, dst / "adapter_model.safetensors")
    shutil.copy(src / "adapter_config.json", dst)
    return on


def shapley(value, n=QUARTERS):
    """Each part's exact Shapley share, from value[bits] (a number or an array) for every on/off tuple of n parts."""
    out = []
    for i in range(n):
        share = 0.0
        for bits in itertools.product((0, 1), repeat=n):
            if not bits[i]:
                k = sum(bits)
                with_i = bits[:i] + (1,) + bits[i + 1:]
                share = share + factorial(k) * factorial(n - k - 1) / factorial(n) * (value[with_i] - value[bits])
        out.append(share)
    return out


def shapley_ci(items, reps=10000, seed=0):
    """Shares of the mean score with 95% bootstrap intervals. items[bits]: one score per test item, same order.

    The share is linear in the scores, so each item has its own share and the items are resampled once for all
    16 combinations together. The interval covers the choice of test items, not the run-to-run variation.
    """
    per_item = shapley({b: np.asarray(x, float) for b, x in items.items()})
    draws = np.random.default_rng(seed).integers(0, len(per_item[0]), (reps, len(per_item[0])))
    ci = [np.percentile(x[draws].mean(1), [2.5, 97.5]) for x in per_item]
    return {"share": [round(float(x.mean()), 2) for x in per_item],
            "ci95": [[round(float(lo), 2), round(float(hi), 2)] for lo, hi in ci]}


def rank_agreement(x, y):
    """Spearman correlation: Pearson on the ranks, tied values sharing their mean rank."""
    def ranks(v):
        v = np.asarray(v, float)
        r = np.empty(len(v))
        r[v.argsort()] = np.arange(len(v))
        for u in np.unique(v):
            r[v == u] = r[v == u].mean()
        return r
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def dev_scores(raw, names, val, plain, max_len=2048):
    """{variant: held-out tool-calling loss, KL to the base model on plain prompts}, both per target token."""
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=REVISION)
    data = [[e for e in (train.encode(tok, x, max_len) for x in jsonl(path)) if e] for path in (val, plain)]
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REVISION, dtype=torch.bfloat16).to("cuda")
    cfg = json.loads((raw / names[0] / "adapter" / "adapter_config.json").read_text())
    lora.inject(model, cfg["r"], cfg["lora_alpha"])
    out = {}
    for n in names:
        lora.load_adapter(model, raw / n / "adapter")
        loss = train.validate(model, data[0], tok.pad_token_id, "cuda", 2048)
        kl = train.validate(model, data[1], tok.pad_token_id, "cuda", 1024, train.kl_backward)
        out[n] = {"val_loss": round(loss, 4), "plain_kl": round(kl, 4)}
        log(f"{n} {out[n]}")
    return out


def summarise(raw, names, on, base_dir, full_dir=None, dev=None):
    base, res, scores, tokens = compare.load(base_dir), {}, {}, {}
    for n in names:
        scores[n], rows = compare.load(raw / n), jsonl(raw / n / "ifeval.jsonl")
        tokens[n] = {r["key"]: r["completion_tokens"] for r in rows}
        res[n] = {"matrices_on": on[n], **{t: compare.paired(base[t], scores[n][t]) for t in TESTS},
                  "ifeval_mean_tokens": round(sum(tokens[n].values()) / len(rows), 1),
                  "ifeval_truncated": sum(r["finish"] == "length" for r in rows)}
    out = {"base": base_dir, "variants": res}
    grid = list(itertools.product((0, 1), repeat=QUARTERS))
    name = lambda b: "d" + "".join(map(str, b))
    if all(name(b) in res for b in grid):
        off, whole = name(grid[0]), name(grid[-1])
        column = lambda d, scale: {b: [scale * d[name(b)][i] for i in sorted(d[off], key=str)] for b in grid}
        out["shapley_by_quarter"] = {
            **{t: shapley_ci(column({n: scores[n][t] for n in scores}, 100)) for t in TESTS},
            "ifeval_mean_tokens": shapley_ci(column(tokens, 1))}
        again = {f"{off} against {base_dir}": (base, scores[off])}
        if full_dir:
            again[f"{whole} against {full_dir}"] = (compare.load(full_dir), scores[whole])
        out["same_weights_run_twice"] = {k: {t: compare.paired(a[t], b[t]) for t in TESTS}
                                         for k, (a, b) in again.items()}
    if dev:
        for n in names:
            res[n]["dev"] = dev[n]
        rho = lambda k, t: round(rank_agreement([dev[n][k] for n in names], [res[n][t]["after"] for n in names]), 2)
        out["dev_rank_agreement"] = {"variants": len(names), f"plain_kl with {TESTS[-1]}": rho("plain_kl", TESTS[-1]),
                                     **{f"val_loss with {t}": rho("val_loss", t) for t in TESTS[:-1]}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter")
    ap.add_argument("--raw", default=str(RUNS / "ablate"), help="folder for variant adapters and raw answers")
    ap.add_argument("--out", default=str(RESULTS / "ablation.json"))
    ap.add_argument("--base", default="results/base", help="evaluation folder of the base model")
    ap.add_argument("--full", help="evaluation folder of the whole adapter from an earlier run, as a repeat-run check")
    ap.add_argument("--dev-val", help="held-out tool-calling examples, to score each variant without a test set")
    ap.add_argument("--dev-plain", help="held-out plain examples for the same purpose; goes with --dev-val")
    ap.add_argument("--only", help="comma-separated variant names")
    ap.add_argument("--limit", type=int, default=0, help="first N items per set (smoke test, writes no summary)")
    a = ap.parse_args()
    if bool(a.dev_val) != bool(a.dev_plain):
        ap.error("--dev-val and --dev-plain go together")
    raw = Path(a.raw)
    n_layers = 1 + max(part(k)[0] for k in load_file(Path(a.adapter) / "adapter_model.safetensors"))
    todo = variants(n_layers)
    if a.only:
        todo = {k: todo[k] for k in a.only.split(",")}
    on = {n: write_variant(a.adapter, raw / n / "adapter", keep) for n, keep in todo.items()}
    pending = [n for n in todo if not (raw / n / "ifeval_summary.json").exists()]  # a rerun resumes
    log(f"{len(todo)} variants, {len(pending)} to evaluate")
    if pending:
        with VLLMServer(adapters={n: raw / n / "adapter" for n in pending}) as srv:
            for n in pending:
                for kind, fn in (("bfcl", eval_bfcl), ("ifeval", eval_ifeval)):
                    rows, summary = fn(srv.url, n, a.limit)
                    write_jsonl(raw / n / f"{kind}.jsonl", rows)
                    write_json(raw / n / f"{kind}_summary.json", {"model": n, "result": summary})
    if a.limit:
        return
    cut = [[i for i in range(n_layers) if i * QUARTERS // n_layers == q] for q in range(QUARTERS)]
    dev = dev_scores(raw, list(todo), a.dev_val, a.dev_plain) if a.dev_val else None
    out = {"layers_by_quarter": [[c[0], c[-1]] for c in cut], **summarise(raw, list(todo), on, a.base, a.full, dev)}
    write_json(a.out, out)
    print("| Variant | Matrices on | " + " | ".join(TESTS) + " | IFEval tokens | Truncated |\n"
          + "|---" * (len(TESTS) + 4) + "|")
    for n, r in out["variants"].items():
        print(f"| {n} | {r['matrices_on']} | " + " | ".join(f"{r[t]['after']} %" for t in TESTS)
              + f" | {r['ifeval_mean_tokens']} | {r['ifeval_truncated']} |")
    for k, v in out.get("shapley_by_quarter", {}).items():
        print(f"Share by depth quarter, {k}: " + ", ".join(f"{s:+.1f} ({lo:+.1f} to {hi:+.1f})"
                                                           for s, (lo, hi) in zip(v["share"], v["ci95"])))
    if dev:
        print("Rank agreement of the dev numbers with the tests: " + str(out["dev_rank_agreement"]))
    for k, v in out.get("same_weights_run_twice", {}).items():
        print(f"Items scored differently, {k}: "
              + ", ".join(f"{t} {r['gained'] + r['lost']} of {r['n']}" for t, r in v.items()))


if __name__ == "__main__":
    main()
