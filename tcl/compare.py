"""Paired comparison of two evaluation folders: accuracy, 95% bootstrap interval and exact McNemar p-value.

python -m tcl.compare results/base results/toolace_s0 --out results/comparison.json
"""
import argparse
from math import comb
from pathlib import Path

import numpy as np

from .bfcl import CATEGORIES
from .common import jsonl, write_json


def mcnemar(gained, lost):
    """Two-sided exact test on the items whose outcome changed."""
    n, k = gained + lost, min(gained, lost)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def paired(before, after, seed=0, reps=10000):
    """before / after: {item id: correct}. Differences are in percentage points."""
    if before.keys() != after.keys():
        raise ValueError("the two runs cover different items")
    ids = sorted(before, key=str)
    b, a = (np.array([d[i] for i in ids], float) for d in (before, after))
    draws = np.random.default_rng(seed).integers(0, len(ids), (reps, len(ids)))
    lo, hi = np.percentile((a - b)[draws].mean(1) * 100, [2.5, 97.5])
    gained, lost = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return {"n": len(ids), "before": round(b.mean() * 100, 1), "after": round(a.mean() * 100, 1),
            "diff": round((a - b).mean() * 100, 1), "ci95": [round(lo, 1), round(hi, 1)],
            "gained": gained, "lost": lost, "p": round(mcnemar(gained, lost), 4)}


def load(folder):
    folder = Path(folder)
    rows = jsonl(folder / "bfcl.jsonl")
    out = {f"BFCL {c}": {r["id"]: r["correct"] for r in rows if r["category"] == c} for c in CATEGORIES}
    out["BFCL all"] = {r["id"]: r["correct"] for r in rows}
    out["IFEval strict prompt"] = {r["key"]: r["strict_all"] for r in jsonl(folder / "ifeval.jsonl")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--out")
    a = ap.parse_args()
    x, y = load(a.before), load(a.after)
    res = {k: paired(x[k], y[k]) for k in x}
    print("| Test | Items | Before | After | Change (95% CI) | Gained / lost | p |\n|---|---|---|---|---|---|---|")
    for k, r in res.items():
        print(f"| {k} | {r['n']} | {r['before']} % | {r['after']} % | {r['diff']:+.1f} ({r['ci95'][0]:+.1f} to "
              f"{r['ci95'][1]:+.1f}) | {r['gained']} / {r['lost']} | {r['p']:.3g} |")
    if a.out:
        write_json(a.out, {"before": a.before, "after": a.after, "tests": res})


if __name__ == "__main__":
    main()
