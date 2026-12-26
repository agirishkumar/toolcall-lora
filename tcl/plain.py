"""Plain prompts with the base model's own answers, for holding the adapter still when no tool is offered.

python -m tcl.plain data/dolly/databricks-dolly-15k.jsonl    # writes data/plain_train.jsonl, data/plain_dev.jsonl

Prompts are databricks-dolly-15k instructions (with their context, when present), sampled evenly across its
eight categories. Duplicates, long prompts and anything sharing wording with an IFEval prompt are dropped.
The base model then answers each one under the evaluation settings; answers cut off by the length limit are
dropped. Rows have the shape of training examples, with no tools.
"""
import argparse
import asyncio
import collections
import random

from .common import DATA, GEN, RESULTS, jsonl, log, write_json, write_jsonl
from .evaluate import chat_all
from .prepare import shingles
from .server import VLLMServer


def select(rows, test_prompts, n, seed=0, max_chars=2000):
    """([{prompt, category}], drop counts): n prompts, taken in turn from each category."""
    test = [shingles(p) for p in test_prompts]
    index = collections.defaultdict(set)
    for i, s in enumerate(test):
        for g in s:
            index[g].add(i)
    stats, seen, by_cat = collections.Counter(), set(), collections.defaultdict(list)
    for r in rows:
        prompt = "\n\n".join(x.strip() for x in (r["instruction"], r.get("context") or "") if x.strip())
        sh = shingles(prompt)
        hits = collections.Counter(i for g in sh for i in index.get(g, ()))
        if not prompt:
            stats["dropped: empty"] += 1
        elif len(prompt) > max_chars:
            stats["dropped: too long"] += 1
        elif prompt in seen:
            stats["dropped: duplicate"] += 1
        elif any(c / len(sh | test[i]) > 0.3 for i, c in hits.items()):
            stats["dropped: overlaps IFEval"] += 1
        else:
            seen.add(prompt)
            by_cat[r["category"]].append({"prompt": prompt, "category": r["category"]})
    rng, out = random.Random(seed), []
    pools = [by_cat[c] for c in sorted(by_cat)]
    for p in pools:
        rng.shuffle(p)
    while len(out) < n and any(pools):
        out += [p.pop() for p in pools if p][:n - len(out)]
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-dev", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--url", help="use a running vLLM server instead of starting one")
    a = ap.parse_args()
    ifeval = [r["prompt"] for r in jsonl(DATA / "ifeval_input_data.jsonl")]
    picked, stats = select(jsonl(a.source), ifeval, a.n_train + a.n_dev, a.seed)
    payloads = [{"model": "base", "messages": [{"role": "user", "content": p["prompt"]}], "max_tokens": a.max_tokens,
                 **GEN} for p in picked]
    if a.url:
        out = asyncio.run(chat_all(a.url, payloads))
    else:
        with VLLMServer() as srv:
            out = asyncio.run(chat_all(srv.url, payloads))
    rows, tokens = [], []
    for p, resp in zip(picked, out):
        ch = resp["choices"][0]
        if ch["finish_reason"] != "stop" or not (ch["message"].get("content") or "").strip():
            stats["dropped: answer cut off or empty"] += 1
            continue
        rows.append({"messages": [{"role": "user", "content": p["prompt"]}], "tools": [],
                     "target": ch["message"]["content"], "kind": "plain", "category": p["category"]})
        tokens.append(resp["usage"]["completion_tokens"])
    random.Random(a.seed).shuffle(rows)
    dev, train = rows[:a.n_dev], rows[a.n_dev:]
    write_jsonl(DATA / "plain_train.jsonl", train)
    write_jsonl(DATA / "plain_dev.jsonl", dev)
    report = {"source": a.source, "train": len(train), "dev": len(dev),
              "train_categories": collections.Counter(r["category"] for r in train),
              "answer_tokens_mean": round(sum(tokens) / len(tokens), 1), "answer_tokens_max": max(tokens),
              "dropped": dict(stats.most_common())}
    write_json(RESULTS / "plain_stats.json", report)
    log(str(report))


if __name__ == "__main__":
    main()
