"""Evaluate the base model and any adapters on BFCL and IFEval through vLLM.

python -m tcl.evaluate --out results/base                       # base model
python -m tcl.evaluate --adapter run1=runs/run1/adapter --out results/run1
"""
import argparse
import asyncio
import collections
import sys
from pathlib import Path

import aiohttp

from . import bfcl
from .common import DATA, GEN, ROOT, jsonl, log, write_json, write_jsonl
from .route import route
from .server import VLLMServer


async def chat_all(url, payloads, concurrency=32):
    """POST every payload to /v1/chat/completions; results keep the input order."""
    payloads = [route(p) if p["model"] == "routed" else p for p in payloads]
    sem = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        async def one(p):
            async with sem, s.post(url + "/v1/chat/completions", json=p) as r:
                body = await r.json()
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {str(body)[:300]}")
                return body
        return await asyncio.gather(*(one(p) for p in payloads))


def eval_bfcl(url, model, limit=0):
    rows, summary = [], {}
    for cat in bfcl.CATEGORIES:
        data = bfcl.load(cat)[:limit or None]
        prepared = [(it, gt, *bfcl.to_tools(it["function"])) for it, gt in data]
        out = asyncio.run(chat_all(url, [
            {"model": model, "messages": it["question"][0], "tools": tools, "max_tokens": 512, **GEN}
            for it, _, tools, _ in prepared]))
        reasons = collections.Counter()
        for (it, gt, _, names), resp in zip(prepared, out):
            ch = resp["choices"][0]
            ok, reason, calls = bfcl.score(cat, it, gt, ch["message"], names)
            reasons[reason] += 1
            rows.append({"id": it["id"], "category": cat, "correct": ok, "reason": reason, "calls": calls,
                         "content": (ch["message"].get("content") or "")[:500], "finish": ch["finish_reason"],
                         "completion_tokens": resp["usage"]["completion_tokens"]})
        n = len(prepared)
        summary[cat] = {"n": n, "accuracy": round(reasons["ok"] / n, 4), "reasons": dict(reasons.most_common())}
        log(f"{model} BFCL {cat:<11} {reasons['ok']}/{n} = {reasons['ok'] / n:.1%}")
    return rows, summary


def eval_ifeval(url, model, limit=0):
    sys.path.insert(0, str(ROOT / "third_party"))
    import nltk
    nltk.data.path.insert(0, str(DATA / "nltk_data"))
    from instruction_following_eval import evaluation_lib as ev
    items = jsonl(DATA / "ifeval_input_data.jsonl")[:limit or None]
    out = asyncio.run(chat_all(url, [
        {"model": model, "messages": [{"role": "user", "content": it["prompt"]}], "max_tokens": 2048, **GEN}
        for it in items]))
    rows = []
    for it, resp in zip(items, out):
        text = resp["choices"][0]["message"].get("content") or ""
        inp = ev.InputExample(key=it["key"], instruction_id_list=it["instruction_id_list"], prompt=it["prompt"],
                              kwargs=it["kwargs"])
        res = ev.test_instruction_following_strict(inp, {it["prompt"]: text})
        rows.append({"key": it["key"], "response": text, "finish": resp["choices"][0]["finish_reason"],
                     "strict_all": res.follow_all_instructions, "strict_list": res.follow_instruction_list,
                     "completion_tokens": resp["usage"]["completion_tokens"]})
    flat = [x for r in rows for x in r["strict_list"]]
    summary = {"n": len(rows), "strict_prompt": round(sum(r["strict_all"] for r in rows) / len(rows), 4),
               "strict_instruction": round(sum(flat) / len(flat), 4),
               "truncated": sum(r["finish"] == "length" for r in rows)}
    log(f"{model} IFEval {summary}")
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", help="name=path of a PEFT-format LoRA adapter; omit for the base model")
    ap.add_argument("--url", help="use a running vLLM server instead of starting one (start-up takes ~2 min)")
    ap.add_argument("--routed", action="store_true", help="send each request through tcl.route (adapter only with tools)")
    ap.add_argument("--only", choices=["bfcl", "ifeval"])
    ap.add_argument("--limit", type=int, default=0, help="first N items per set (smoke test)")
    a = ap.parse_args()
    adapters = dict([a.adapter.split("=", 1)]) if a.adapter else None
    model = next(iter(adapters)) if adapters else "base"
    model = "routed" if a.routed else model
    out = Path(a.out)

    def run(url):
        for name, fn in (("bfcl", eval_bfcl), ("ifeval", eval_ifeval)):
            if a.only in (None, name):
                rows, summary = fn(url, model, a.limit)
                write_jsonl(out / f"{name}.jsonl", rows)
                write_json(out / f"{name}_summary.json", {"model": model, "adapter": a.adapter, "result": summary})

    if a.url:
        run(a.url)
    else:
        with VLLMServer(adapters=adapters) as srv:
            run(srv.url)


if __name__ == "__main__":
    main()
