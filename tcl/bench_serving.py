"""Serving benchmark: streaming tool-calling requests against a running vLLM server at rising concurrency.

Reports time to first token, time per output token, end-to-end latency and aggregate throughput. Every
request generates exactly --tokens tokens (ignore_eos), so levels and models are compared on equal work.

python -m tcl.bench_serving --url http://127.0.0.1:8011 --model base --out results/serving_base.json
"""
import argparse
import asyncio
import json
import random
import subprocess
import time

import aiohttp
import numpy as np

from . import bfcl
from .common import GEN, write_json


def gpu(field):
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=" + field, "--format=csv,noheader,nounits"]))


def cool_down(limit, timeout=90):
    """Wait for the GPU to cool so a hot laptop does not penalise whichever model runs second."""
    t0 = time.time()
    while gpu("temperature.gpu") > limit and time.time() - t0 < timeout:
        time.sleep(1)
    return gpu("temperature.gpu")


async def one(session, url, payload):
    t0, first, last, n = time.perf_counter(), None, None, 0
    async with session.post(url + "/v1/chat/completions", json=payload) as r:
        r.raise_for_status()
        async for raw in r.content:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                n = d["usage"]["completion_tokens"]
            if d.get("choices"):
                last = time.perf_counter()
                # the first chunk only announces the role; the second carries the first token
                if first is None and d["choices"][0]["delta"].get("content"):
                    first = last
    return {"ttft": first - t0, "e2e": last - t0, "tpot": (last - first) / max(n - 1, 1), "tokens": n}


async def level(url, payloads, concurrency):
    sem = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=600)) as s:
        async def go(p):
            async with sem:
                return await one(s, url, p)
        t0 = time.perf_counter()
        rows = await asyncio.gather(*(go(p) for p in payloads))
        wall = time.perf_counter() - t0
    q = lambda k, p: round(float(np.percentile([r[k] for r in rows], p)) * 1000, 1)
    return {"concurrency": concurrency, "requests": len(rows), "wall_s": round(wall, 2),
            "output_tok_s": round(sum(r["tokens"] for r in rows) / wall, 1),
            "requests_s": round(len(rows) / wall, 2),
            **{f"{k}_p{p}_ms": q(k, p) for k in ("ttft", "tpot", "e2e") for p in (50, 95)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--levels", default="1,4,16,32,64")
    ap.add_argument("--start-temp", type=int, default=62)
    a = ap.parse_args()
    items = [it for c in ("multiple", "simple") for it, _ in bfcl.load(c)]
    random.Random(0).shuffle(items)  # every level must see the same mix of prompt lengths
    payloads = [{"model": a.model, "messages": it["question"][0], "max_tokens": a.tokens, "stream": True,
                 "stream_options": {"include_usage": True}, "ignore_eos": True, "tool_choice": "none",
                 "tools": bfcl.to_tools(it["function"])[0], **GEN} for it in items]
    levels, out = [int(x) for x in a.levels.split(",")], []
    asyncio.run(level(a.url, payloads[-8:], 8))  # warm-up, not recorded
    for c in levels:
        batch = payloads[:max(24, 4 * c)]  # run the server with --no-prefix-cache: prompts repeat across levels
        start = cool_down(a.start_temp)
        out.append({**asyncio.run(level(a.url, batch, c)), "gpu_start_c": start, "gpu_end_mhz": gpu("clocks.sm")})
        print(json.dumps(out[-1]), flush=True)
    write_json(a.out, {"model": a.model, "output_tokens_per_request": a.tokens, "levels": out})


if __name__ == "__main__":
    main()
