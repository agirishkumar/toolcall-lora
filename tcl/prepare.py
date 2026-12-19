"""Turn ToolACE conversations into training examples, with overlap against the BFCL test sets removed.

python -m tcl.prepare data/toolace.json        # writes data/train.jsonl, data/val.jsonl, results/data_stats.json

One example per conversation: its first assistant turn. ToolACE writes calls as `[Some API(a="x", b=2)]`
and lists its functions as JSON inside the system prompt; both are parsed strictly and anything that does
not parse, names an unknown function or breaks the declared schema is dropped and counted.
"""
import ast
import collections
import json
import random
import re
import sys

from . import bfcl
from .common import DATA, RESULTS, log, write_json, write_jsonl
from .format import render_calls


def parse_functions(system):
    """First JSON list of function specs found in the system prompt, or None."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"\[\s*\{", system):
        try:
            fns, _ = dec.raw_decode(system, m.start())
        except json.JSONDecodeError:
            continue
        if all(isinstance(f, dict) and f.get("name") and isinstance(f.get("parameters"), dict) for f in fns):
            return fns
    return None


def parse_calls(text, names):
    """`[Name one(a=1), Name two(b="x")]` -> [(name, args)], or None if it is not exactly that.

    Function names may contain spaces, so each known name is swapped for an identifier before ast.parse.
    """
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return None
    ids = {}
    out, pos, quote, depth = [], 0, None, 0
    ordered = sorted(names, key=len, reverse=True)
    while pos < len(text):  # replace names only at call positions, never inside string literals
        c = text[pos]
        if quote:
            if c == "\\":
                out.append(text[pos:pos + 2])
                pos += 2
                continue
            quote = None if c == quote else quote
        elif c in "\"'":
            quote = c
        elif depth == 1:
            hit = next((n for n in ordered if text.startswith(n, pos) and text[pos + len(n):].lstrip()[:1] == "("), None)
            if hit:
                ids[f"f{len(ids)}_"] = hit
                out.append(f"f{len(ids) - 1}_")
                pos += len(hit)
                continue
        if not quote and c in "([{":
            depth += 1
        elif not quote and c in ")]}":
            depth -= 1
        out.append(c)
        pos += 1
    try:
        tree = ast.parse("".join(out), mode="eval").body
    except (SyntaxError, ValueError, MemoryError):
        return None
    if not isinstance(tree, ast.List) or not tree.elts:
        return None
    calls = []
    for e in tree.elts:
        if not (isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in ids) or e.args:
            return None
        try:
            calls.append((ids[e.func.id], {k.arg: _literal(k.value) for k in e.keywords}))
        except (ValueError, TypeError):
            return None
    return calls


def _literal(node):
    if isinstance(node, ast.Name) and node.id in ("true", "false", "null"):
        return {"true": True, "false": False, "null": None}[node.id]
    if isinstance(node, ast.List):
        return [_literal(x) for x in node.elts]
    if isinstance(node, ast.Dict):
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values)}
    return ast.literal_eval(node)


def valid(call, spec):
    """Every required argument present and no undeclared argument."""
    params = spec["parameters"]
    props, req = params.get("properties") or {}, params.get("required") or spec.get("required") or []
    return isinstance(props, dict) and all(k in props for k in call[1]) and all(r in call[1] for r in req)


def shingles(text, n=5):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))} if w else set()


def bfcl_fingerprint():
    """Question shingles and normalised function names of every BFCL item we score on."""
    qs, fns = [], set()
    for cat in bfcl.CATEGORIES:
        for it, _ in bfcl.load(cat):
            qs.append(shingles(" ".join(m["content"] for m in it["question"][0])))
            fns |= {bfcl.safe_name(f["name"]).lower() for f in it["function"]}
    return qs, fns


def convert(row):
    """(example, kind) or (None, reason dropped)."""
    fns = parse_functions(row["system"])
    if not fns:
        return None, "no parseable function list"
    conv = row["conversations"]
    if len(conv) < 2 or conv[0]["from"] != "user" or conv[1]["from"] != "assistant":
        return None, "unexpected turn order"
    by_name = {f["name"]: f for f in fns}
    if len({bfcl.safe_name(n) for n in by_name}) != len(by_name):
        return None, "ambiguous function names"
    try:
        tools, _ = bfcl.to_tools(fns)
    except (KeyError, TypeError, AttributeError):
        return None, "bad schema"
    answer = conv[1]["value"].strip()
    if answer.startswith("["):
        calls = parse_calls(answer, by_name)
        if calls is None:
            return None, "unparseable call"
        if not all(valid(c, by_name[c[0]]) for c in calls):
            return None, "call breaks its schema"
        target = render_calls([(bfcl.safe_name(n), a) for n, a in calls])
        kind = "one call" if len(calls) == 1 else "several calls"
    else:
        target, kind = answer, "no call"
    return {"messages": [{"role": "user", "content": conv[0]["value"]}], "tools": tools, "target": target,
            "kind": kind}, kind


def main(path, n_val=400, seed=0):
    rows = json.loads(open(path).read())
    qs, test_fns = bfcl_fingerprint()
    index = collections.defaultdict(set)
    for i, s in enumerate(qs):
        for g in s:
            index[g].add(i)
    stats, kept, seen = collections.Counter(), [], set()
    for row in rows:
        ex, why = convert(row)
        if ex is None:
            stats["dropped: " + why] += 1
            continue
        text = ex["messages"][0]["content"]
        if text in seen:
            stats["dropped: duplicate question"] += 1
            continue
        seen.add(text)
        sh = shingles(text)
        hits = collections.Counter(i for g in sh for i in index.get(g, ()))
        if any(c / len(sh | qs[i]) > 0.3 for i, c in hits.items()):
            stats["dropped: question overlaps BFCL"] += 1
            continue
        if any(t["function"]["name"].lower() in test_fns for t in ex["tools"]):
            stats["dropped: function name in BFCL"] += 1
            continue
        kept.append(ex)
    random.Random(seed).shuffle(kept)
    val, train = kept[:n_val], kept[n_val:]
    write_jsonl(DATA / "train.jsonl", train)
    write_jsonl(DATA / "val.jsonl", val)
    out = {"source_rows": len(rows), "train": len(train), "val": len(val),
           "train_kinds": collections.Counter(e["kind"] for e in train), "dropped": dict(stats.most_common())}
    write_json(RESULTS / "data_stats.json", out)
    log(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
