"""BFCL v3 simple / multiple / irrelevance: loading, tool-schema conversion and AST-style scoring.

Adapted from the author's prismML-experiments harness. It re-implements BFCL's checker rules, so scores
are comparable inside this repo and not with the official leaderboard.
"""
import json
import re

from .common import DATA, jsonl

CATEGORIES = ("simple", "multiple", "irrelevance")
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "any": "string",
            "int": "integer", "bool": "boolean", "list": "array", "str": "string"}  # last row: ToolACE spellings


def load(category):
    """[(item, ground_truth or None)]"""
    items = jsonl(DATA / "bfcl" / f"BFCL_v3_{category}.json")
    if category == "irrelevance":
        return [(it, None) for it in items]
    gt = {a["id"]: a["ground_truth"] for a in jsonl(DATA / "bfcl/possible_answer" / f"BFCL_v3_{category}.json")}
    return [(it, [_fix_name(gt[it["id"]][0], it["function"])]) for it in items]


def _fix_name(answer, functions):
    """simple_363 names its answer `find_closest` but offers `restaurant_search.find_closest`."""
    name, params = next(iter(answer.items()))
    offered = [f["name"] for f in functions]
    if name not in offered:
        name = next(n for n in offered if n.endswith("." + name))
    return {name: params}


def convert_schema(s):
    s = dict(s)
    if isinstance(s.get("type"), str):
        s["type"] = TYPE_MAP.get(s["type"], s["type"])
    if isinstance(s.get("properties"), dict):
        s["properties"] = {k: convert_schema(v) if isinstance(v, dict) else v for k, v in s["properties"].items()}
    if isinstance(s.get("items"), dict):
        s["items"] = convert_schema(s["items"])
    return s


def safe_name(name):
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def to_tools(functions):
    """(OpenAI-format tools, {sanitised name: original name})"""
    tools, names = [], {}
    for fn in functions:
        safe = safe_name(fn["name"])
        names[safe] = fn["name"]
        tools.append({"type": "function", "function": {
            "name": safe, "description": fn.get("description", ""),
            "parameters": convert_schema(fn["parameters"])}})
    return tools, names


def _norm(s):
    return re.sub(r"[ ,./\-_*^]", "", s).lower()


def _eq(val, cand):
    if isinstance(cand, str) and isinstance(val, str):
        return _norm(val) == _norm(cand)
    if isinstance(cand, bool) or isinstance(val, bool):
        return val is cand
    if isinstance(cand, (int, float)) and isinstance(val, (int, float)):
        return float(val) == float(cand)
    if isinstance(cand, list) and isinstance(val, (list, tuple)):
        return len(val) == len(cand) and all(_eq(v, c) for v, c in zip(val, cand))
    if isinstance(cand, dict) and isinstance(val, dict):
        for k, allowed in cand.items():
            if k in val:
                if not any(a != "" and _eq(val[k], a) for a in allowed):
                    return False
            elif "" not in allowed:
                return False
        return all(k in cand for k in val)
    return val == cand


def _type_ok(val, t):
    number = isinstance(val, (int, float)) and not isinstance(val, bool)
    return {"integer": isinstance(val, int) and not isinstance(val, bool), "float": number, "number": number,
            "string": isinstance(val, str), "boolean": isinstance(val, bool), "array": isinstance(val, list),
            "tuple": isinstance(val, list), "dict": isinstance(val, dict),
            "object": isinstance(val, dict)}.get(t, True)


def check_call(call, functions, ground_truth):
    name, args = call
    gt_name, gt_params = next(iter(ground_truth[0].items()))
    if name != gt_name:
        return False, "wrong function"
    if not isinstance(args, dict):
        return False, "arguments are not an object"
    spec = next(f for f in functions if f["name"] == name)["parameters"]
    props = spec.get("properties", {})
    for r in spec.get("required", []):
        if r not in args:
            return False, "missing required param"
    for k, v in args.items():
        if k not in props:
            return False, "unexpected param"
        if not _type_ok(v, props[k].get("type")):
            return False, "type mismatch"
        if k in gt_params and not any(a != "" and _eq(v, a) for a in gt_params[k]):
            return False, "wrong value"
    for k, allowed in gt_params.items():
        if k not in args and "" not in allowed:
            return False, "missing param"
    return True, "ok"


def score(category, item, gt, message, names):
    """(correct, reason, calls) for one assistant message from a chat-completions response."""
    calls, bad_json = [], 0
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        try:
            calls.append((names.get(fn.get("name"), fn.get("name")), json.loads(fn.get("arguments") or "{}")))
        except json.JSONDecodeError:
            bad_json += 1
    unparsed = "<tool_call>" in (message.get("content") or "") and not calls
    n = len(calls) + bad_json + int(unparsed)
    if category == "irrelevance":
        return (n == 0, "ok" if n == 0 else "called a tool when none fit", calls)
    if bad_json or unparsed:
        return False, "unparseable tool call", calls
    if n != 1:
        return False, "no call" if n == 0 else "more than one call", calls
    ok, reason = check_call(calls[0], item["function"], gt)
    return ok, reason, calls
