import json

from tcl import bfcl


def msg(*calls, content=""):
    return {"content": content, "tool_calls": [
        {"function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}} for n, a in calls]}


def first_allowed(v):
    """Turn a BFCL ground-truth entry into one concrete allowed value (nested dicts hold allowed lists)."""
    if isinstance(v, dict):
        return {k: first_allowed(a[0]) for k, a in v.items() if a[0] != ""}
    return [first_allowed(x) for x in v] if isinstance(v, list) else v


def test_ground_truth_answers_score_correct():
    total = good = 0
    for cat in ("simple", "multiple"):
        for item, gt in bfcl.load(cat):
            name, params = next(iter(gt[0].items()))
            args = {k: first_allowed(next(a for a in allowed if a != "")) for k, allowed in params.items()
                    if any(a != "" for a in allowed) and "" not in allowed}
            _, names = bfcl.to_tools(item["function"])
            ok, _, _ = bfcl.score(cat, item, gt, msg((bfcl.safe_name(name), args)), names)
            total, good = total + 1, good + ok
    assert good / total > 0.97, f"{good}/{total}"


def test_wrong_answers_are_rejected():
    item, gt = bfcl.load("simple")[0]
    _, names = bfcl.to_tools(item["function"])
    name, params = next(iter(gt[0].items()))
    args = {k: next(a for a in allowed if a != "") for k, allowed in params.items()}
    safe = bfcl.safe_name(name)
    check = lambda m: bfcl.score("simple", item, gt, m, names)[:2]
    assert check(msg((safe, args)))[0]
    assert check(msg()) == (False, "no call")
    assert check(msg((safe, args), (safe, args))) == (False, "more than one call")
    assert check(msg(("other", args))) == (False, "wrong function")
    assert check(msg((safe, "{oops"))) == (False, "unparseable tool call")
    assert check(msg((safe, {**args, "bogus": 1}))) == (False, "unexpected param")
    assert check(msg(content='<tool_call>{"name": ')) == (False, "unparseable tool call")


def test_irrelevance_wants_no_call():
    item, gt = bfcl.load("irrelevance")[0]
    _, names = bfcl.to_tools(item["function"])
    assert bfcl.score("irrelevance", item, gt, msg(content="I can't do that."), names)[0]
    assert not bfcl.score("irrelevance", item, gt, msg(("x", {})), names)[0]
