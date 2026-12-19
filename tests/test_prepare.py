import json

from tcl import prepare

FNS = [{"name": "Market Trends API", "description": "d", "parameters": {"type": "dict", "properties": {
    "trend_type": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}},
    "live": {"type": "bool"}}, "required": ["trend_type"]}},
    {"name": "Market", "description": "d", "parameters": {"type": "dict", "properties": {"n": {"type": "int"}}}}]
SYS = "Intro [not json]. Here is a list of functions in JSON format that you can invoke:\n" + json.dumps(FNS) + ".\nMore [text]."


def row(answer, q="How are the indexes doing today?"):
    return {"system": SYS, "conversations": [{"from": "user", "value": q}, {"from": "assistant", "value": answer}]}


def test_functions_found_among_other_brackets():
    assert prepare.parse_functions(SYS) == FNS and prepare.parse_functions("no list") is None


def test_names_with_spaces_prefixes_and_literals():
    names = [f["name"] for f in FNS]
    got = prepare.parse_calls('[Market Trends API(trend_type="a [b] Market(1)", tags=["x", \'y\'], live=true), Market(n=-3)]', names)
    assert got == [("Market Trends API", {"trend_type": "a [b] Market(1)", "tags": ["x", "y"], "live": True}), ("Market", {"n": -3})]


def test_strings_holding_true_are_untouched():
    assert prepare.parse_calls("[Market(n='true story', m=false)]", ["Market"]) == [("Market", {"n": "true story", "m": False})]


def test_malformed_calls_are_refused():
    for bad in ("[Unknown(a=1)]", "[Market(n=1]", "[Market(3)]", "[]", "[Market(n=foo)]", "text [Market(n=1)]"):
        assert prepare.parse_calls(bad, ["Market"]) is None, bad


def test_convert_kinds_and_drops():
    ex, kind = prepare.convert(row('[Market Trends API(trend_type="x")]'))
    assert kind == "one call" and ex["tools"][0]["function"]["name"] == "Market_Trends_API"
    assert json.loads(ex["target"].split("\n")[1]) == {"name": "Market_Trends_API", "arguments": {"trend_type": "x"}}
    assert prepare.convert(row("Which market do you mean?"))[1] == "no call"
    assert prepare.convert(row("[Market Trends API(live=True)]")) == (None, "call breaks its schema")
