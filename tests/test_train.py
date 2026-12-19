import random

import pytest

transformers = pytest.importorskip("transformers")
from tcl import train  # noqa: E402
from tcl.common import BASE_MODEL, REVISION  # noqa: E402
from tcl.format import render_calls  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
CALLS = [("get_weather", {"city": "São Paulo", "days": 2}), ("get_weather", {"city": "Boston"})]
USER = [{"role": "user", "content": "Weather in São Paulo and Boston?"}]


@pytest.fixture(scope="module")
def tok():
    return transformers.AutoTokenizer.from_pretrained(BASE_MODEL, revision=REVISION, local_files_only=True)


def test_target_matches_chat_template(tok):
    turn = {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": n, "arguments": a}} for n, a in CALLS]}
    full = tok.apply_chat_template(USER + [turn], tools=TOOLS, tokenize=False, enable_thinking=False)
    ids, start = train.encode(tok, {"messages": USER, "tools": TOOLS, "target": render_calls(CALLS)}, 4096)
    assert tok.decode(ids) + "\n" == full
    assert ids == tok(full.rstrip("\n"), add_special_tokens=False)["input_ids"], "split changes tokenisation"
    assert tok.decode(ids[start:]) == render_calls(CALLS) + "<|im_end|>"


def test_too_long_is_dropped(tok):
    assert train.encode(tok, {"messages": USER, "tools": TOOLS, "target": "x"}, 20) is None


def test_batches_cover_everything_once_within_budget():
    data = [([0] * n, 1) for n in random.Random(0).choices(range(10, 500), k=300)]
    groups = train.batches(data, 2048, random.Random(1))
    assert sorted(i for g in groups for i in g) == list(range(300))
    assert all(len(g) == 1 or len(g) * max(len(data[i][0]) for i in g) <= 2048 + 32 * len(g) for g in groups)
