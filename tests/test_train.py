import random
import types

import pytest
import torch

transformers = pytest.importorskip("transformers")
from tcl import lora, train  # noqa: E402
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


class Body(torch.nn.Module):  # stands in for the transformer under model.model
    def __init__(self):
        super().__init__()
        self.emb, self.q_proj = torch.nn.Embedding(50, 8), torch.nn.Linear(8, 8, bias=False)

    def forward(self, input_ids, attention_mask, use_cache):
        return types.SimpleNamespace(last_hidden_state=torch.tanh(self.q_proj(self.emb(input_ids))))


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model, self.lm_head = Body(), torch.nn.Linear(8, 50, bias=False)


def test_kl_backward_matches_the_direct_gradient_in_chunks():
    torch.manual_seed(0)
    m = TinyLM()
    params = lora.inject(m, r=2, alpha=4)
    data = [(list(range(3, 12)), 4), (list(range(20, 27)), 2)]
    assert train.kl_backward(m, data, [0, 1], 0, "cpu") == (0.0, 10), "an untrained adapter equals its base"
    torch.nn.init.normal_(m.model.q_proj.B, std=0.5)
    ids, att, keep = train.tensors(data, [0, 1], 0, "cpu")
    with torch.no_grad(), lora.off(m):
        t = m.lm_head(m.model(ids, att, False).last_hidden_state[keep]).log_softmax(-1)
    s = m.lm_head(m.model(ids, att, False).last_hidden_state[keep]).log_softmax(-1)
    want = (t.exp() * (t - s)).sum()
    (0.3 * want).backward()
    direct = [p.grad.clone() for p in params]
    for p in params:
        p.grad = None
    total, n = train.kl_backward(m, data, [0, 1], 0, "cpu", weight=0.3, chunk=3)
    assert n == 10 and total == pytest.approx(want.item(), rel=1e-5) and total > 0
    assert all(torch.allclose(p.grad, g, atol=1e-6) for p, g in zip(params, direct))
    with torch.no_grad():
        assert train.kl_backward(m, data, [0, 1], 0, "cpu")[0] == pytest.approx(total, rel=1e-5)
