import torch
from torch import nn

from tcl import lora


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.other = nn.Linear(8, 8, bias=False), nn.Linear(8, 4)

    def forward(self, x):
        return self.other(torch.tanh(self.q_proj(x)))


def trained(seed=0):
    torch.manual_seed(seed)
    m, x = Tiny(), torch.randn(16, 8)
    base = m(x).detach()
    params = lora.inject(m, r=2, alpha=4)
    assert torch.equal(m(x), base), "an untrained adapter must not change the output"
    frozen = m.q_proj.base.weight.clone()
    opt = torch.optim.AdamW(params, lr=0.05)
    for _ in range(20):
        opt.zero_grad()
        m(x).pow(2).mean().backward()
        opt.step()
    assert torch.equal(m.q_proj.base.weight, frozen) and not torch.allclose(m(x), base)
    return m, x


def test_only_target_layers_train():
    m, _ = trained()
    assert sorted(n for n, p in m.named_parameters() if p.requires_grad) == ["q_proj.A", "q_proj.B"]


def test_merge_matches_adapter():
    m, x = trained()
    want = m(x).detach()
    assert torch.allclose(lora.merge(m)(x), want, atol=1e-5) and isinstance(m.q_proj, nn.Linear)


def test_save_load_round_trip(tmp_path):
    m, x = trained()
    lora.save_adapter(m, tmp_path, "tiny", 2, 4)
    torch.manual_seed(0)
    fresh = Tiny()
    lora.inject(fresh, r=2, alpha=4)
    lora.load_adapter(fresh, tmp_path)
    assert torch.allclose(fresh(x), m(x))


def test_off_gives_the_base_model_and_switches_back():
    m, x = trained()
    with_adapter = m(x).detach()
    with lora.off(m):
        base = m(x).detach()
    assert torch.equal(base, m.other(torch.tanh(m.q_proj.base(x)))) and not torch.allclose(base, with_adapter)
    assert torch.equal(m(x), with_adapter)
