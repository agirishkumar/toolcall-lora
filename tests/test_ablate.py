import itertools
import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from tcl import ablate


def key(layer, block, module, ab):
    return f"base_model.model.model.layers.{layer}.{block}.{module}.lora_{ab}.weight"


def test_part_reads_layer_and_module():
    assert ablate.part(key(13, "self_attn", "q_proj", "A")) == (13, "q_proj")
    assert ablate.part(key(0, "mlp", "down_proj", "B")) == (0, "down_proj")


def test_variants_cover_every_depth_combination():
    v = ablate.variants(28)
    assert len(v) == 18
    layers = range(28)
    assert all(v["d1111"](i, "q_proj") for i in layers) and not any(v["d0000"](i, "q_proj") for i in layers)
    assert [i for i in layers if v["d0100"](i, "up_proj")] == list(range(7, 14))
    assert v["attn"](3, "o_proj") and not v["attn"](3, "gate_proj")
    assert v["mlp"](3, "gate_proj") and not v["mlp"](3, "o_proj")


def test_write_variant_zeroes_only_the_dropped_b(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    names = [(0, "self_attn", "q_proj"), (0, "mlp", "up_proj"), (1, "self_attn", "q_proj")]
    tensors = {key(*n, ab): torch.randn(2, 3) for n in names for ab in "AB"}
    save_file(tensors, src / "adapter_model.safetensors")
    (src / "adapter_config.json").write_text(json.dumps({"r": 2}))
    on = ablate.write_variant(src, tmp_path / "dst", lambda layer, module: layer == 0 and module == "q_proj")
    got = load_file(tmp_path / "dst" / "adapter_model.safetensors")
    assert on == 1 and json.loads((tmp_path / "dst" / "adapter_config.json").read_text()) == {"r": 2}
    for n in names:
        assert torch.equal(got[key(*n, "A")], tensors[key(*n, "A")])
        kept = n == names[0]
        assert torch.equal(got[key(*n, "B")], tensors[key(*n, "B")] if kept else torch.zeros(2, 3))


def test_shapley_recovers_an_additive_game_and_splits_an_interaction():
    grid = list(itertools.product((0, 1), repeat=4))
    additive = ablate.shapley({b: 10 + 1 * b[0] + 2 * b[1] + 3 * b[2] - 4 * b[3] for b in grid})
    assert additive == pytest.approx([1, 2, 3, -4])
    both = ablate.shapley({b: 6.0 * (b[0] and b[1]) for b in grid})  # only the pair together is worth anything
    assert both == pytest.approx([3, 3, 0, 0])


def test_shapley_ci_gives_the_share_of_the_mean_and_an_interval_around_it():
    grid = list(itertools.product((0, 1), repeat=4))
    rng = np.random.default_rng(0)
    noise, third = rng.normal(0, 1, 200), rng.normal(0, 2, 200)  # item noise is shared, so it cancels in a share
    items = {b: noise + 5 * b[0] + third * b[2] for b in grid}
    got = ablate.shapley_ci(items, reps=2000)
    of_mean = ablate.shapley({b: v.mean() for b, v in items.items()})
    assert got["share"] == pytest.approx([round(float(x), 2) for x in of_mean])
    assert got["ci95"][0] == [5, 5] and got["ci95"][1] == [0, 0]
    lo, hi = got["ci95"][2]
    assert lo < got["share"][2] < hi and hi - lo > 0.1


def test_rank_agreement_follows_order_only_and_shares_ranks_between_ties():
    assert ablate.rank_agreement([1, 2, 3, 40], [10, 11, 12, 13]) == pytest.approx(1)
    assert ablate.rank_agreement([1, 2, 3, 40], [5, 4, 3, -9]) == pytest.approx(-1)
    assert ablate.rank_agreement([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833)
