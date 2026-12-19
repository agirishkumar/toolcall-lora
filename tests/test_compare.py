import pytest

from tcl import compare


def test_mcnemar_known_values():
    assert compare.mcnemar(0, 0) == 1.0 and compare.mcnemar(5, 5) == 1.0
    assert compare.mcnemar(10, 0) == pytest.approx(2 / 1024)


def test_paired_counts_and_interval():
    before = {i: i < 50 for i in range(100)}
    r = compare.paired(before, {i: i < 70 for i in range(100)})
    assert (r["before"], r["after"], r["gained"], r["lost"]) == (50, 70, 20, 0)
    assert r["ci95"][0] > 0 and r["ci95"][0] < 20 < r["ci95"][1]


def test_different_items_are_refused():
    with pytest.raises(ValueError):
        compare.paired({1: True}, {2: True})
