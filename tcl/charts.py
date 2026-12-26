"""Draw the charts in results/ (accuracy, serving, ablation, anchored) from the saved JSON files."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .common import RESULTS  # noqa: E402

INK, GRID, BASE, TUNED, THIRD = "#222222", "#dddddd", "#8a8f98", "#1f6feb", "#d9730d"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GRID})


def grouped(series, name, width=7.2):
    """One group of bars per test. series: [(label, colour, {test: percent correct})]."""
    rows = [("BFCL multiple", "Pick the right tool\nof several"), ("BFCL simple", "Call the one\ntool offered"),
            ("BFCL irrelevance", "Hold back when\nno tool fits"), ("IFEval strict prompt", "Plain instructions\n(IFEval)")]
    step = 0.72 / len(series)
    fig, ax = plt.subplots(figsize=(width, 3.4))
    for i, (k, _) in enumerate(rows):
        for j, (label, col, values) in enumerate(series):
            x = i + (j - (len(series) - 1) / 2) * step
            ax.bar(x, values[k], step - 0.02, color=col, label=label if i == 0 else None)
            ax.text(x, values[k] + 1.2, f"{values[k]:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(rows)), [r[1] for r in rows])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Correct (%)")
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncols=len(series), loc="upper right", bbox_to_anchor=(1, 1.12))
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=160)


def tests_of(name):
    return json.loads((RESULTS / name).read_text())["tests"]


def accuracy():
    tests = tests_of("comparison.json")
    grouped([("Base", BASE, {k: v["before"] for k, v in tests.items()}),
             ("Fine-tuned", TUNED, {k: v["after"] for k, v in tests.items()})], "accuracy.png")


def anchored():
    """Base, the first adapter, and the adapter trained with the plain-prompt anchor and merged into the weights."""
    first, second = tests_of("comparison.json"), tests_of("comparison_anchored.json")
    grouped([("Base", BASE, {k: v["before"] for k, v in first.items()}),
             ("Adapter", TUNED, {k: v["after"] for k, v in first.items()}),
             ("Adapter trained with the anchor, merged", THIRD, {k: v["after"] for k, v in second.items()})],
            "anchored.png", 8.4)


def serving():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    for name, label, col, style in (("base", "Base", BASE, "-"), ("merged", "Fine-tuned, merged", TUNED, "--"),
                                    ("adapter", "Fine-tuned, adapter", THIRD, "-")):
        lv = json.loads((RESULTS / f"serving_{name}.json").read_text())["levels"]
        x = [r["concurrency"] for r in lv]
        axes[0].plot(x, [r["output_tok_s"] for r in lv], style, marker="o", color=col, label=label)
        axes[1].plot(x, [r["ttft_p95_ms"] for r in lv], style, marker="o", color=col, label=label)
    for ax, title in zip(axes, ("Output tokens per second", "Time to first token, p95 (ms)")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, x)
        ax.set_ylim(0)
        ax.set_xlabel("Concurrent requests")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "serving.png", dpi=160)


def ablation():
    """What each quarter of the layers adds to the adapter's effect on three tests, with 95% intervals."""
    d = json.loads((RESULTS / "ablation.json").read_text())
    layers = [f"{a}–{b}" for a, b in d["layers_by_quarter"]]
    off, whole = d["variants"]["d0000"], d["variants"]["d1111"]
    panels = (("BFCL multiple", "Pick the right tool of several"), ("BFCL irrelevance", "Hold back when no tool fits"),
              ("IFEval strict prompt", "Plain instructions (IFEval)"))
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.5), sharey=True)
    for ax, (k, title) in zip(axes, panels):
        share, ci = d["shapley_by_quarter"][k]["share"], d["shapley_by_quarter"][k]["ci95"]
        ax.bar(range(4), share, 0.42, color=TUNED)
        ax.vlines(range(4), [lo for lo, _ in ci], [hi for _, hi in ci], color=INK, lw=1)
        for i, (v, (lo, hi)) in enumerate(zip(share, ci)):
            ax.text(i, hi + 0.5 if v >= 0 else lo - 0.5, f"{v:+.1f}".replace("-", "−"), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(4), layers)
        ax.set_xlabel("Layers")
        ax.set_title(f"{title}\n", loc="left", fontsize=10)
        total = f"{whole[k]['after'] - off[k]['after']:+.1f}".replace("-", "−")
        ax.text(0, 1.03, f"whole adapter {total} points", transform=ax.transAxes, fontsize=9, color=BASE)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_ylabel("Share of the adapter's effect (points)")
    axes[0].set_ylim(-9.5, 10.5)
    fig.tight_layout()
    fig.savefig(RESULTS / "ablation.png", dpi=160)


if __name__ == "__main__":
    accuracy()
    serving()
    ablation()
    anchored()
