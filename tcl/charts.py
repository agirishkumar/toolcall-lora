"""Draw results/accuracy.png and results/serving.png from the saved JSON files."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .common import RESULTS  # noqa: E402

INK, GRID, BASE, TUNED, THIRD = "#222222", "#dddddd", "#8a8f98", "#1f6feb", "#d9730d"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GRID})


def accuracy():
    tests = json.loads((RESULTS / "comparison.json").read_text())["tests"]
    rows = [("BFCL multiple", "Pick the right tool\nof several"), ("BFCL simple", "Call the one\ntool offered"),
            ("BFCL irrelevance", "Hold back when\nno tool fits"), ("IFEval strict prompt", "Plain instructions\n(IFEval)")]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, (k, _) in enumerate(rows):
        for j, (which, col) in enumerate((("before", BASE), ("after", TUNED))):
            v = tests[k][which]
            ax.bar(i + (j - 0.5) * 0.36, v, 0.34, color=col, label=("Base", "Fine-tuned")[j] if i == 0 else None)
            ax.text(i + (j - 0.5) * 0.36, v + 1.2, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(rows)), [r[1] for r in rows])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Correct (%)")
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncols=2, loc="upper right", bbox_to_anchor=(1, 1.12))
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy.png", dpi=160)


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


if __name__ == "__main__":
    accuracy()
    serving()
