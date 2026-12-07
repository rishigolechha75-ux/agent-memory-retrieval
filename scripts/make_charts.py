"""Render charts from reports/results.json into reports/*.png."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK = "#1f2a30"
GRID = "#d9dde0"
PALETTE = ["#9aa5ab", "#2f6f73", "#c47f2c", "#7d3c58"]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main(path: str = "reports/results.json") -> None:
    res = json.loads(Path(path).read_text())
    cfgs = res["configs"]
    names = list(cfgs)
    out = Path(path).parent

    # 1. overall metrics per configuration
    metrics = [("s_recall_any@5", "Recall-any@5"), ("s_recall_all@5", "Recall-all@5"), ("s_ndcg@10", "NDCG@10")]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(names))
    w = 0.26
    for i, (key, label) in enumerate(metrics):
        vals = [cfgs[n]["overall"][key] for n in names]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=label, color=PALETTE[i + 1])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("session-level score", color=INK)
    ax.set_title(f"LongMemEval-S retrieval, {res['n_questions']} questions", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower right", bbox_to_anchor=(1, 1.0))
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "overall.png", dpi=150)
    plt.close(fig)

    # 2. recall-all@5 by question type for baseline vs best variants
    pick = [n for n in ("bm25-session", "dense-round", "hybrid-rrf", "hybrid-rrf+time") if n in cfgs]
    pick += [n for n in names if "rerank" in n]
    types = list(cfgs[pick[0]]["by_type"])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(types))
    w = 0.8 / len(pick)
    colors = PALETTE + ["#4a5d8c"]
    for i, n in enumerate(pick):
        vals = [cfgs[n]["by_type"][t]["s_recall_all@5"] for t in types]
        ax.bar(x + (i - (len(pick) - 1) / 2) * w, vals, w, label=n, color=colors[i % len(colors)])
    labels = [f"{t.replace('single-session-', 'single-')}\n(n={cfgs[pick[0]]['by_type'][t]['n']})" for t in types]
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall-all@5 (sessions)", color=INK)
    ax.set_title("Where retrieval fails: recall-all@5 by question type", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=len(pick), loc="upper left", bbox_to_anchor=(0, -0.16))
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "by_type.png", dpi=150)
    plt.close(fig)
    print("wrote", out / "overall.png", out / "by_type.png")


if __name__ == "__main__":
    main()
