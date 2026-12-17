#!/usr/bin/env python3
"""Draw Figure 3 of the report, with panel (a) stacked above panel (b).

    python scripts/make_paper_fig3.py results ../overleaf/figs/fig3_ranking.png

(a) Kendall tau-b among waiting tasks at 95% busy (results/real-nocache.json, ready_tau).
(b) Mean steps left by steps done, per task type (results/progress.json).
Needs matplotlib. The output is replaced.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colors and size match the other report figures (6.5 in wide at 300 dpi).
INK, AXIS, GRID = "#1a1a1a", "#8c8c8c", "#eaeaea"
OURS, OTHER = "#1f3a6e", "#c4c4c4"
WIDTH_IN, DPI = 6.5, 300

RANKED = [("step:gbt", "Ours"), ("plas", "Agentix-style"), ("ssjf", "SSJF stand-in, true lengths"),
          ("once:gbt", "Predict once"), ("static:gbt", "Predict once, count down")]
TYPES = [  # key, label, color, line style, marker
    ("tool_calling", "Tool calling", OURS, "-", "o"),
    ("interactive_agent", "Customer service", "#4d4d4d", (0, (5, 2.5)), "s"),
    ("search", "Search", "#a8a8a8", (0, (1, 2)), "^"),
]

plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.major.size": 4, "ytick.major.size": 0, "xtick.major.width": 0.8,
    "figure.facecolor": "white", "savefig.facecolor": "white", "legend.frameon": False,
    "axes.unicode_minus": True})


def signed(value, digits=2):
    """Format with a true minus sign, as in the report text."""
    return f"{value:.{digits}f}".replace("-", "\u2212")


def ranking(axis, results):
    data = json.loads((results / "real-nocache.json").read_text())["results"]
    rows = {(r["load"], r["policy"]): r for r in data}
    values = [rows["0.95", policy]["ready_tau"] for policy, _ in RANKED]
    ys = range(len(RANKED))
    axis.barh(ys, values, height=0.62, color=[OURS if i == 0 else OTHER for i in ys])
    for y, value in zip(ys, values):
        axis.annotate(signed(value), (max(value, 0), y), xytext=(5, 0), textcoords="offset points",
                      va="center", fontweight="bold" if y == 0 else "normal")
    axis.set_yticks(list(ys), [name for _, name in RANKED])
    axis.get_yticklabels()[0].set_fontweight("bold")
    axis.invert_yaxis()
    axis.axvline(0, color=AXIS, lw=1)
    axis.spines["left"].set_visible(False)
    axis.set_xlim(-0.06, 0.5)
    axis.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    axis.set_xlabel("Ranking score among waiting tasks (Kendall tau-b)")


def steps_left(axis, results):
    data = json.loads((results / "progress.json").read_text())["types"]
    for key, label, color, style, marker in TYPES:
        points = data[key]["by_steps_done"]
        axis.plot([p["steps_done"] for p in points], [p["mean_steps_left"] for p in points],
                  color=color, ls=style, lw=2, marker=marker, ms=6, mec="white", mew=0.8,
                  label=f"{label} (Spearman {signed(data[key]['spearman'])})")
    axis.grid(axis="y", color=GRID, lw=0.8)
    axis.set_ylim(0, 13)
    axis.set_yticks(range(0, 13, 2))
    axis.set_xlim(-0.6, 19.6)
    axis.set_xticks(range(0, 20, 2))
    axis.tick_params(axis="y", length=0)
    axis.set_xlabel("Steps done")
    axis.set_ylabel("Mean steps left")
    axis.legend(loc="upper right", handlelength=3, borderaxespad=0.2, frameon=True,
                facecolor="white", edgecolor="none", framealpha=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(WIDTH_IN, 5.6), gridspec_kw={"height_ratios": [0.85, 1.15], "hspace": 0.45})
    ranking(top, args.results)
    steps_left(bottom, args.results)
    figure.subplots_adjust(left=0.30, right=0.97, top=0.955, bottom=0.09)
    # The bar names need a wide left margin; the line chart does not, so let it use the width.
    box = bottom.get_position()
    bottom.set_position([0.09, box.y0, 0.97 - 0.09, box.height])
    for axis, tag in ((top, "(a)"), (bottom, "(b)")):
        figure.text(0.012, axis.get_position().y1 + 0.012, tag, fontweight="bold", va="bottom")
    figure.savefig(args.out, dpi=DPI)
    plt.close(figure)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
