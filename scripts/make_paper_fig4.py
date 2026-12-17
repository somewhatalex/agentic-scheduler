#!/usr/bin/env python3
"""Draw Figure 4 of the report: each task type run alone at 95% load.

    python scripts/make_paper_fig4.py results ../overleaf/figs/fig4_by_type.png

One panel per type (results/type-*.json). Each dot is the percent less mean task time
with ours than with the scheduler on the left; the bar is the 95% interval of the
paired difference, both scaled by that scheduler's mean. Needs matplotlib.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

# Colors and sizes match Figures 1, 2 and 4 as first drawn (6.5 in wide at 300 dpi, 9 pt type).
INK, TITLE, AXIS, GRID, OURS = "#1a1a1a", "#4d4d4d", "#8c8c8c", "#eaeaea", "#1f3a6e"
WIDTH_IN, HEIGHT_IN, DPI = 6.5, 2.35, 300
LOAD = "0.95"
TYPES = [("tool_calling", "Tool calling", 20), ("interactive_agent", "Customer service", 10),
         ("search", "Search", 20)]  # key, title, tick spacing in percent
RIVALS = [("once:gbt", "Predict once"), ("static:gbt", "Predict once, count down"),
          ("plas", "Agentix-style"), ("ssjf", "SSJF stand-in, true lengths")]

plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
    "figure.facecolor": "white", "savefig.facecolor": "white"})


def gains(results, key):
    """[(percent less time with ours, 95% half-width)] for each rival, in RIVALS order."""
    data = json.loads((results / f"type-{key}.json").read_text())["results"]
    rows = {(r["load"], r["policy"]): r for r in data}
    out = []
    for rival, _ in RIVALS:
        difference = rows[LOAD, "step:gbt"]["versus"][rival]
        scale = 100 / rows[LOAD, rival]["mean_response_s"]
        out.append((-difference["mean_s"] * scale, difference["ci95_s"] * scale))
    return out


def percent(value, _):
    return f"{value:.0f}%".replace("-", "\u2212")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    figure, axes = plt.subplots(1, len(TYPES), figsize=(WIDTH_IN, HEIGHT_IN), sharey=True)
    ys = range(len(RIVALS))
    for axis, (key, title, step) in zip(axes, TYPES):
        points = gains(args.results, key)
        for y, (value, half) in zip(ys, points):
            axis.errorbar(value, y, xerr=half, fmt="o", color=OURS, ms=7, lw=1.2, capsize=3,
                          capthick=1.2, zorder=3)
        low = min(min(v - h for v, h in points), 0)
        high = max(max(v + h for v, h in points), 0)
        pad = 0.05 * (high - low)
        axis.set_xlim(low - pad, high + pad)
        axis.xaxis.set_major_locator(MultipleLocator(step))
        axis.xaxis.set_major_formatter(FuncFormatter(percent))
        axis.grid(axis="x", color=GRID, lw=0.8)
        axis.axvline(0, color=INK, lw=1.2, zorder=2)
        axis.set_title(title, loc="left", fontsize=9, fontweight="bold", color=TITLE, pad=6)
    axes[0].set_yticks(list(ys), [name for _, name in RIVALS])
    axes[0].set_ylim(len(RIVALS) - 0.5, -0.5)
    figure.subplots_adjust(left=0.29, right=0.985, top=0.88, bottom=0.25, wspace=0.16)
    figure.text(0.5, 0.03, "Percent less mean task time with ours than with "
                "the named scheduler (negative: ours is slower)", ha="center", va="bottom")
    figure.savefig(args.out, dpi=DPI)
    plt.close(figure)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
