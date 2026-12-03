#!/usr/bin/env python3
"""Draw every chart in docs/figures from the result files in results/.

    python scripts/make_figures.py results docs/figures

Needs matplotlib (python -m pip install matplotlib). Existing charts are replaced.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OURS, OTHER = "#257de0", "#b9b9b9"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LOADS = [("batch", "All at once"), ("0.8", "80% busy"), ("0.9", "90% busy"), ("0.95", "95% busy")]
TYPES = [("tool_calling", "Tool calling", BLUE), ("interactive_agent", "Customer service", ORANGE),
         ("search", "Search", AQUA)]
RIVALS = [("once:gbt", "Guess once"), ("static:gbt", "Guess once, count down"),
          ("plas", "Agentix-style"), ("ssjf", "SSJF, true lengths")]

plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "figure.facecolor": "white", "savefig.facecolor": "white", "legend.frameon": False})


def load(folder, name):
    data = json.loads((folder / f"{name}.json").read_text())
    return {(row["load"], row["policy"]): row for row in data["results"]}


def gain(rows, load, rival, ours="step:gbt"):
    """(percent less time than the rival, half-width of its 95% range)."""
    difference = rows[load, ours]["versus"][rival]
    scale = 100 / rows[load, rival]["mean_response_s"]
    return -difference["mean_s"] * scale, difference["ci95_s"] * scale


def finish(figure, title, subtitle, path, top=0.84):
    figure.subplots_adjust(top=top)
    figure.text(0.02, 0.965, title, fontsize=15, fontweight="bold", va="top")
    figure.text(0.02, 0.965 - 0.36 / figure.get_figheight(), subtitle, fontsize=11, color=MUTED,
                va="top")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def mean_time(folder, out):
    rows = load(folder, "real-nocache")
    names = [("fcfs", "First come, first served"), ("static:gbt", "Guess once, count down"),
             ("once:gbt", "Guess once"), ("ssjf-noisy", "SSJF, made-up errors"),
             ("plas", "Agentix-style"), ("ssjf", "SSJF, true lengths"),
             ("step:gbt", "Guess every step (ours)"), ("oracle", "Perfect guesses (target)")]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for axis, (key, label) in zip(axes, [("batch", "All at once"), ("0.95", "95% busy")]):
        values = [rows[key, p]["mean_response_s"] for p, _ in names]
        axis.barh(range(len(names)), values, height=0.55,
                  color=[OURS if p == "step:gbt" else OTHER for p, _ in names])
        for y, value in enumerate(values):
            axis.text(value + max(values) * 0.015, y, f"{value:,.0f} s", va="center", fontsize=10.5)
        axis.set_yticks(range(len(names)), [n for _, n in names])
        axis.set_xlim(0, max(values) * 1.18)
        axis.set_xticks([])
        axis.spines["bottom"].set_visible(False)
        axis.set_title(label, loc="left", fontsize=11, color=MUTED)
    figure.subplots_adjust(left=0.22, right=0.98, bottom=0.04, wspace=0.08)
    finish(figure, "Average time to finish a task", "Simulated seconds, lower is better. Real "
           "data mix, measured speeds, no cache.", out / "mean-time.png", 0.77)


def dots(axis, names, points, color=OURS):
    for y, (_, (value, half)) in enumerate(zip(names, points)):
        axis.plot([value - half, value + half], [y, y], color=color, lw=2, solid_capstyle="round")
        axis.plot(value, y, "o", ms=9, color=color, mec="white", mew=1.6)
    axis.axvline(0, color=MUTED, lw=1)
    axis.grid(axis="x")
    axis.spines["left"].set_visible(False)
    axis.set_ylim(len(names) - 0.5, -0.5)
    axis.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")


def gain_by_load(folder, out):
    rows = load(folder, "real-nocache")
    figure, axes = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True, sharex=False)
    for axis, (key, label) in zip(axes, LOADS):
        dots(axis, RIVALS, [gain(rows, key, rival) for rival, _ in RIVALS])
        axis.set_yticks(range(len(RIVALS)), [n for _, n in RIVALS])
        axis.set_xlim(left=min(axis.get_xlim()[0], -2))
        axis.set_title(label, loc="left", fontsize=11, color=MUTED)
    figure.subplots_adjust(left=0.17, right=0.985, bottom=0.10, wspace=0.16)
    finish(figure, "How much less time tasks take with ours", "Percent less than each rival. "
           "Right of 0 means ours is faster. Bars are 95% ranges. Scales differ.",
           out / "gain-by-load.png", 0.71)


def grouped(axis, labels, series, colors, fmt="{:.1f}%", width=0.26):
    for s, (name, points) in enumerate(series):
        xs = [i + (s - (len(series) - 1) / 2) * (width + 0.03) for i in range(len(labels))]
        axis.bar(xs, [p[0] for p in points], width=width, color=colors[s], label=name)
        for x, (value, half) in zip(xs, points):
            if half is not None:
                axis.plot([x, x], [value - half, value + half], color=INK, lw=1)
            edge = value + (half or 0) if value >= 0 else value - (half or 0)
            axis.annotate(fmt.format(value), (x, edge), xytext=(0, 4 if value >= 0 else -4),
                          textcoords="offset points", ha="center",
                          va="bottom" if value >= 0 else "top", fontsize=9.5)
    axis.axhline(0, color=MUTED, lw=1)
    axis.set_xticks(range(len(labels)), labels)
    axis.tick_params(axis="x", colors=INK, pad=6)
    axis.set_yticks([])
    axis.spines["left"].set_visible(False)
    axis.spines["bottom"].set_visible(False)
    axis.margins(y=0.14)


def mix_effect(folder, out):
    figure, axis = plt.subplots(figsize=(9.5, 4.6))
    grouped(axis, [n for _, n in RIVALS],
            [("Our sample (20% search)", [gain(load(folder, "sample-nocache"), "0.95", r)
                                          for r, _ in RIVALS]),
             ("Real mix (1% search)", [gain(load(folder, "real-nocache"), "0.95", r)
                                       for r, _ in RIVALS])], [OTHER, OURS])
    axis.legend(loc="upper right", ncols=2)
    figure.subplots_adjust(left=0.03, right=0.985, bottom=0.11)
    finish(figure, "The mix of tasks changes the results", "Percent less time with ours than "
           "with each rival, at 95% busy, no cache. Lines are 95% ranges.",
           out / "mix-effect.png", 0.80)


def cache_effect(folder, out):
    figure, axis = plt.subplots(figsize=(9.5, 4.4))
    grouped(axis, [n for _, n in LOADS],
            [(name, [gain(load(folder, key), l, "ssjf") for l, _ in LOADS])
             for name, key in (("No cache", "real-nocache"), ("With cache", "real-cache"))],
            [BLUE, ORANGE])
    axis.legend(loc="upper right", ncols=2)
    figure.subplots_adjust(left=0.03, right=0.985, bottom=0.11)
    finish(figure, "The lead over SSJF depends on the prefix cache", "Percent less time with ours "
           "than with SSJF (true lengths). Real mix. Lines are 95% ranges.",
           out / "cache-effect.png", 0.80)


def by_type(folder, out):
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for axis, (key, label, _) in zip(axes, TYPES):
        rows = load(folder, f"type-{key}")
        dots(axis, RIVALS, [gain(rows, "0.95", rival) for rival, _ in RIVALS])
        axis.set_yticks(range(len(RIVALS)), [n for _, n in RIVALS])
        axis.set_title(f"Only {label.lower()}", loc="left", fontsize=11, color=MUTED)
    figure.subplots_adjust(left=0.17, right=0.985, bottom=0.10, wspace=0.14)
    finish(figure, "One kind of task at a time", "Percent less time with ours than with each "
           "rival, at 95% busy, no cache. Left of 0 means ours is slower. Scales differ.",
           out / "by-type.png", 0.71)


def ranking(folder, out):
    rows = load(folder, "real-nocache")
    names = [("static:gbt", "Guess once, count down"), ("once:gbt", "Guess once"),
             ("ssjf", "SSJF, true lengths"), ("plas", "Agentix-style"),
             ("step:mean", "Average by step"), ("step:gbt", "Trees, every step (ours)"),
             ("step:text", "Trees + text, every step")]
    values = [rows["0.95", p]["ready_tau"] for p, _ in names]
    figure, axis = plt.subplots(figsize=(9, 4.4))
    axis.barh(range(len(names)), values, height=0.55,
              color=[OURS if p == "step:gbt" else OTHER for p, _ in names])
    for y, value in enumerate(values):
        axis.annotate(f"{value:.2f}", (max(value, 0), y), xytext=(6, 0), fontsize=10.5,
                      textcoords="offset points", va="center")
    axis.set_yticks(range(len(names)), [n for _, n in names])
    axis.axvline(0, color=MUTED, lw=1)
    axis.set_xlim(min(values + [0]) - 0.02, max(values) * 1.15)
    axis.set_xticks([])
    for side in ("bottom", "left"):
        axis.spines[side].set_visible(False)
    axis.invert_yaxis()
    figure.subplots_adjust(left=0.27, right=0.97, bottom=0.04)
    finish(figure, "How well each scheduler ranks the waiting tasks",
           "1 = perfect order, 0 = random. Real mix, 95% busy, no cache.", out / "ranking.png",
           0.82)


def scores(folder, out):
    data = json.loads((folder / "scores-nocache.json").read_text())
    steps = ["1", "2", "3", "4", "5", "6-10", "11+"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True,
                                gridspec_kw={"width_ratios": [1.5, 1]})
    for axis, by, groups, labels in (
            (axes[0], "by_step", steps, steps),
            (axes[1], "by_subset", [k for k, _, _ in TYPES], ["Tool\ncalling", "Customer\nservice",
                                                              "Search"])):
        for name, label, color, shift in (("gbt", "Trees", BLUE, -0.155),
                                          ("gbt-text", "Trees + text", ORANGE, 0.155)):
            values = [data[by][f"remaining_service_s/{name}"][g]["kendall_tau_b"] for g in groups]
            axis.bar([i + shift for i in range(len(groups))], values, width=0.28, color=color,
                     label=label)
        axis.set_xticks(range(len(groups)), labels)
        axis.tick_params(axis="x", colors=INK)
        axis.grid(axis="y")
        axis.spines["left"].set_visible(False)
    axes[0].set_xlabel("Step")
    axes[0].set_title("By step", loc="left", fontsize=11, color=MUTED)
    axes[1].set_title("By data type", loc="left", fontsize=11, color=MUTED)
    axes[1].legend(loc="upper right", ncols=2)
    axes[0].set_ylim(0, 0.75)
    figure.subplots_adjust(left=0.06, right=0.985, bottom=0.15, wspace=0.06)
    finish(figure, "How well the trees rank tasks by time left", "Ranking score on test tasks: "
           "1 = perfect order, 0 = random. No cache.",
           out / "prediction-scores.png", 0.75)


def tool_delay(folder, out):
    medians = ["0.1", "1", "5", "20", "60"]
    rows = [load(folder, f"delay-{m}") for m in medians]
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for axis, key, label in ((axes[0], "batch", "All at once"), (axes[1], "0.95", "95% busy")):
        for rival, name, color in (("once:gbt", "Guess once", BLUE),
                                   ("plas", "Agentix-style", ORANGE),
                                   ("ssjf", "SSJF, true lengths", AQUA)):
            points = [gain(r, key, rival) for r in rows]
            xs = range(len(medians))
            axis.fill_between(xs, [v - h for v, h in points], [v + h for v, h in points],
                              color=color, alpha=0.10, lw=0)
            axis.plot(xs, [v for v, _ in points], "-o", color=color, lw=2, ms=8, mec="white",
                      mew=1.6, label=name)
        axis.axhline(0, color=MUTED, lw=1)
        axis.set_xticks(range(len(medians)), [f"{m} s" for m in medians])
        axis.set_xlabel("Typical (median) tool delay")
        axis.grid(axis="y")
        axis.spines["left"].set_visible(False)
        axis.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        axis.set_ylim(bottom=min(0, axis.get_ylim()[0]))
        axis.set_title(label, loc="left", fontsize=11, color=MUTED)
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper right", ncols=3, bbox_to_anchor=(0.985, 0.90))
    figure.subplots_adjust(left=0.06, right=0.985, bottom=0.14, wspace=0.14)
    finish(figure, "Do the results depend on our tool-delay guess?", "Percent less time with ours. "
           "Bands are 95% ranges.", out / "tool-delay.png", 0.76)


def unseen(folder, out):
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1, 1.6]})
    full = json.loads((folder / "unseen-scores.json").read_text())
    sets = [("domains", "New customer-\nservice topics"), ("search", "Search")]
    for s, (name, color) in enumerate((("Trained on it", OTHER), ("Never saw it", OURS))):
        key = ("seen", "unseen")[s]
        xs = [i + (s - 0.5) * 0.39 for i in range(len(sets))]
        values = [full[k][key]["kendall_tau_b"] for k, _ in sets]
        axes[0].bar(xs, values, width=0.36, color=color, label=name)
        for x, value in zip(xs, values):
            axes[0].annotate(f"{value:.2f}", (x, max(value, 0)), xytext=(0, 4), ha="center",
                             textcoords="offset points", fontsize=10)
    axes[0].axhline(0, color=MUTED, lw=1)
    axes[0].set_xticks(range(len(sets)), [n for _, n in sets])
    axes[0].set_yticks([])
    axes[0].margins(y=0.15)
    axes[0].set_title("Ranking score (1 = perfect)", loc="left", fontsize=11, color=MUTED)
    axes[0].legend(loc="lower left", bbox_to_anchor=(-0.02, 1.07), ncols=2, fontsize=10)
    rivals = [("step:seen", "Ours, trained on it"), ("fcfs", "First come, first served"),
              ("once:unseen", "Guess once"), ("static:unseen", "Guess once, count down"),
              ("plas", "Agentix-style"), ("ssjf", "SSJF, true lengths")]
    for (key, label), color, shift in zip(sets, (BLUE, ORANGE), (-0.14, 0.14)):
        rows = load(folder, f"unseen-{key}")
        for y, (rival, _) in enumerate(rivals):
            value, half = gain(rows, "0.95", rival, "step:unseen")
            axes[1].plot([value - half, value + half], [y + shift] * 2, color=color, lw=2)
            axes[1].plot(value, y + shift, "o", ms=9, color=color, mec="white", mew=1.6,
                         label=label.replace("-\n", "-").replace("\n", " ") if y == 0 else None)
    axes[1].axvline(0, color=MUTED, lw=1)
    axes[1].grid(axis="x")
    axes[1].set_ylim(len(rivals) - 0.5, -0.5)
    axes[1].set_yticks(range(len(rivals)), [n for _, n in rivals])
    axes[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    axes[1].set_title("Percent less time with ours (never saw it), 95% busy", loc="left",
                      fontsize=11, color=MUTED)
    axes[1].legend(loc="lower left", bbox_to_anchor=(-0.01, 1.07), ncols=2, fontsize=10)
    for axis in axes:
        axis.spines["left"].set_visible(False)
    axes[0].spines["bottom"].set_visible(False)
    axes[0].tick_params(axis="x", colors=INK)
    figure.subplots_adjust(left=0.03, right=0.985, bottom=0.13, wspace=0.48)
    finish(figure, "Kinds of tasks the predictor never saw in training",
           "No cache. Lines are 95% ranges. Right of 0 means ours is faster.", out / "unseen.png",
           0.69)


def steps_left(folder, out):
    data = json.loads((folder / "progress.json").read_text())["types"]
    figure, axis = plt.subplots(figsize=(9.5, 4.8))
    for key, label, color in TYPES:
        points = data[key]["by_steps_done"]
        axis.plot([p["steps_done"] for p in points], [p["mean_steps_left"] for p in points],
                  color=color, lw=2, label=f"{label} (correlation {data[key]['spearman']:+.2f})")
    axis.grid(axis="y")
    axis.spines["left"].set_visible(False)
    axis.set_ylim(bottom=0)
    axis.set_xticks(range(0, 20, 2))
    axis.set_xlabel("Steps done")
    axis.set_ylabel("Average steps left")
    axis.legend(loc="upper right")
    figure.subplots_adjust(left=0.08, right=0.985, bottom=0.12)
    finish(figure, "Do steps done tell us how many are left?", "Correlation: +1 = more done means "
           "more left, 0 = no link, -1 = more done means fewer left.", out / "steps-left.png", 0.82)


def cutoffs(folder, out):
    data = json.loads((folder / "cutoffs.json").read_text())
    figure, axis = plt.subplots(figsize=(9.5, 4.4))
    for name, label, color in (("real-nocache", "Real mix, no cache", BLUE),
                               ("real-cache", "Real mix, cache", ORANGE)):
        shares = data["share_of_fcfs"][name]
        keys = sorted(shares, key=float)
        axis.plot(range(len(keys)), [100 * shares[k] for k in keys], "-o", color=color, lw=2, ms=8,
                  mec="white", mew=1.6, label=f"{label} (best: {data['best'][name]} s)")
    axis.set_xticks(range(len(keys)), [f"{k} s" for k in keys])
    axis.set_xlabel("First cutoff")
    axis.grid(axis="y")
    axis.spines["left"].set_visible(False)
    axis.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    axis.legend(loc="upper right")
    figure.subplots_adjust(left=0.07, right=0.985, bottom=0.14)
    finish(figure, "Tuning the Agentix-style cutoff on validation tasks", "Average time as a share "
           "of first come, first served. Lower is better.", out / "cutoffs.png", 0.82)


CHARTS = (mean_time, gain_by_load, mix_effect, cache_effect, by_type, ranking, scores, tool_delay,
          unseen, steps_left, cutoffs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("figures", type=Path)
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    for chart in CHARTS:
        chart(args.results, args.figures)
    print(f"wrote {len(CHARTS)} charts to {args.figures}/")


if __name__ == "__main__":
    main()
