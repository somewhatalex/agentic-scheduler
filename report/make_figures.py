#!/usr/bin/env python3
"""Draw every figure and table of the final report.

    python report/make_figures.py

Reads results/*.json directly and writes, under report/figures/:
fig1 ... fig6 (and appendix figA1, figA2) as .svg and 300-dpi .png, tables.md, captions.md.
Needs matplotlib. Nothing outside report/figures/ is written. The only numbers typed into
this file are the illustrative worked example of Figure 1, which is not from the dataset.
"""

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
OUT = REPO / "report" / "figures"

WIDTH = 6.5  # inches, the text width of the report
NAVY, STEEL = "#1f3a6e", "#8fa3bf"
INK, DARK, MID, LIGHT, GRID = "#1a1a1a", "#4d4d4d", "#8c8c8c", "#c4c4c4", "#e4e4e4"
SMALL = 9  # smallest font size used anywhere

plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": SMALL, "text.color": INK,
    "axes.labelcolor": INK, "axes.labelsize": SMALL, "xtick.labelsize": SMALL,
    "ytick.labelsize": SMALL, "legend.fontsize": SMALL, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": MID, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "figure.facecolor": "white",
    "savefig.facecolor": "white", "legend.frameon": False})

# Report term for each code name (glossary of report/outline.md).
NAME = {"fcfs": "First come first served", "plas": "Agentix-style",
        "ssjf": "SSJF stand-in, true lengths", "ssjf-noisy": "SSJF stand-in, synthetic errors",
        "once:gbt": "Predict once", "static:gbt": "Predict once, count down",
        "step:mean": "Average by step", "step:gbt": "Ours", "step:text": "Ours plus text",
        "oracle": "Oracle"}
LOADS = [("0.8", "80% load"), ("0.9", "90% load"), ("0.95", "95% load"), ("batch", "All at once")]
TYPES = [("tool_calling", "Tool calling"), ("interactive_agent", "Customer service"),
         ("search", "Search")]
RIVALS = ["once:gbt", "static:gbt", "plas", "ssjf"]


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def rows_of(name):
    return {(row["load"], row["policy"]): row for row in read(name)["results"]}


def gain(rows, load, rival, ours="step:gbt"):
    """(percent less mean task time with ours than with the rival, 95% half-width)."""
    difference = rows[load, ours]["versus"][rival]
    scale = 100 / rows[load, rival]["mean_response_s"]
    return -difference["mean_s"] * scale, difference["ci95_s"] * scale


def pm(pair, digits=1):
    return f"{pair[0]:.{digits}f}% ± {pair[1]:.{digits}f}"


def slower(pair, digits=1):
    """Format a negative gain as a positive "percent slower" figure."""
    return pm((-pair[0], pair[1]), digits)


def save(figure, stem):
    for suffix in ("svg", "png"):
        figure.savefig(OUT / f"{stem}.{suffix}", dpi=300)
    plt.close(figure)


def percent_axis(axis, which="x"):
    getattr(axis, f"{which}axis").set_major_formatter(lambda v, _: f"{v:.0f}%")


# ---------------------------------------------------------------- Figure 1: worked example

# Illustrative numbers from the outline (section 2), not from the dataset.
EXAMPLE = {  # task: (seconds of model time per step, estimate before each step)
    "A": ((2, 9), (3, 9)),
    "B": ((6, 9), (15, 9)),
    "C": ((1, 3), (4, 3)),
}
EXAMPLE_RULES = [
    ("First come first served", "fcfs"), ("Agentix-style", "agentix"),
    ("SSJF, true step lengths", "ssjf"), ("Predict once", "once"),
    ("Predict once, count down", "countdown"), ("Ours", "ours"), ("Oracle", "oracle")]
EXAMPLE_CHECK = {  # finish times of A, B, C given in the outline; guards the mini simulator
    "fcfs": (18, 27, 30), "agentix": (21, 30, 12), "ssjf": (21, 30, 6), "once": (11, 30, 15),
    "countdown": (11, 30, 15), "ours": (15, 30, 6), "oracle": (15, 30, 4)}


def run_example(rule):
    """One slot, all tasks arrive at 0, no tool waits, no preemption.

    Ties go to the step that became ready earlier, then to alphabetical order.
    """
    done = {t: 0 for t in EXAMPLE}      # steps finished
    got = {t: 0 for t in EXAMPLE}       # model time received
    ready = {t: 0 for t in EXAMPLE}     # when the task's next step became ready
    clock, order, finish = 0, [], {}

    def rank(t):
        steps, estimates = EXAMPLE[t]
        return {"fcfs": 0, "agentix": got[t], "ssjf": steps[done[t]], "once": estimates[0],
                "countdown": estimates[0] - got[t], "ours": estimates[done[t]],
                "oracle": sum(steps[done[t]:])}[rule]

    while len(finish) < len(EXAMPLE):
        task = min((t for t in EXAMPLE if t not in finish), key=lambda t: (rank(t), ready[t], t))
        length = EXAMPLE[task][0][done[task]]
        order.append((task, done[task] + 1, clock, clock + length))
        clock += length
        done[task] += 1
        got[task] += length
        ready[task] = clock
        if done[task] == len(EXAMPLE[task][0]):
            finish[task] = clock
    assert tuple(finish[t] for t in "ABC") == EXAMPLE_CHECK[rule], (rule, finish)
    return order, finish


def fig1():
    shade = {"A": (STEEL, INK), "B": ("#dcdcdc", INK), "C": (NAVY, "white")}
    shown = [r for r in EXAMPLE_RULES if r[1] != "countdown"]  # identical to predict once
    labels = {"once": "Predict once (count down\ngives the same order)"}
    ys = [0, 1, 2, 3, 4.75, 5.75]
    figure, axis = plt.subplots(figsize=(WIDTH, 3.5))
    total = sum(sum(steps) for steps, _ in EXAMPLE.values())
    for y, (name, rule) in zip(ys, shown):
        order, finish = run_example(rule)
        for task, step, start, end in order:
            fill, ink = shade[task]
            axis.barh(y, end - start, left=start, height=0.62, color=fill, edgecolor="white",
                      linewidth=1.2)
            if end - start >= 2:
                axis.text((start + end) / 2, y, f"{task}{step}", ha="center", va="center",
                          color=ink, fontsize=SMALL)
        mean = sum(finish.values()) / len(finish)
        axis.text(total + 0.8, y, f"{mean:.1f} s", va="center", fontsize=SMALL,
                  fontweight="bold" if rule == "ours" else "normal")
    axis.text(total + 0.8, -0.85, "Mean task\ntime", va="center", fontsize=SMALL, color=DARK)
    axis.text(0, -0.85, "Order in which the one slot runs the steps", va="center", fontsize=SMALL,
              color=DARK)
    # Marker on the "ours" row where the estimate for A is refreshed.
    y_ours = ys[[r for _, r in shown].index("ours")]
    first_end = EXAMPLE["A"][0][0]
    before, after = EXAMPLE["A"][1]
    axis.annotate(f"t = {first_end} s: A's first step ends and its estimate is refreshed "
                  f"from {before} s to {after} s,\nso C (estimate {EXAMPLE['C'][1][0]} s) "
                  "now runs before A's second step",
                  xy=(first_end, y_ours - 0.31), xytext=(first_end + 1.2, y_ours - 1.02),
                  fontsize=SMALL, va="center", color=INK,
                  arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 0.8,
                              "connectionstyle": "angle,angleA=0,angleB=90,rad=0"})
    axis.set_yticks(ys, [labels.get(rule, name) for name, rule in shown])
    axis.get_yticklabels()[[r for _, r in shown].index("ours")].set_fontweight("bold")
    axis.set_ylim(ys[-1] + 0.5, -1.35)
    axis.set_xlim(0, total)
    axis.set_xticks(range(0, total + 1, 5))
    axis.set_xlabel("Time (seconds, illustrative)")
    axis.spines["left"].set_visible(False)
    figure.legend(handles=[Patch(color=shade[t][0], label=f"Task {t} ({' + '.join(map(str, EXAMPLE[t][0]))} s)")
                           for t in EXAMPLE], loc="upper left", ncols=3,
                  bbox_to_anchor=(0.28, 1.0), handlelength=1.2, columnspacing=1.4)
    figure.subplots_adjust(left=0.29, right=0.865, top=0.93, bottom=0.13)
    save(figure, "fig1")
    return {rule: run_example(rule)[1] for _, rule in EXAMPLE_RULES}


# ---------------------------------------------------------------- Figure 2: scheduler loop

def fig2():
    figure, axis = plt.subplots(figsize=(WIDTH, 2.75))
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 44)
    axis.axis("off")
    width, height = 20.5, 12.5
    xs = [1.5, 27.5, 53.5, 78]
    top, bottom = 27, 5.5
    boxes = {
        "ready": (xs[0], top, "A step becomes ready: task arrives, tool result returns, or "
                              "user replies", False),
        "features": (xs[1], top, "Compute the 11 features of the task so far", True),
        "trees": (xs[2], top, "Trees predict the task's remaining LLM service time", True),
        "queue": (xs[3], top, "Step waits in the queue with the prediction as its rank", False),
        "pick": (xs[3], bottom, "A free slot starts the waiting step with the lowest rank",
                 False),
        "run": (xs[2], bottom, "Step runs to its end, never interrupted", False),
        "leave": (xs[1], bottom, "Task gives up its slot", False),
        "wait": (xs[0], bottom, "Tool wait or user message, outside the server", False),
    }
    for x, y, text, ours in boxes.values():
        axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=1.2",
                                      facecolor=NAVY if ours else "#f1f1f1",
                                      edgecolor=NAVY if ours else MID, linewidth=0.8))
        axis.text(x + width / 2, y + height / 2, textwrap.fill(text, 19), ha="center",
                  va="center", fontsize=SMALL, color="white" if ours else INK, linespacing=1.15)

    def arrow(a, b, **kw):
        axis.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=DARK,
                                       linewidth=0.9, shrinkA=0, shrinkB=0, **kw))

    mid_top, mid_bottom = top + height / 2, bottom + height / 2
    for left, right in zip(xs, xs[1:]):
        arrow((left + width, mid_top), (right, mid_top))
        arrow((right, mid_bottom), (left + width, mid_bottom))
    arrow((xs[3] + width / 2, top), (xs[3] + width / 2, bottom + height))
    arrow((xs[0] + width / 2, bottom + height), (xs[0] + width / 2, top))
    # Exit when the task has no more steps.
    arrow((xs[1] + width / 2, bottom), (xs[1] + width / 2, 0.4))
    axis.text(xs[1] + width / 2 + 1.5, 2.2, "last step: task finished", fontsize=SMALL,
              va="center", color=DARK)
    axis.text(xs[0] + width / 2 + 1.5, (bottom + height + top) / 2, "next step", fontsize=SMALL,
              va="center", color=DARK)
    axis.text((xs[1] + xs[2] + width) / 2, top + height + 2.2,
              "repeated before every step of every task (ours)", ha="center", fontsize=SMALL,
              color=NAVY)
    figure.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    save(figure, "fig2")


# ---------------------------------------------------------------- Figure 3: mean task time

FIG3_ORDER = ["fcfs", "static:gbt", "once:gbt", "ssjf-noisy", "plas", "ssjf", "step:gbt", "oracle"]


def fig3():
    rows = rows_of("real-nocache")
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    for axis, (load, label) in zip(axes, [("batch", "All at once"), ("0.95", "95% load")]):
        values = [rows[load, p]["mean_response_s"] for p in FIG3_ORDER]
        for y, (policy, value) in enumerate(zip(FIG3_ORDER, values)):
            style = ({"color": NAVY} if policy == "step:gbt" else
                     {"color": "white", "edgecolor": MID, "linewidth": 0.8, "hatch": "////"}
                     if policy == "oracle" else {"color": LIGHT})
            axis.barh(y, value, height=0.62, **style)
            axis.text(value + max(values) * 0.02, y, f"{value:,.1f}", va="center",
                      fontsize=SMALL, fontweight="bold" if policy == "step:gbt" else "normal")
        axis.set_xlim(0, max(values) * 1.24)
        axis.set_xlabel("Mean task time (simulated seconds)")
        axis.text(0, 1.02, label, transform=axis.transAxes, fontsize=SMALL, color=DARK,
                  fontweight="bold")
        axis.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        axis.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(FIG3_ORDER)), [NAME[p] for p in FIG3_ORDER])
    axes[0].get_yticklabels()[FIG3_ORDER.index("step:gbt")].set_fontweight("bold")
    axes[0].invert_yaxis()
    figure.subplots_adjust(left=0.30, right=0.985, top=0.92, bottom=0.16, wspace=0.10)
    save(figure, "fig3")


# ---------------------------------------------------------------- Figure 4: ranking quality

FIG4_POLICIES = ["static:gbt", "step:mean", "ssjf", "once:gbt", "plas", "step:gbt"]


def fig4():
    rows = rows_of("real-nocache")
    progress = read("progress")["types"]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw={"width_ratios": [1, 1.6]})
    axis = axes[0]
    FIG4_ORDER = sorted(FIG4_POLICIES, key=lambda p: rows["0.95", p]["ready_tau"])
    values = [rows["0.95", p]["ready_tau"] for p in FIG4_ORDER]
    axis.barh(range(len(values)), values, height=0.62,
              color=[NAVY if p == "step:gbt" else LIGHT for p in FIG4_ORDER])
    for y, (policy, value) in enumerate(zip(FIG4_ORDER, values)):
        axis.text(max(value, 0) + 0.012, y, f"{value:.2f}".replace("-", "\u2212"), va="center", fontsize=SMALL,
                  fontweight="bold" if policy == "step:gbt" else "normal")
    axis.axvline(0, color=MID, lw=0.6)
    axis.set_yticks(range(len(values)), [NAME[p] for p in FIG4_ORDER])
    axis.get_yticklabels()[FIG4_ORDER.index("step:gbt")].set_fontweight("bold")
    axis.set_xlim(min(values + [0]) - 0.03, 0.52)
    axis.set_xticks([0, 0.2, 0.4])
    axis.set_xlabel("Ranking score among\nwaiting tasks (Kendall tau-b)")
    axis.spines["left"].set_visible(False)

    axis = axes[1]
    styles = {"tool_calling": (NAVY, "-", "o"), "interactive_agent": (DARK, "--", "s"),
              "search": (MID, ":", "^")}
    for key, label in TYPES:
        color, line, marker = styles[key]
        points = progress[key]["by_steps_done"]
        axis.plot([p["steps_done"] for p in points], [p["mean_steps_left"] for p in points],
                  color=color, ls=line, lw=1.5, marker=marker, ms=4, mec="white", mew=0.6,
                  label=f"{label} (Spearman {progress[key]['spearman']:+.2f})".replace("-", "−"))
    axis.set_ylim(0, axis.get_ylim()[1] * 1.42)  # headroom for the legend
    axis.set_yticks(range(0, 13, 2))
    axis.set_xticks(range(0, 20, 2))
    axis.set_xlabel("Steps done")
    axis.set_ylabel("Mean steps left")
    axis.grid(axis="y")
    axis.legend(loc="upper right", handlelength=2.2, borderaxespad=0.1)
    figure.text(0.01, 0.955, "(a)", fontsize=SMALL, fontweight="bold")
    axes[1].text(-0.16, 1.03, "(b)", transform=axes[1].transAxes, fontsize=SMALL, fontweight="bold")
    figure.subplots_adjust(left=0.285, right=0.985, top=0.92, bottom=0.21, wspace=0.24)
    save(figure, "fig4")


# ---------------------------------------------------------------- dot-and-range helper

def dots(axis, points, y, color=NAVY, hollow=False, label=None):
    value, half = points
    axis.plot([value - half, value + half], [y, y], color=color, lw=1.6, solid_capstyle="butt")
    for edge in (value - half, value + half):
        axis.plot([edge, edge], [y - 0.09, y + 0.09], color=color, lw=1.2)
    axis.plot(value, y, "o", ms=6.5, color="white" if hollow else color, mec=color, mew=1.4,
              label=label, zorder=3)


# ---------------------------------------------------------------- Figure 5: by task type

def fig5():
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35), sharey=True)
    for axis, (key, label) in zip(axes, TYPES):
        rows = rows_of(f"type-{key}")
        for y, rival in enumerate(RIVALS):
            dots(axis, gain(rows, "0.95", rival), y)
        axis.axvline(0, color=INK, lw=0.8)
        axis.grid(axis="x")
        axis.set_ylim(len(RIVALS) - 0.5, -0.5)
        low, high = axis.get_xlim()
        axis.set_xlim(min(low, -3), max(high, 3))
        percent_axis(axis)
        axis.text(0, 1.04, label, transform=axis.transAxes, fontsize=SMALL,
                  color=DARK, fontweight="bold")
        axis.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(RIVALS)), [NAME[r] for r in RIVALS])
    figure.supxlabel("Percent less mean task time with ours than with the named scheduler "
                     "(negative: ours is slower)", fontsize=SMALL, x=0.5, y=0.02)
    figure.subplots_adjust(left=0.295, right=0.985, top=0.89, bottom=0.26, wspace=0.16)
    save(figure, "fig5")


# ---------------------------------------------------------------- Figure 6: unseen types, tool delay

UNSEEN_RIVALS = [("fcfs", NAME["fcfs"]), ("plas", NAME["plas"]),
                 ("ssjf", "SSJF stand-in,\ntrue lengths"), ("step:seen", "Ours, trained\non the type")]
DELAYS = ["0.1", "1", "5", "20", "60"]


def fig6():
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.5), gridspec_kw={"width_ratios": [1, 1.12]})
    axis = axes[0]
    sets = [("search", "Search never seen", NAVY, False, -0.17),
            ("domains", "Customer-service topics never seen", DARK, True, 0.17)]
    for key, label, color, hollow, shift in sets:
        rows = rows_of(f"unseen-{key}")
        for y, (rival, _) in enumerate(UNSEEN_RIVALS):
            dots(axis, gain(rows, "0.95", rival, "step:unseen"), y + shift, color, hollow,
                 label if y == 0 else None)
    axis.axvline(0, color=INK, lw=0.8)
    axis.grid(axis="x")
    axis.set_ylim(len(UNSEEN_RIVALS) - 0.5, -0.5)
    axis.set_yticks(range(len(UNSEEN_RIVALS)), [n for _, n in UNSEEN_RIVALS])
    percent_axis(axis)
    axis.set_xlabel("Percent less mean task time with ours\n(never saw the type) than with "
                    "the\nnamed scheduler; negative: ours is slower")
    axis.spines["left"].set_visible(False)
    axis.legend(loc="lower left", bbox_to_anchor=(-0.42, 1.01), ncols=1, handletextpad=0.2,
                borderaxespad=0.2, title="Ours, trained without the type:", title_fontsize=SMALL,
                alignment="left")

    axis = axes[1]
    delay_rows = [rows_of(f"delay-{m}") for m in DELAYS]
    for rival, color, line, marker in (("once:gbt", MID, ":", "^"), ("plas", DARK, "--", "s"),
                                       ("ssjf", NAVY, "-", "o")):
        points = [gain(r, "0.95", rival) for r in delay_rows]
        xs = range(len(DELAYS))
        axis.fill_between(xs, [v - h for v, h in points], [v + h for v, h in points], color=color,
                          alpha=0.13, lw=0)
        axis.plot(xs, [v for v, _ in points], color=color, ls=line, lw=1.5, marker=marker, ms=5,
                  mec="white", mew=0.7, label=NAME[rival])
    axis.axhline(0, color=INK, lw=0.8)
    axis.set_xticks(range(len(DELAYS)), DELAYS)
    axis.set_xlabel("Median tool delay (seconds)")
    axis.set_ylabel("Percent less mean task time\nwith ours than with the rival")
    axis.grid(axis="y")
    percent_axis(axis, "y")
    axis.set_ylim(bottom=min(0, axis.get_ylim()[0]))
    axis.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncols=1, handlelength=2.6,
                borderaxespad=0.2, title="Ours versus:", title_fontsize=SMALL, alignment="left")
    figure.text(0.01, 0.955, "(a)", fontsize=SMALL, fontweight="bold")
    figure.subplots_adjust(left=0.205, right=0.985, top=0.75, bottom=0.215, wspace=0.42)
    # Put "(b)" at the height of "(a)", left of the right panel's legend.
    figure.text(axes[1].get_position().x0 - 0.085, 0.955, "(b)", fontsize=SMALL, fontweight="bold")
    save(figure, "fig6")


# ---------------------------------------------------------------- Appendix figures

def figA1():
    data = read("cutoffs")
    figure, axis = plt.subplots(figsize=(WIDTH * 0.75, 2.6))
    for name, label, color, line, marker in (("real-nocache", "No prefix cache", NAVY, "-", "o"),
                                             ("real-cache", "With prefix cache", DARK, "--", "s")):
        shares = data["share_of_fcfs"][name]
        keys = sorted(shares, key=float)
        axis.plot(range(len(keys)), [100 * shares[k] for k in keys], color=color, ls=line, lw=1.5,
                  marker=marker, ms=5, mec="white", mew=0.7,
                  label=f"{label} (chosen: {float(data['best'][name]):g} s)")
    axis.set_xticks(range(len(keys)), [f"{float(k):g}" for k in keys])
    axis.set_xlabel("First cutoff of the Agentix-style levels (seconds)")
    axis.set_ylabel("Mean task time, percent of\nfirst come first served")
    axis.grid(axis="y")
    percent_axis(axis, "y")
    axis.legend(loc="upper right")
    figure.subplots_adjust(left=0.19, right=0.98, top=0.96, bottom=0.19)
    save(figure, "figA1")


STEP_GROUPS = ["1", "2", "3", "4", "5", "6-10", "11+"]


def figA2():
    data = read("scores-nocache")
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True,
                                gridspec_kw={"width_ratios": [1.7, 1]})
    for axis, by, groups, labels in (
            (axes[0], "by_step", STEP_GROUPS, STEP_GROUPS),
            (axes[1], "by_subset", [k for k, _ in TYPES], ["Tool\ncalling", "Customer\nservice",
                                                           "Search"])):
        for name, label, color, shift in (("gbt", "Trees (used by ours)", NAVY, -0.19),
                                          ("gbt-text", "Trees plus text", LIGHT, 0.19)):
            values = [data[by][f"remaining_service_s/{name}"][g]["kendall_tau_b"] for g in groups]
            axis.bar([i + shift for i in range(len(groups))], values, width=0.34, color=color,
                     label=label)
        axis.set_xticks(range(len(groups)), labels)
        axis.grid(axis="y")
        axis.tick_params(axis="x", length=0)
    axes[0].set_xlabel("Step of the task")
    axes[1].set_xlabel("Task type")
    axes[0].set_ylabel("Kendall tau-b on test examples")
    axes[0].legend(loc="upper right", ncols=2, bbox_to_anchor=(1.0, 1.16))
    figure.subplots_adjust(left=0.09, right=0.985, top=0.88, bottom=0.24, wspace=0.06)
    save(figure, "figA2")


# ---------------------------------------------------------------- Tables

def md_table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def above_oracle(rows, load):
    return 100 * (rows[load, "step:gbt"]["mean_response_s"] / rows[load, "oracle"]["mean_response_s"] - 1)


def table2(rows, with_text=True):
    rivals = ["fcfs", "plas", "ssjf", "ssjf-noisy", "once:gbt", "static:gbt"]
    header = ["Server load"] + [NAME[r] for r in rivals] + ["Ours above oracle"]
    body = [[label] + [pm(gain(rows, load, r)) for r in rivals] + [f"{above_oracle(rows, load):.1f}%"]
            for load, label in LOADS]
    return md_table(header, body)


def means_table(rows, policies):
    header = ["Scheduler"] + [label for _, label in LOADS]
    body = [[NAME[p]] + [f"{rows[load, p]['mean_response_s']:,.1f}" for load, _ in LOADS]
            for p in policies]
    return md_table(header, body)


def write_tables():
    main = read("real-nocache")
    settings, rows = main["settings"], rows_of("real-nocache")
    cache = rows_of("real-cache")
    levels, base, sigma = settings["plas_levels"], settings["plas_base_s"], settings["ssjf_noise_sigma"]
    table1 = md_table(
        ["Scheduler", "Ranks a waiting step by (lowest first)", "What it needs to know",
         "When the number changes"],
        [["First come first served (FCFS)", "The time the step became ready",
          "Nothing about the task", "Never"],
         ["Agentix-style", "The level of its task, set by the total LLM service time the task has "
          f"already received ({levels} levels, cutoffs doubling from {base:g} s); FCFS within a level",
          "The task's past service; no prediction", "After every step, from the measured past"],
         ["SSJF stand-in, true lengths", "The recorded output length of that step, in tokens",
          "The true length of the next reply (no real predictor has it)",
          "Every step, but it describes only that step"],
         ["SSJF stand-in, synthetic errors",
          f"The recorded output length times a lognormal error with sigma {sigma:g}",
          "A noisy length of the next reply", "Every step, but it describes only that step"],
         ["Predict once", "The trees' prediction of remaining work made before the task's first step",
          "11 features at the start of the task", "Never after the first step"],
         ["Predict once, count down",
          "That first prediction minus the LLM service time received since, not below 0",
          "11 features at the start, and the task's past service",
          "After every step, by subtraction only"],
         ["Average by step", "The mean remaining work of training tasks at the same step number",
          "The step number only", "After every step"],
         ["Ours", "The trees' prediction of the task's remaining work made just before this step",
          "11 features of the task so far", "After every step, by a new prediction"],
         ["Ours plus text", "The same, from trees that also read the current user request",
          "11 features plus 64 text features", "After every step, by a new prediction"],
         ["Oracle", "The task's true remaining work, read from the recording",
          "The future of the task (not available in practice)", "After every step, exactly"]])
    features = md_table(
        ["#", "Feature", "Meaning"],
        [[1, "Steps since last user message", "Steps completed since the most recent user message"],
         [2, "Steps in the task", "Steps completed in the whole task"],
         [3, "Messages so far", "Messages of any role before this step"],
         [4, "Tool calls since last user message", "Tool calls issued since the most recent user message"],
         [5, "Tool calls in the task", "Tool calls issued in the whole task"],
         [6, "Tokens so far", "Recorded tokens in all messages so far"],
         [7, "Assistant tokens so far", "Recorded tokens in the assistant messages so far"],
         [8, "Tokens of last reply", "Recorded tokens in the most recent assistant message (0 before the first step)"],
         [9, "Last tool name", "Name of the tool whose result arrived most recently (categorical; missing if none)"],
         [10, "Size of last tool result", "Character length of the most recent tool result (0 if none)"],
         [11, "Last call repeated", "Whether the previous assistant message repeated an earlier tool call exactly"]])
    order = ["fcfs", "static:gbt", "once:gbt", "ssjf-noisy", "step:mean", "plas", "ssjf", "step:gbt",
             "step:text", "oracle"]
    text = f"""# Tables for the final report

Generated by `report/make_figures.py` from `results/*.json`. Do not edit numbers by hand.
Captions are in `captions.md`.

## Table 1. Schedulers compared

{table1}

## Table 2. Percent less mean task time with ours than with each scheduler (real mix, no prefix cache)

{table2(rows)}

## Table A1 (appendix). The 11 features of the task so far

{features}

## Table A2 (appendix). Mean task time in simulated seconds, real mix, no prefix cache

{means_table(rows, order)}

## Table A3 (appendix). Mean task time in simulated seconds, real mix, with the prefix cache

{means_table(cache, order)}

## Table A4 (appendix). Percent less mean task time with ours than with each scheduler, real mix, with the prefix cache

{table2(cache)}
"""
    (OUT / "tables.md").write_text(text)


# ---------------------------------------------------------------- Captions

def write_captions(example):
    main = read("real-nocache")
    s, rows = main["settings"], rows_of("real-nocache")
    cache_rows = rows_of("real-cache")
    progress = read("progress")["types"]
    scores = read("unseen-scores")
    unseen_search, unseen_domains = read("unseen-search"), read("unseen-domains")
    cutoffs = read("cutoffs")
    types = {key: rows_of(f"type-{key}") for key, _ in TYPES}
    delay = {m: rows_of(f"delay-{m}") for m in DELAYS}
    predictions = read("scores-nocache")
    mean = lambda r, load, p: f"{r[load, p]['mean_response_s']:,.1f}"  # noqa: E731
    tau = lambda p: f"{rows['0.95', p]['ready_tau']:.2f}"  # noqa: E731
    ex = {rule: sum(f.values()) / len(f) for rule, f in example.items()}
    rho = {k: f"{progress[k]['spearman']:+.2f}".replace("-", "−") for k, _ in TYPES}
    setting = (f"{s['trials']} trials of {s['programs']} test tasks per load, {s['slots']} slots, "
               "real mix, no prefix cache")
    us, ud = rows_of("unseen-search"), rows_of("unseen-domains")
    tau_by_step = predictions["by_step"]["remaining_service_s/gbt"]
    held_out = read("scores-unseen-domains")["held_out"]["domains"]
    held_out = len(held_out) if isinstance(held_out, (list, dict)) else held_out
    text = f"""# Captions for figures and tables

Generated by `report/make_figures.py`; every number below is read from `results/*.json`
(Figure 1 uses the illustrative numbers of the worked example). Each figure exists as
`figN.svg` (vector) and `figN.png` (300 dpi), drawn for a width of 6.5 inches.

**Figure 1** (`fig1.svg`, `fig1.png`). A worked example with illustrative numbers that are not
from the dataset. Three tasks arrive together at a server with one slot. Task A has steps of 2
and 9 seconds, task B of 6 and 9 seconds, and task C of 1 and 3 seconds. Each row shows the
order in which one scheduler runs the six steps (A1 is the first step of task A; the unlabeled
1-second segment is C1), and the number at the right is the mean task time, the average of the
three finish times. First come first served gives {ex['fcfs']:.1f} s, Agentix-style
{ex['agentix']:.1f} s, SSJF with true step lengths {ex['ssjf']:.1f} s, predict once
{ex['once']:.1f} s (predict once, count down produces the same order), ours {ex['ours']:.1f} s,
and the oracle {ex['oracle']:.1f} s. The start estimate for A is wrong (3 s when the truth is
11 s). Predict once acts on that estimate twice and runs both steps of A before C. Ours runs A1,
then refreshes A's estimate to 9 s, which lets the short task C finish at 6 s instead of 15 s.

**Figure 2** (`fig2.svg`, `fig2.png`). The scheduling loop of our method. Each time a step
becomes ready, the scheduler computes 11 features of the task so far and the trees (the LightGBM
model) predict the task's remaining LLM service time. The step waits with that prediction as its
rank, and a free slot always starts the waiting step with the lowest rank. A running step is
never interrupted. When it ends, the task gives up its slot, and its next step re-enters the loop
with a new prediction. The two navy boxes are the part our method adds to an ordinary queue.

**Figure 3** (`fig3.svg`, `fig3.png`). Mean task time in simulated seconds for eight schedulers
({setting}); lower is better. Left: all {s['programs']} tasks arrive at time 0. Right: tasks
arrive at random at 95% server load. Ours (navy) is the fastest scheduler that does not know the
future: at 95% load it takes {mean(rows, '0.95', 'step:gbt')} s against
{mean(rows, '0.95', 'fcfs')} s for first come first served, {mean(rows, '0.95', 'plas')} s for
Agentix-style, and {mean(rows, '0.95', 'ssjf')} s for the SSJF stand-in with true lengths. The
hatched bar is the oracle ({mean(rows, '0.95', 'oracle')} s), which ranks by true remaining work
and is a reference, not a usable scheduler. The result files store uncertainty ranges for paired
differences between schedulers, not for each mean, so the ranges appear in Table 2 and not as
error bars here.

**Figure 4** (`fig4.svg`, `fig4.png`). Why ranking by predicted remaining work helps. (a) Ranking
score among waiting tasks at 95% load ({setting}): the Kendall tau-b between each scheduler's
ordering of the tasks waiting for a free slot and their ordering by true remaining work, where 1
is the same order and 0 is no relation. Ours scores {tau('step:gbt')}; Agentix-style
{tau('plas')}, predict once {tau('once:gbt')}, the SSJF stand-in with true lengths
{tau('ssjf')}, average by step {tau('step:mean')}, and predict once, count down
{tau('static:gbt')}. The oracle scores 1 by definition and is not drawn. (b) Mean number of steps
a task still has left as a function of the steps it has already done, for each task type, over
all complete tasks in the data (points with fewer than {read('progress')['settings']['smallest']}
examples are omitted). The legend gives the Spearman rank correlation between steps done and
steps left. It is near zero for tool calling ({rho['tool_calling']}) and negative for customer
service ({rho['interactive_agent']}) and search ({rho['search']}), so a task that has done more
work does not have more work left, which is what ranking by work already done assumes.

**Figure 5** (`fig5.svg`, `fig5.png`). Each task type run alone (one panel per type) at 95% server load with no prefix
cache ({types['tool_calling']['0.95', 'fcfs']['trials']} trials of
{read('type-tool_calling')['settings']['programs']} tasks). Each dot is the percent less mean
task time with ours than with the scheduler named at the left, and each bar is the 95% range of
the paired difference. Dots right of zero mean ours is faster. Dots left of zero mean ours is
slower. A bar that crosses zero is a tie. The horizontal scales differ between panels. Ours
gains most on tool-calling tasks ({pm(gain(types['tool_calling'], '0.95', 'once:gbt'))} over
predict once). On customer-service tasks ours is
{slower(gain(types['interactive_agent'], '0.95', 'ssjf'))} slower than the SSJF stand-in with
true lengths and ties predict once, count down
({pm(gain(types['interactive_agent'], '0.95', 'static:gbt'))}).

**Figure 6** (`fig6.svg`, `fig6.png`). Two settings in which the gain shrinks or reverses, both
at 95% server load with no prefix cache. (a) Task types the trees never saw in training. Each dot
is the percent less mean task time with ours, using trees trained without the held-out tasks,
than with the scheduler named at the left; bars are 95% ranges. Filled navy dots: all search
tasks were removed from training ({unseen_search['settings']['programs']} search test tasks per
trial). Here ours is {slower(gain(us, '0.95', 'fcfs', 'step:unseen'))} slower than first come
first served, because the trees' Kendall tau-b on these tasks
falls from {scores['search']['seen']['kendall_tau_b']:.2f} to
{scores['search']['unseen']['kendall_tau_b']:.2f} (below zero is worse than a random order). Hollow grey dots: {held_out} customer-service topics
were removed from training ({unseen_domains['settings']['programs']} tasks per trial). Here ours
loses nothing: it is still {pm(gain(ud, '0.95', 'fcfs', 'step:unseen'))} faster than first come
first served.
(b) Percent less mean task time with ours than with three schedulers as the assumed median tool
delay grows from {DELAYS[0]} to {DELAYS[-1]} seconds (real mix); the horizontal axis is not to
scale, and bands are 95% ranges. The gain over the SSJF stand-in with true lengths falls from
{pm(gain(delay[DELAYS[0]], '0.95', 'ssjf'))} to {pm(gain(delay[DELAYS[-1]], '0.95', 'ssjf'))},
because tasks spend more of their time outside the server, where queue order has no effect.

**Table 1** (`tables.md`). The ten schedulers compared. All use the same {s['slots']} slots and
none interrupts a running step; they differ only in the number by which a free slot chooses among
waiting steps (lowest first, ties to the step that became ready earlier). "Remaining work" is the
total LLM service time of the task's current step and all later steps. The first seven rows are
baselines and ablations, ours and ours plus text are the proposed scheduler and its variant, and
the oracle is a reference that uses knowledge no real scheduler has.

**Table 2** (`tables.md`). Percent less mean task time with ours than with each other scheduler
({setting}). Each entry is the mean paired per-trial difference as a percentage of the other
scheduler's mean, with the half-width of its 95% confidence interval; a positive entry means
ours is faster. The last column is how far ours is above the oracle, a plain ratio of two means
with no stored range. The gain grows with server load because the order of waiting steps matters
only when steps wait.

**Figure A1** (appendix; `figA1.svg`, `figA1.png`). Tuning of the Agentix-style scheduler on
validation tasks. The horizontal axis is the first cutoff of its {s['plas_levels']} levels (later
cutoffs double), and the vertical axis is its mean task time as a percent of first come first
served, averaged over the loads; lower is better. The chosen cutoff is
{float(cutoffs['best']['real-nocache']):g} s without the prefix cache and
{float(cutoffs['best']['real-cache']):g} s with it. The curve is flat around the chosen value, so
the comparison with ours does not depend on this choice.

**Figure A2** (appendix; `figA2.svg`, `figA2.png`). How well the trees order test examples by
remaining work (Kendall tau-b between predicted and true remaining LLM service time; 1 is a
perfect order, 0 is no relation), by step of the task (left) and by task type (right), without
the prefix cache. The trees used by ours score {tau_by_step['1']['kendall_tau_b']:.2f} before the
first step and {tau_by_step['2']['kendall_tau_b']:.2f} before the second, which is why one
observed step already improves the ranking. Grey bars are the trees with 64 added features of
the request text.

**Table A1** (appendix; `tables.md`). The 11 features the trees read before each step. All are
computed from messages that precede the step being predicted. None reads the text of the request.

**Table A2** (appendix; `tables.md`). Mean task time in simulated seconds for every scheduler at
every load ({setting}).

**Table A3** (appendix; `tables.md`). The same as Table A2 with the prefix cache on. At 95% load
ours takes {mean(cache_rows, '0.95', 'step:gbt')} s and the SSJF stand-in with true lengths
{mean(cache_rows, '0.95', 'ssjf')} s.

**Table A4** (appendix; `tables.md`). The same as Table 2 with the prefix cache on. The lead of
ours over the SSJF stand-in with true lengths at 95% load shrinks to
{pm(gain(cache_rows, '0.95', 'ssjf'))}, while the lead over Agentix-style does not shrink
({pm(gain(cache_rows, '0.95', 'plas'))}).
"""
    (OUT / "captions.md").write_text(text)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    example = fig1()
    for draw in (fig2, fig3, fig4, fig5, fig6, figA1, figA2):
        draw()
    write_tables()
    write_captions(example)
    print(f"wrote figures, tables.md and captions.md to {OUT}/")


if __name__ == "__main__":
    main()
