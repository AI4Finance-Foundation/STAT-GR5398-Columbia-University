from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "figures"
SERIES = PAPER / "scripts/series"
INK, BLUE, RUST, SEA = "#172E43", "#145C96", "#B44916", "#087971"
GRAY, GRID = "#5A6976", "#D7DFE6"
COL = 3.49
mpl.rcParams.update({
    "font.size": 8.2, "text.color": INK, "axes.labelcolor": INK, "axes.linewidth": .55,
    "axes.edgecolor": GRAY, "axes.spines.right": False, "axes.spines.top": False,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.axisbelow": True, "grid.linewidth": .5, "grid.color": GRID, "legend.frameon": False,
    "legend.fontsize": 8, "path.simplify": False,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=600, facecolor="white")
    plt.close(fig)


def framework():
    fig = plt.figure(figsize=(7.14, 1.58))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 514), ylim=(0, 114))
    ax.axis("off")

    def box(x, y, width, title, subtitle="", color=INK, face="#F1F5F8"):
        h = 30 if subtitle else 19
        ax.add_patch(FancyBboxPatch((x, y-h/2), width, h, boxstyle="round,pad=0,rounding_size=2",
                                    fc=face, ec=color, lw=.65))
        ax.text(x+width/2, y+(5.2 if subtitle else 0), title, ha="center", va="center",
                color=color, weight="bold", fontsize=8.5)
        if subtitle:
            ax.text(x+width/2, y-5.6, subtitle, ha="center", va="center", fontsize=8)

    def arrow(x, y, u, v, color=GRAY):
        ax.annotate("", (u, v), (x, y), arrowprops=dict(arrowstyle="-|>", lw=.9,
                    mutation_scale=8.5, color=color, shrinkA=0, shrinkB=.6))

    box(1, 96, 109, "Dated inputs", "Filings, prices, rates")
    box(127, 96, 126, "Three valuations", "DCF, EV/EBITDA, P/E")
    box(270, 96, 105, "Combine values", "Median and spread", SEA, "#EBF6F2")
    box(392, 96, 121, "Monthly check", "Top 20 · Rank IC and range")
    for x in (110, 253, 375):
        arrow(x, 96, x+17, 96)
    box(1, 34, 109, "Monthly scores", "Growth candidates")
    box(164, 53, 149, "B   Apply valuation filter", color=RUST, face="#FFF2E9")
    box(164, 15, 149, "A   Keep full list", color=BLUE, face="#EAF3FC")
    box(343, 34, 79, "Select", "Up to 10")
    box(439, 34, 74, "Trade", "Weekly open")
    ax.plot([110, 137], [34, 34], color=GRAY, lw=.9)
    for y, color in [(53, RUST), (15, BLUE)]:
        ax.plot([137, 137], [34, y], color=color, lw=.9)
        arrow(137, y, 164, y, color)
        ax.plot([313, 328, 328], [y, y, 34], color=color, lw=.9)
    arrow(289, 81, 289, 62.5, SEA)
    arrow(328, 34, 343, 34)
    arrow(422, 34, 439, 34)
    save(fig, "framework")


def rank_ic():
    panel = pd.DataFrame({
        "dev":  [-0.118, -0.063, -0.033],
        "val":  [-0.042, -0.087, -0.080],
        "test": [ 0.019,  0.082,  0.070],
    }, index=[63, 126, 252])
    fig = plt.figure(figsize=(COL, 2.10))
    ax = fig.add_axes([.18, .205, .80, .65])
    x = np.arange(len(panel))
    for shift, col, label, color in [(-1, "dev", "Development", "#93A7B9"),
                                     (0, "val", "Validation", INK), (1, "test", "Test", SEA)]:
        ax.bar(x+.23*shift, panel[col], .205, label=label, color=color)
    ax.grid(axis="y")
    ax.axhline(0, lw=.65, color=INK)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set(ylim=(-.145, .135), xlabel="Forward horizon (sessions)")
    ax.set_yticks([-.1, 0, .1], ["−0.10", "0", "+0.10"])
    ax.set_xticks(x, panel.index)
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(.5, 1.01),
              bbox_transform=fig.transFigure, columnspacing=1.4, handlelength=1, handletextpad=.45)
    save(fig, "rank_ic")


def coverage():
    """Development DCF counts from Assignment 2, Section 4."""
    fig = plt.figure(figsize=(7.14, 1.22))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 514), ylim=(0, 88))
    ax.axis("off")

    def box(x, y, width, title, color, face, detail=None):
        height = 31 if detail else 24
        ax.add_patch(FancyBboxPatch(
            (x-width/2, y-height/2), width, height, boxstyle="round,pad=0,rounding_size=2",
            facecolor=face, edgecolor=color, linewidth=.7))
        ax.text(x, y+(5 if detail else 0), title, color=color, ha="center",
                va="center", weight="bold", fontsize=9)
        if detail:
            ax.text(x, y-6, detail, ha="center", va="center", fontsize=8.3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(
            arrowstyle="-|>", lw=.9, color=GRAY, mutation_scale=9, shrinkA=0, shrinkB=.5))

    box(72, 71, 134, "1,200 DCF requests", INK, "#F1F5F8")
    box(257, 71, 144, "752 reached the engine", BLUE, "#EAF3FC")
    box(442, 71, 134, "626 valued", SEA, "#EBF6F2")
    box(162, 19, 162, "448 failed input checks", RUST, "#FFF2E9",
        "364 had too few quarters")
    box(352, 19, 147, "126 rejected by the engine", RUST, "#FFF2E9")
    arrow(139, 71, 185, 71)
    arrow(329, 71, 375, 71)
    for x, bottom in [(162, 34.5), (352, 31)]:
        ax.plot(x, 71, "o", markersize=2.6, color=GRAY)
        arrow(x, 71, x, bottom)
    save(fig, "coverage")


def portfolio():
    net = pd.read_csv(SERIES / "test_equity.csv", index_col="date", parse_dates=["date"])
    assert len(net) == 696 and net.notna().all().all()
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(COL, 3.02), sharex=True,
                                       gridspec_kw={"height_ratios": [1.45, 1]})
    fig.subplots_adjust(left=.155, right=.987, top=.808, bottom=.106, hspace=.50)
    for col, name, color, line in [("A", "A   Selection", BLUE, "-"), ("B", "B   Filter", RUST, (0,(3,1.4)))]:
        x = net[col]
        upper.plot(x.index, 100*(x/x.iloc[0]-1), color=color, lw=1, ls=line, label=name)
        lower.plot(x.index, 100*(x/x.cummax()-1), color=color, lw=.9, ls=line)
    for ax, label in [(upper, "Cumulative return (%)"), (lower, "Drawdown (%)")]:
        ax.set_title(label, loc="left", fontsize=8.5, pad=3)
        ax.set_xlim(net.index.min(), net.index.max())
        ax.grid()
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.axhline(0, lw=.65, color=GRAY)
    upper.set(ylim=(-21, max(210, net.div(net.iloc[0]).max().max()*100-95)), yticks=[0, 50, 100, 150, 200])
    lower.set(ylim=(-33, .5), yticks=[-30,-20,-10,0])
    lower.set_xticks(pd.to_datetime(["2024-01-02","2025-01-02","2026-01-02","2026-10-09"]),
                     ["Jan ’24","Jan ’25","Jan ’26","Oct ’26"])
    lower.get_xticklabels()[-1].set_ha("right")
    upper.legend(ncols=2, loc="upper center", bbox_to_anchor=(.52, 1.018),
                 bbox_transform=fig.transFigure, columnspacing=1.8, handlelength=2)
    save(fig, "portfolio")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    framework()
    rank_ic()
    coverage()
    portfolio()
