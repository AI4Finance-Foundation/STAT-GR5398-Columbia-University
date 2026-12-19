"""Figures for Assignment 3, from saved outputs only (no runs). Test curves are the A2 runs on disk.

The project venv has no matplotlib, so run with a Python that has pandas + matplotlib:
    python3 experiments/a3_figures.py
Writes output/figures/fig{1..9}_*.pdf (and .png previews).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT, E = Path("output"), Path("output") / "experiments"
FIG = OUT / "figures"
COL1, COL2 = 3.5, 7.16                       # IEEE column / page width, inches
BLUE, ORANGE, AQUA, GRAY, LIGHT, INK = "#257de0", "#f47230", "#00b894", "#666666", "#c8c8c8", "#191919"
PERIODS = {"dev": "Dev 2017–2021", "val": "Val 2022–2023", "test": "Test 2024–2026"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.labelcolor": INK, "text.color": INK,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.2, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
LINES = {"A": dict(color=GRAY, ls="--", lw=1.1, label="A (selection only)"),
         "B": dict(color=BLUE, ls="-", lw=1.3, label="B (valuation filter)"),
         "H": dict(color=ORANGE, ls=":", lw=1.5, label="Beta control (H)"),
         "V": dict(color=AQUA, ls="-.", lw=1.2, label="Volatility control (V)")}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def equity(run):
    return pd.read_csv(OUT / run / "equity.csv", index_col=0, parse_dates=True)["equity"].dropna()


def fig1_equity():
    fig, ax = plt.subplots(2, 3, figsize=(COL2, 3.0), sharex="col",
                           gridspec_kw={"height_ratios": [2, 1], "hspace": 0.08, "wspace": 0.22})
    for j, (p, title) in enumerate(PERIODS.items()):
        for k, run in (("A", f"{p}_A_selection"), ("B", f"{p}_B_valuation")):
            eq = equity(run)
            ax[0, j].plot(eq / eq.iloc[0], **LINES[k])
            ax[1, j].plot((eq / eq.cummax() - 1) * 100, **{**LINES[k], "label": None})
        ax[0, j].set_title(title, loc="left")
        ax[1, j].xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax[1, j].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax[0, 0].set_ylabel("Growth of 1")
    ax[1, 0].set_ylabel("Drawdown (%)")
    ax[0, 0].legend(loc="upper left")
    save(fig, "fig1_equity_drawdown")


def pctile(rand, value, higher_better):
    better = rand >= value if higher_better else rand <= value
    return (1 + int(better.sum())) / (len(rand) + 1)


def fig2_random():
    metrics = [("sharpe", "Sharpe ratio", True), ("max_drawdown_pct", "Max drawdown (%)", True),
               ("downside_dev_pct", "Downside deviation (%)", False)]
    fig, ax = plt.subplots(2, 3, figsize=(COL2, 3.1), gridspec_kw={"hspace": 0.55, "wspace": 0.22})
    for i, p in enumerate(("dev", "val")):
        runs = pd.read_csv(E / f"rand_control_{p}_runs.csv").set_index("run")
        rand = runs[runs.index.str.startswith("R_cov")]
        beta = pd.read_csv(E / f"beta_control_{p}.csv").set_index("run")
        vol = pd.read_csv(E / f"vol_control_{p}.csv").set_index("run")
        for j, (m, label, hb) in enumerate(metrics):
            a = ax[i, j]
            a.hist(rand[m], bins=24, color=LIGHT, edgecolor="white", linewidth=0.4,
                   label="Random drops (200 seeds)")
            for k, v in (("A", runs.loc["A", m]), ("V", vol.loc["V_cov", m]), ("H", beta.loc["H_cov", m]),
                         ("B", runs.loc["B", m])):
                a.axvline(v, **LINES[k])
            a.set_title(f"B: p = {pctile(rand[m], runs.loc['B', m], hb):.3f}", loc="right", fontsize=7)
            a.set_xlabel(label + ("" if hb else ", lower better"))
            a.grid(axis="x", visible=False)
            if j == 0:
                a.set_ylabel(f"{PERIODS[p]}\nseeds")
    h, l = ax[0, 0].get_legend_handles_labels()
    order = [l.index(x) for x in ("A (selection only)", "B (valuation filter)", "Beta control (H)",
                                  "Volatility control (V)", "Random drops (200 seeds)")]
    fig.legend([h[o] for o in order], [l[o] for o in order], loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig2_random_drops")


def fig3_spectrum():
    fig, a = plt.subplots(figsize=(COL1, 1.55))
    for y, p in enumerate(("val", "dev")):
        o = pd.read_csv(E / f"oracle_{p}_matched.csv").set_index("run")["sharpe"]
        rand = pd.read_csv(E / f"rand_control_{p}_runs.csv")
        rand = rand[rand["run"].str.startswith("R_cov")]["sharpe"]
        a.plot([o["W_match"], o["O_match"]], [y, y], color=LIGHT, lw=1.0, zorder=1)
        a.plot([rand.quantile(0.05), rand.quantile(0.95)], [y, y], color=GRAY, lw=4, alpha=0.35,
               solid_capstyle="butt", zorder=2, label="Random drops, 5–95%" if y else None)
        a.plot([rand.median()] * 2, [y - 0.17, y + 0.17], color=INK, lw=1.0, zorder=3,
               label="Random median" if y else None)
        for key, mk, c, lab in (("W_match", "<", GRAY, "Worst / best matched drops"), ("O_match", ">", GRAY, None),
                                ("A", "s", GRAY, "A"), ("B", "o", BLUE, "B")):
            a.scatter(o[key], y, marker=mk, s=22, color=c, edgecolor="white", linewidth=0.6, zorder=4,
                      label=lab if y else None)
    a.set_yticks([0, 1], [PERIODS["val"], PERIODS["dev"]])
    a.set_ylim(-0.6, 1.6)
    a.set_xlabel("Sharpe ratio (same gate and drop count as B)")
    a.grid(axis="y", visible=False)
    h, l = a.get_legend_handles_labels()
    order = [l.index(x) for x in ("A", "B", "Random median", "Random drops, 5–95%", "Worst / best matched drops")]
    a.legend([h[o] for o in order], [l[o] for o in order], loc="upper center", bbox_to_anchor=(0.5, 1.42),
             ncol=3, handletextpad=0.3, columnspacing=0.9)
    save(fig, "fig3_matched_spectrum")


def ci_rows(a, rows):
    """rows: (label, ic, t). 95% interval from the Newey-West t: se = ic / t."""
    for y, (lab, ic, t) in enumerate(rows[::-1]):
        se = abs(ic / t) if t else np.nan
        a.plot([ic - 1.96 * se, ic + 1.96 * se], [y, y], color=BLUE, lw=1.0)
        a.scatter(ic, y, s=22, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
        a.text(1.02, y, f"t = {t:.2f}".replace("-", "−"), transform=a.get_yaxis_transform(), va="center", fontsize=7)
    a.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    a.axvline(0, color=INK, lw=0.6)
    a.grid(axis="y", visible=False)
    a.set_ylim(-0.6, len(rows) - 0.4)


def fig4_ic():
    cr = pd.read_csv(E / "common_rate_ic_dev.csv").set_index("signal")
    fs = pd.read_csv(E / "fund_signals_ic_dev.csv")
    fs = fs[fs["subset"] == "top15_all"].set_index("signal")
    fig, ax = plt.subplots(2, 1, figsize=(COL1, 2.7), gridspec_kw={"height_ratios": [4, 3], "hspace": 0.75})
    ci_rows(ax[0], [("value(), CAPM beta", cr.loc["value_current", "ic63"], cr.loc["value_current", "t63"]),
                    ("value(), beta = 1", cr.loc["value_U1", "ic63"], cr.loc["value_U1", "t63"]),
                    ("DCF, CAPM beta", cr.loc["dcf_current", "ic63"], cr.loc["dcf_current", "t63"]),
                    ("DCF, beta = 1", cr.loc["dcf_U1", "ic63"], cr.loc["dcf_U1", "t63"])])
    ax[0].set_xlabel("(a) Monthly rank IC, 63-session return, dev")
    ci_rows(ax[1], [("Valuation mispricing", fs.loc["mispricing", "ic5"], fs.loc["mispricing", "t5"]),
                    ("Agnostic fair value (BG)", fs.loc["BG", "ic5"], fs.loc["BG", "t5"]),
                    ("Fundamental score (G6)", fs.loc["G6", "ic5"], fs.loc["G6", "t5"])])
    ax[1].set_xlabel("(b) Weekly rank IC in B's top 15, 5-session return, dev")
    lim = max(abs(np.array(ax[0].get_xlim() + ax[1].get_xlim())))
    for a in ax:
        a.set_xlim(-lim, lim)
    save(fig, "fig4_signal_ic")


def fig5_beta():
    fig, ax = plt.subplots(1, 2, figsize=(COL1, 1.85), sharex=True, sharey=True, gridspec_kw={"wspace": 0.12})
    for a, p in zip(ax, ("dev", "val")):
        d = pd.read_csv(E / f"attribution_{p}_drops.csv").dropna(subset=["dropped_beta252", "entered_beta252"])
        s = pd.read_csv(E / f"attribution_{p}_drops_summary.csv").set_index("feature").loc["beta252"]
        a.scatter(d["entered_beta252"], d["dropped_beta252"], s=12, color=BLUE, alpha=0.7,
                  edgecolor="white", linewidth=0.4)
        a.set_title(f"{PERIODS[p]}, {int(s['weeks'])} weeks\nmean diff {s['diff_mean']:+.2f}, t = {s['t']:.1f}",
                    loc="left", fontsize=7)
        a.set_xlabel("Beta of entering names")
    lo = min(a.get_xlim()[0] for a in ax); hi = max(a.get_xlim()[1] for a in ax)
    for a in ax:
        a.plot([lo, hi], [lo, hi], color=GRAY, lw=0.7, ls="--")
        a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
    ax[0].set_ylabel("Beta of dropped names")
    save(fig, "fig5_dropped_beta")


PERIOD_MARK = {"dev": dict(color=BLUE, marker="o", label="Dev"), "val": dict(color=ORANGE, marker="s", label="Val")}


def fig6_baselines():
    rows = [("QQQ buy and hold", "QQQ buy and hold"), ("SPY buy and hold", "SPY buy and hold"),
            ("A: selection only", "A"), ("Naive: trailing P/E filter", "trailing P/E filter"),
            ("SOTA: engine timing (C)", "C engine timing"), ("Engine timing + filter (D)", "D engine timing + filter"),
            ("Oracle: best matched drops", "O_match"), ("Worst matched drops", "W_match"),
            ("Random drops, median", "R_cov random (median of 200)"), ("Volatility control", "V_cov (volatility)"),
            ("Beta control", "H_cov (beta)"), ("B: proposed", "B")][::-1]
    t = pd.read_csv(E / "a3_summary.csv").set_index(["period", "strategy"])
    metrics = [("sharpe", "Sharpe ratio"), ("max_drawdown_pct", "Max drawdown (%)"),
               ("turnover_per_year", "Turnover (per year)")]
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.7), sharey=True, gridspec_kw={"wspace": 0.08})
    for a, (m, label) in zip(ax, metrics):
        a.axhspan(-0.5, 0.5, color="#eef4fc", zorder=0)
        for p, off in (("dev", 0.13), ("val", -0.13)):
            vals = [t.loc[(p, key), m] for _, key in rows]
            a.scatter(vals, np.arange(len(rows)) + off, s=18, edgecolor="white", linewidth=0.5, zorder=3,
                      **{**PERIOD_MARK[p], "label": PERIOD_MARK[p]["label"] if m == "sharpe" else None})
        a.set_xlabel(label)
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(range(len(rows)), [r[0] for r in rows])
    ax[0].set_ylim(-0.6, len(rows) - 0.4)
    ax[0].axvline(0, color=INK, lw=0.6)
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.02))
    save(fig, "fig6_baseline_spectrum")


def score_set_diffs():
    t = pd.read_csv(E / "a3_summary.csv").set_index(["period", "strategy"])
    out = []
    for p in ("dev", "val"):
        out.append({"period": p, "set": "Course", "sharpe": t.loc[(p, "B"), "sharpe"] - t.loc[(p, "A"), "sharpe"],
                    "mdd": t.loc[(p, "B"), "max_drawdown_pct"] - t.loc[(p, "A"), "max_drawdown_pct"]})
        for label, f in (("Unchanged", "unchanged_final_code"), ("Blend", "blend_final_code"), ("Unified", "unified")):
            x = pd.read_csv(E / f"ablation_{p}_{f}.csv").set_index("run")
            a, b = x.loc[f"{p}_scores_A_selection"], x.loc[f"{p}_scores_B_valuation"]
            out.append({"period": p, "set": label, "sharpe": b["sharpe"] - a["sharpe"],
                        "mdd": b["max_drawdown_pct"] - a["max_drawdown_pct"]})
    return pd.DataFrame(out)


def fig7_robustness():
    d = score_set_diffs()
    costs = pd.read_csv(E / "a3_costs.csv")
    sets = ["Course", "Unchanged", "Blend", "Unified"]
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.0), gridspec_kw={"wspace": 0.38})
    for p, off in (("dev", -0.1), ("val", 0.1)):
        x = d[d["period"] == p].set_index("set").loc[sets]
        for a, col in ((ax[0], "sharpe"), (ax[1], "mdd")):
            a.scatter(np.arange(4) + off, x[col], s=20, edgecolor="white", linewidth=0.5, zorder=3,
                      **{**PERIOD_MARK[p], "label": PERIOD_MARK[p]["label"] if col == "sharpe" else None})
        c = costs[costs["period"] == p]
        ax[2].plot(c["cost_bps"], c["sharpe_B_minus_A"], color=PERIOD_MARK[p]["color"],
                   marker=PERIOD_MARK[p]["marker"], ms=4, mec="white", mew=0.5)
    for a, lab in ((ax[0], "(a) B − A Sharpe by selection scores"), (ax[1], "(b) B − A max drawdown (pp)")):
        a.set_xticks(range(4), sets, fontsize=6.5)
        a.set_xlim(-0.5, 3.5)
        a.grid(axis="x", visible=False)
        a.set_xlabel(lab)
    ax[2].set_xticks([6, 12, 20])
    ax[2].set_xlabel("(c) B − A Sharpe by cost (bp)")
    for a in ax:
        a.axhline(0, color=INK, lw=0.6)
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    save(fig, "fig7_robustness")


def fig8_attribution():
    comps = [("OUT_pct", "Dropped names\n(OUT)"), ("IN_pct", "Entering names\n(IN)"),
             ("COMMON_pct", "Reweighting\n(COMMON)"), ("rebalance_day_pct", "Rebalance\ndays")]
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.1), sharey=True, gridspec_kw={"wspace": 0.06})
    for a, (days, title) in zip(ax, (("all", "(a) All days"), ("A_worst10pct", "(b) A's worst 10% of days"))):
        for p, off in (("dev", -0.19), ("val", 0.19)):
            s = pd.read_csv(E / f"attribution_{p}_split.csv").set_index("days").loc[days]
            a.bar(np.arange(4) + off, [s[c] for c, _ in comps], width=0.36, color=PERIOD_MARK[p]["color"],
                  edgecolor="white", linewidth=0.8, label=f"{PERIOD_MARK[p]['label']}, total {s['active_sum_pct']:+.1f} pp")
        a.set_xticks(range(4), [l for _, l in comps])
        a.axhline(0, color=INK, lw=0.6)
        a.grid(axis="x", visible=False)
        a.set_title(title, loc="left")
        a.legend(loc="upper right")
    ax[0].set_ylabel("Summed active return of B − A (pp)")
    save(fig, "fig8_attribution")


def fig9_exposure():
    terms = [("SPY", "(a) Active return per 1% SPY move (bp)"), ("dDGS10", "(b) Active return per 1 bp DGS10 change (bp)")]
    rows = [("dev", "gate_on", "Dev, gate on"), ("dev", "gate_off", "Dev, gate off"),
            ("val", "gate_on", "Val, gate on"), ("val", "gate_off", "Val, gate off")][::-1]
    fig, ax = plt.subplots(2, 1, figsize=(COL1, 2.6), gridspec_kw={"hspace": 0.75})
    for a, (term, label) in zip(ax, terms):
        for y, (p, days, _) in enumerate(rows):
            x = pd.read_csv(E / f"attribution_{p}_exposure.csv")
            r = x[(x["days"] == days) & (x["term"] == term)].iloc[0]
            se = abs(r["coef"] / r["t_nw"])
            a.plot([r["coef"] - 1.96 * se, r["coef"] + 1.96 * se], [y, y], color=PERIOD_MARK[p]["color"], lw=1.0)
            a.scatter(r["coef"], y, s=20, color=PERIOD_MARK[p]["color"], marker=PERIOD_MARK[p]["marker"],
                      edgecolor="white", linewidth=0.5, zorder=3)
            a.text(1.02, y, f"t = {r['t_nw']:.2f}".replace("-", "−"), transform=a.get_yaxis_transform(),
                   va="center", fontsize=7)
        a.set_yticks(range(len(rows)), [r[2] for r in rows])
        a.axvline(0, color=INK, lw=0.6)
        a.grid(axis="y", visible=False)
        a.set_xlabel(label)
    save(fig, "fig9_exposure")


def fig0_architecture():
    """Weekly pipeline: course components outlined gray, the valuation filter outlined blue."""
    W, H = COL1, 3.30
    fig = plt.figure(figsize=(W, H))
    a = fig.add_axes([0, 0, 1, 1])
    a.set_xlim(0, W)
    a.set_ylim(0, H)
    a.axis("off")
    FILL = "#eaf2fc"

    def box(x0, y0, x1, y1, title, lines=(), ours=False):
        a.add_patch(matplotlib.patches.FancyBboxPatch(
            (x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.04",
            fc=FILL if ours else "white", ec=BLUE if ours else GRAY, lw=0.9 if ours else 0.7))
        n = 1 + len(lines)
        step = 0.135
        top = (y0 + y1) / 2 + (n - 1) * step / 2
        a.text((x0 + x1) / 2, top, title, ha="center", va="center", fontsize=7.5, fontweight="bold")
        for k, s in enumerate(lines, 1):
            a.text((x0 + x1) / 2, top - k * step, s, ha="center", va="center", fontsize=6.8)

    def arrow(x0, y0, x1, y1, label=None, side="right", dashed=False):
        a.annotate("", xy=(x1, y1), xytext=(x0, y0),
                   arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, shrinkA=0, shrinkB=0,
                                   mutation_scale=7, ls=(0, (3, 2)) if dashed else "-"))
        if label:
            dx = 0.04 if side == "right" else -0.04
            a.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, label, fontsize=6.8, va="center",
                   ha="left" if side == "right" else "right", style="italic")

    # rows: data / components / filter / portfolio
    box(0.03, 2.74, W - 0.03, 3.27, r"Point-in-time data view $D_t$",
        [r"$t$ = last session before rebalance day $d$",
         "prices, filings by known date, index members, DGS10"])
    box(0.03, 1.48, 0.80, 2.42, "Selection", ["monthly", "rank scores", "(course)"])
    box(1.12, 1.48, 2.62, 2.42, "Valuation", ["filing checks",
                                              "DCF, EV/EBITDA band, peer P/E",
                                              r"$V_i$ = median of methods (monthly)",
                                              r"$m_i = V_i / P_{i,t} - 1$"], ours=True)
    box(2.80, 1.48, W - 0.03, 2.42, "Rate gate", ["10-yr yield $y_t$", r"$g_t = 1$ if",
                                                  r"$y_t > y_{t-182\,\mathrm{d}}$"], ours=True)
    box(1.12, 0.80, W - 0.03, 1.22, "Filter", [r"if $g_t = 1$: drop $\leq 2$ names in top 10 with lowest $m_i < 0$"],
        ours=True)
    box(0.03, 0.04, W - 0.03, 0.56, "Portfolio (course)",
        ["top 10 growth_tech, score weights in [5%, 15%], 95% invested",
         r"trade at open of $d$, 6 bp per trade"])

    for x in (0.415, 1.87, 3.085):                         # data feeds every component
        arrow(x, 2.74, x, 2.42)
    arrow(0.80, 1.98, 1.12, 1.98)                          # selection ranks -> valuation
    a.text(0.96, 2.03, "top 15", ha="center", va="bottom", fontsize=6.8, style="italic")
    arrow(1.87, 1.48, 1.87, 1.22, r"$m_i$")
    arrow(3.085, 1.48, 3.085, 1.22, r"$g_t$")
    a.plot([0.66, 0.66], [1.48, 1.01], color=INK, lw=0.7, solid_capstyle="butt")   # candidates -> filter
    a.annotate("", xy=(1.12, 1.01), xytext=(0.66, 1.01),
               arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=7))
    a.text(0.62, 1.25, "candidates", ha="right", va="center", fontsize=6.8, style="italic", rotation=90)
    arrow(0.25, 1.48, 0.25, 0.56, "A", side="left", dashed=True)   # A skips the filter
    arrow(2.20, 0.80, 2.20, 0.56, "B")
    save(fig, "fig0_architecture")


if __name__ == "__main__":
    import sys
    figs = (fig0_architecture, fig1_equity, fig2_random, fig3_spectrum, fig4_ic, fig5_beta, fig6_baselines,
            fig7_robustness, fig8_attribution, fig9_exposure)
    for f in figs:
        if len(sys.argv) == 1 or any(f.__name__.startswith(k) for k in sys.argv[1:]):
            f()
    print("written:", sorted(x.name for x in FIG.glob("*.pdf")))
