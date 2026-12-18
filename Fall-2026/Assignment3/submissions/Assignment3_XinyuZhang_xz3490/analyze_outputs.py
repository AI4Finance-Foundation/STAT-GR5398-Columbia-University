from pathlib import Path
import hashlib
import json
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
TABLES.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
PERIODS = ("dev", "val", "test")
PERIOD_NAMES = {"dev": "Development", "val": "Validation", "test": "Test"}
DENOMINATORS = {"dev": 1200, "val": 480, "test": 680}
BLUE, ORANGE, GRAY = "#235789", "#C76D2B", "#69737C"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.axisbelow": True, "savefig.bbox": "tight",
})


def read(name):
    return pd.read_csv(EVIDENCE / name)


def nw_stats(x, lags=2):
    x = np.asarray(x, dtype=float)
    z, n = x - x.mean(), len(x)
    omega = z @ z / n
    for j in range(1, lags + 1):
        omega += 2 * (1 - j / (lags + 1)) * (z[j:] @ z[:-j]) / n
    se = np.sqrt(omega / n)
    return {"mean": float(x.mean()), "se": float(se), "t": float(x.mean() / se), "months": n}


def ic_series(d, h=63):
    col = f"ret_{h}"
    result = []
    for _, g in d.dropna(subset=["mispricing", col]).groupby("as_of"):
        if len(g) >= 5:
            v = g.mispricing.rank().corr(g[col].rank())
            if pd.notna(v):
                result.append(v)
    return np.asarray(result)


def write_table(name, spec, header, rows):
    text = "\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n"
    text += " & ".join(header) + " \\\\\n\\midrule\n"
    text += "\n".join(" & ".join(map(str, row)) + " \\\\" for row in rows)
    text += "\n\\bottomrule\n\\end{tabular}\n"
    (TABLES / f"{name}.tex").write_text(text)


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"Creator": "A3 analysis of frozen A2 outputs", "CreationDate": None, "ModDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=320)
    plt.close(fig)


def main():
    provenance = json.loads((EVIDENCE / "provenance.json").read_text())
    for name, expected in provenance["files"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    logs = [json.loads(line) for line in (EVIDENCE / "test_runs.jsonl").read_text().splitlines() if line.strip()]
    assert len(logs) == 3
    assert all(x["git_head"] == provenance["experimental_commit"] for x in logs)

    valuation_rows, valuation = [], {}
    for period in PERIODS:
        for label, prefix in (("Example", "example_"), ("Combined", "")):
            d = read(f"valuation_eval_{prefix}{period}.csv")
            mature = d.dropna(subset=["price_252", "low", "high"])
            stats = nw_stats(ic_series(d))
            stats.update({
                "valued": len(d), "candidate_slots": DENOMINATORS[period],
                "coverage_pct": 100 * len(d) / DENOMINATORS[period],
                "range_n": len(mature),
                "range_pct": 100 * ((mature.low <= mature.price_252) & (mature.price_252 <= mature.high)).mean(),
                "relative_width_pct": 100 * ((mature.high - mature.low) / mature.price).median(),
            })
            valuation[f"{period}_{label.lower()}"] = stats
            valuation_rows.append([
                period, label, f"{stats['coverage_pct']:.1f}",
                f"{stats['mean']:+.3f}", f"{stats['t']:+.2f}",
                f"{stats['range_pct']:.1f}", f"{stats['relative_width_pct']:.1f}", stats["range_n"],
            ])
    write_table("valuation", "llrrrrrr", ["Period", "Signal", "Valued (\\%)", "IC$_{63}$", "HAC $t$", "Range (\\%)", "Width (\\%)", "$n_{252}$"], valuation_rows)

    portfolio_rows, portfolio = [], {}
    benchmarks = read("experiments/benchmarks.csv")
    for period in PERIODS:
        a = read(f"ablation_{period}.csv")
        portfolio[period] = {}
        for letter, label in (("A", "A: selection"), ("B", "B: combined screen")):
            r = a[a.run.str.contains(f"_{letter}_")].iloc[0]
            portfolio[period][letter] = r.to_dict()
            portfolio_rows.append([period, label, f"{r.total_return_pct:.2f}", f"{r.cagr_pct:.2f}",
                                   f"{r.volatility_pct:.2f}", f"{r.sharpe:.3f}", f"{r.max_drawdown_pct:.2f}", f"{r.turnover_per_year:.2f}"])
        for label in ("SPY", "QQQ"):
            r = benchmarks[(benchmarks.period == period) & (benchmarks.benchmark == label)].iloc[0]
            portfolio_rows.append([period, label, f"{r.total_return_pct:.2f}", f"{r.cagr_pct:.2f}",
                                   f"{r.volatility_pct:.2f}", f"{r.sharpe:.3f}", f"{r.max_drawdown_pct:.2f}", "---"])
    write_table("portfolio", "llrrrrrr", ["Period", "Policy", "Return (\\%)", "CAGR (\\%)", "Vol. (\\%)", "Sharpe", "MDD (\\%)", "Turnover/yr"], portfolio_rows)

    year = read("experiments/yearly_ab.csv")
    envelope, envelope_rows = {}, []
    for period in PERIODS:
        g = year[year.period == period]
        best = 100 * (np.prod(1 + g[["A_ret", "B_ret"]].max(axis=1) / 100) - 1)
        envelope[period] = float(best)
        envelope_rows.append([period, f"{best:.2f}", f"{portfolio[period]['A']['total_return_pct']:.2f}",
                              f"{portfolio[period]['B']['total_return_pct']:.2f}"])
    write_table("envelope", "lrrr", ["Period", "Ideal envelope (\\%)", "A (\\%)", "B (\\%)"], envelope_rows)

    paired, paired_rows = {}, []
    for period in PERIODS:
        a = read(f"valuation_eval_{period}.csv")
        b = read(f"valuation_eval_example_{period}.csv")
        pair = a.merge(b, on=["as_of", "ticker"], suffixes=("_b", "_ex")).dropna(subset=["price_252_b", "price_252_ex"])
        assert np.allclose(pair.price_252_b, pair.price_252_ex)
        pair_stats = {"n": len(pair)}
        for key, suffix in (("combined", "_b"), ("example", "_ex")):
            pair_stats[f"{key}_coverage_pct"] = 100 * ((pair[f"low{suffix}"] <= pair[f"price_252{suffix}"]) & (pair[f"price_252{suffix}"] <= pair[f"high{suffix}"])).mean()
            pair_stats[f"{key}_width_pct"] = 100 * ((pair[f"high{suffix}"] - pair[f"low{suffix}"]) / pair[f"price{suffix}"]).median()
        paired[period] = pair_stats
        paired_rows.append([period, len(pair),
            f"{pair_stats['example_coverage_pct']:.1f}", f"{pair_stats['combined_coverage_pct']:.1f}",
            f"{pair_stats['example_width_pct']:.1f}", f"{pair_stats['combined_width_pct']:.1f}"])
    write_table("paired_ranges", "lrrrrr", ["Period", "$n$", "Ex. hit (\\%)", "Comb. hit (\\%)", "Ex. width (\\%)", "Comb. width (\\%)"], paired_rows)

    method_rows, methods = [], []
    for name, label in (("dcf", "DCF"), ("ev", "EV/EBITDA"), ("peer_pe", "Peer P/E")):
        d = read(f"experiments/method_eval_{name}_dev.csv")
        stats = nw_stats(ic_series(d))
        methods.append({"method": label, "coverage": 100 * len(d) / 1200, "ic": stats["mean"], "n": len(d)})
        method_rows.append([label, len(d), f"{100*len(d)/1200:.1f}", f"{stats['mean']:+.3f}"])
    combined = valuation["dev_combined"]
    methods.append({"method": "Combined", "coverage": combined["coverage_pct"], "ic": combined["mean"], "n": combined["valued"]})
    method_rows.append(["Combined", combined["valued"], f"{combined['coverage_pct']:.1f}", f"{combined['mean']:+.3f}"])
    write_table("methods", "lrrr", ["Dev signal", "Rows", "Valued (\\%)", "IC$_{63}$"], method_rows)

    engine_rows = []
    for period in ("dev", "val"):
        d = read(f"experiments/ablation_engine_{period}.csv")
        for _, r in d.iterrows():
            label = r.run.split("_")[0]
            engine_rows.append([period, label, f"{r.total_return_pct:.2f}", f"{r.sharpe:.3f}", f"{r.max_drawdown_pct:.2f}"])
    write_table("engine", "llrrr", ["Period", "Run", "Return (\\%)", "Sharpe", "MDD (\\%)"], engine_rows)

    cost_rows = []
    for c, g in read("experiments/cost_sensitivity_dev.csv").groupby("cost_bps", sort=False):
        ra, rb = g[g.run == "A"].iloc[0], g[g.run == "B"].iloc[0]
        cost_rows.append([int(c), f"{ra.total_return_pct:.2f}", f"{rb.total_return_pct:.2f}",
                          f"{rb.total_return_pct-ra.total_return_pct:+.2f}", f"{ra.sharpe:.3f}", f"{rb.sharpe:.3f}"])
    write_table("cost", "rrrrrr", ["Cost (bp)", "A ret. (\\%)", "B ret. (\\%)", "$\\Delta$ (pp)", "A SR", "B SR"], cost_rows)

    naive_rows = []
    for period in ("dev", "val"):
        d = read(f"experiments/baseline_filter_{period}.csv")
        for _, r in d.iterrows():
            naive_rows.append([period, "Combined" if r.valuation == "value" else "Trailing P/E",
                               f"{r.total_return_pct:.2f}", f"{r.sharpe:.3f}", f"{r.max_drawdown_pct:.2f}"])
    write_table("naive_filter", "llrrr", ["Period", "Signal", "Return (\\%)", "Sharpe", "MDD (\\%)"], naive_rows)

    summary = {
        "valuation": valuation, "paired_ranges": paired, "methods": methods,
        "ideal_envelope_pct": envelope,
        "new_backtests": 0, "historical_test_log_entries": len(logs),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }
    (ROOT / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(7.05, 2.05))
    ax.set(xlim=(-0.15, 10.05), ylim=(0, 3.2))
    ax.axis("off")
    boxes = [
        (0.0, 1.9, 2.5, "Archived inputs", "Prices, filings\nMembers, rates"),
        (3.15, 1.9, 3.05, "DataView and checks", "Known dates, share basis, gaps"),
        (6.85, 1.9, 3.05, "Three valuation modules", "Own EV/EBITDA | Peer P/E | DCF"),
        (6.85, 0.15, 3.05, "Available-method median", "Value, range, valid methods"),
        (3.15, 0.15, 3.05, "Rate-conditioned veto", "Remove up to 2; preserve ranks"),
        (0.0, 0.15, 2.5, "Course execution", "Backfill, allocate, next open"),
    ]
    for x, y, w, title, desc in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, 0.9, boxstyle="round,pad=0.06,rounding_size=0.06",
                                   linewidth=0.9, edgecolor=BLUE, facecolor="#F4F7FA"))
        ax.text(x+w/2, y+0.61, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=BLUE)
        ax.text(x+w/2, y+0.25, desc, ha="center", va="center", fontsize=7.3, color="#26333F")
    for start, end in [((2.55,2.35),(3.08,2.35)), ((6.25,2.35),(6.78,2.35)),
                       ((8.375,1.85),(8.375,1.12)), ((6.78,0.6),(6.25,0.6)), ((3.08,0.6),(2.55,0.6))]:
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=10,lw=1,color=GRAY))
    save(fig, "architecture")

    fig, ax = plt.subplots(figsize=(3.42, 2.45))
    colors = [BLUE if x >= 0 else ORANGE for x in year.B_minus_A]
    ax.bar(range(len(year)), year.B_minus_A, color=colors, width=0.7)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(range(len(year)), [str(x)[2:] + ("*" if x == 2026 else "") for x in year.year])
    ax.set_ylabel("B minus A annual return (pp)")
    ax.set_xlabel("Calendar year (2026 through October 9)")
    for i, row in year.iterrows():
        if row.year in (2022, 2023, 2024, 2025, 2026):
            ax.text(i, row.B_minus_A + (0.35 if row.B_minus_A >= 0 else -0.35),
                    f"{row.B_minus_A:+.2f}", ha="center", va="bottom" if row.B_minus_A>=0 else "top", fontsize=7)
    ax.set_ylim(-8.5, 12.2)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout(pad=.2)
    save(fig, "yearly_edge")

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.3), gridspec_kw={"width_ratios":[1,1.12]})
    x = np.arange(3)
    for offset, key, label, color in [(-.18, "example", "Trailing-P/E example", GRAY), (.18, "combined", "Combined valuation", BLUE)]:
        vals = [valuation[f"{p}_{key}"] for p in PERIODS]
        axes[0].bar(x+offset, [v["coverage_pct"] for v in vals], .32, color=color, label=label)
        axes[1].errorbar(x+offset, [v["mean"] for v in vals], [1.96*v["se"] for v in vals], fmt="o", capsize=3, color=color, ms=4)
    axes[0].set_ylabel("Valuation coverage (%)")
    axes[0].set_ylim(0,100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
    axes[1].set_ylabel("Rank IC, 63 sessions")
    axes[1].axhline(0,color=GRAY,lw=.8)
    axes[1].set_ylim(-.30,.22)
    for ax in axes:
        ax.set_xticks(x,["Dev","Val","Test"])
        ax.grid(axis="y",alpha=.18)
    fig.tight_layout(pad=.4,w_pad=2,rect=(0,.12,1,1))
    save(fig, "signal_quality")

    fig, ax = plt.subplots(figsize=(3.42, 2.25))
    labels = ["Full", "No DCF", "No EV", "No peer P/E"]
    d = read("experiments/diag_methods_dev.csv").set_index("run")
    srs = [portfolio["dev"]["B"]["sharpe"], *[d.loc[n,"sharpe"] for n in ("without_dcf","without_ev","without_peer_pe")]]
    ax.barh(range(4), srs, color=[BLUE,GRAY,ORANGE,GRAY], height=.57)
    ax.axvline(portfolio["dev"]["A"]["sharpe"],color=GRAY,lw=1,ls="--",label="Selection A")
    ax.set_yticks(range(4),labels)
    ax.invert_yaxis()
    ax.set_xlim(.94,1.025)
    ax.set_xlabel("Development Sharpe")
    for i,v in enumerate(srs):
        ax.text(v+.001,i,f"{v:.3f}",va="center",fontsize=8, bbox={"facecolor":"white","edgecolor":"none","pad":0.4}, zorder=4)
    fig.tight_layout(pad=.3)
    save(fig, "method_ablation")
    print(json.dumps({"verified_files":len(provenance["files"]),"valuation":valuation,"paired":paired,"ideal_envelope":envelope},indent=2))


if __name__ == "__main__":
    main()
