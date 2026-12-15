"""Regenerate paper exhibits. See README for input locations and dependencies."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

parser = argparse.ArgumentParser()
parser.add_argument("assignment2", type=Path)
parser.add_argument("source_code", type=Path)
parser.add_argument("replay", type=Path, help="Separate working directory for the course timing baselines")
parser.add_argument("--run-baselines", action="store_true")
args = parser.parse_args()
old, course, replay = [p.resolve() for p in (args.assignment2, args.source_code, args.replay)]
here = Path(__file__).resolve().parents[1]
out, figs = here/"results", here/"figures"
periods = ["dev", "val", "test", "forward"]
if args.run_baselines:
    import os
    configs = replay/"selection/configs"
    configs.parent.mkdir(parents=True, exist_ok=True)
    if not configs.exists():
        configs.symlink_to(course/"selection/configs", target_is_directory=True)
    for period in periods:
        for rule in ("engine", "sma200", "none"):
            subprocess.run([sys.executable, str(course/"run_portfolio.py"), "--period", period] + ([] if rule=="none" else ["--timing", rule]),
                           cwd=replay, env=dict(os.environ, PYTHONHASHSEED="0"), check=True)

def series(folder):
    return pd.read_csv(folder/"equity.csv", index_col=0, parse_dates=True).equity

def block_interval(x, block, rng):
    # Circular blocks preserve local dependence. Percentile interval for annualized mean.
    n = len(x)
    starts = rng.integers(n, size=(3000, int(np.ceil(n/block))))
    idx = (starts[:, :, None] + np.arange(block)) % n
    draw = x[idx.reshape(3000, -1)[:, :n]].mean(axis=1)*25200
    return np.quantile(draw, [.025, .975])

def contribution(folder, closes):
    nav = series(folder)
    journal = pd.read_csv(folder/"trades.csv", parse_dates=["date"])
    def wide(column):
        return journal.pivot_table(index="date", columns="symbol", values=column, aggfunc="sum",
                                   fill_value=0).reindex(nav.index, fill_value=0)
    positions = wide("qty").cumsum()
    mark = closes.reindex(index=nav.index, columns=positions.columns)
    assert not (positions.ne(0) & mark.isna()).any().any()
    values = positions * mark.fillna(0)
    # The course return starts at the first close. Exclude first-day fills from cash flows.
    notionals = wide("notional").iloc[1:].sum()
    costs = journal.loc[journal.date.gt(nav.index[0])].groupby("symbol").notional.apply(lambda x: x.abs().sum())*.0006
    gross = (values.iloc[-1]-values.iloc[0]-notionals)*100/nav.iloc[0]
    fee = costs.reindex(gross.index, fill_value=0)*100/nav.iloc[0]
    diff = (gross-fee).sum() - 100*(nav.iloc[-1]/nav.iloc[0]-1)
    assert abs(diff) < .001, f"Trade reconstruction error: {diff}"
    return pd.DataFrame({"gross":gross, "fees":fee, "net":gross-fee})

prices = pd.read_parquet(course/"data/prices/daily_adjusted.parquet",columns=["symbol","date","close"])
prices["date"] = pd.to_datetime(prices.date)
closes = prices.pivot_table(index="date",columns="symbol",values="close",aggfunc="last").sort_index().ffill()
bmk = pd.read_csv(old/"analysis/benchmark_metrics.csv")
curves = pd.read_csv(old/"analysis/benchmark_curves.csv",parse_dates=["date"])
summary, stats, components, paths = [], [], [], {}
for period in periods:
    pair = {}
    for variant in ["course","v2"]:
        folders = {}
        for label,suffix in [("A","selection"),("B","valuation")]:
            folder = old/"output"/f"{period}_monthly_scores_{label}_{suffix}" if variant=="course" else old/"bonus/feature_ablation_v2/raw_portfolio_results"/f"{period}_{label}"
            folders[label]=folder
            pair[label]=series(folder)
            summary.append(dict(period=period,model=variant+label,**json.loads((folder/"stats.json").read_text())))
        assert pair["A"].index.equals(pair["B"].index)
        dd = pair["B"].pct_change().iloc[1:]-pair["A"].pct_change().iloc[1:]
        for block in [20,63]:
            if len(dd) < 2*block:
                continue
            lo,hi=block_interval(dd.to_numpy(),block,np.random.default_rng(2524))
            stats.append([period,variant,block,len(dd),dd.mean()*25200,lo,hi])
        attribution = contribution(folders["B"],closes).subtract(contribution(folders["A"],closes),fill_value=0)
        components.append(attribution.rename_axis("symbol").reset_index().assign(period=period,variant=variant))
        if variant=="course":
            paths[period]=pd.DataFrame({k:100*v/v.iloc[0] for k,v in pair.items()})
    control = replay/"output"/f"{period}_selection"
    summary.append(dict(period=period,model="replayA",**json.loads((control/"stats.json").read_text())))
    saved = series(old/"output"/f"{period}_monthly_scores_A_selection")
    repeated = series(control)
    assert saved.index.equals(repeated.index)
    summary[-1]["max_abs_control_nav_diff_usd"] = (repeated-saved).abs().max()
    best = max((r for r in summary if r["period"]==period and r["model"] in ["courseA","courseB"]), key=lambda r:r["total_return_pct"])
    summary.append(dict(best, model="hindsightAB"))
    for rule in ["sma200","engine"]:
        folder=replay/"output"/f"{period}_timing_{rule}"
        summary.append(dict(period=period,model=rule,**json.loads((folder/"stats.json").read_text())))
    for row in bmk[bmk.period==period].to_dict("records"):
        summary.append(dict(model=row["benchmark"],**row))
    cs=curves[curves.period==period].pivot(index="date",columns="benchmark",values="normalized_value")
    paths[period]=paths[period].join(cs)

summary=pd.DataFrame(summary)
summary.to_csv(out/"portfolio.csv",index=False)
inference=pd.DataFrame(stats,columns=["period","variant","block_sessions","daily_pairs","annualized_mean_pp","lower_pp","upper_pp"])
inference.to_csv(out/"intervals.csv",index=False)
attribution=pd.concat(components,ignore_index=True)
attribution.to_csv(out/"contributions.csv",index=False)
style={"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42}
plt.rcParams.update(style)
fig, axs=plt.subplots(2,2,figsize=(7.0,4.3),layout="constrained")
for period,ax in zip(periods,axs.flat):
    paths[period].plot(ax=ax,linewidth=1.1,color=["#193753","#bd5523","#90959f","#59958b"],legend=False)
    ax.set_title({"dev":"Development","val":"Validation","test":"Test","forward":"Short forward"}[period],loc="left")
    ax.set_ylabel("Wealth (first close = 100)");ax.set_xlabel("");ax.grid(axis="y",alpha=.2)
axs[0,0].legend(ncol=2,fontsize=7)
fig.savefig(figs/"wealth.pdf");plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7.0,2.8),layout="constrained")
for variant,ax in zip(["course","v2"],axs):
    rows=attribution.query("period=='test' and variant==@variant").sort_values("net")
    shown=pd.concat([rows.head(3),rows.tail(3)])
    ax.barh(shown.symbol,shown.net,color=["#ad573b" if x<0 else "#28706c" for x in shown.net])
    ax.set_xlabel("B minus A (percentage points)");ax.axvline(0,color="#444",linewidth=.6)
    ax.set_title("Course ranking" if variant=="course" else "v2 ranking",loc="left")
fig.savefig(figs/"attribution.pdf");plt.close(fig)
fig,ax=plt.subplots(figsize=(7,2.0));ax.set(xlim=(0,10),ylim=(0,3));ax.axis("off")
def box(x,y,w,words):
    ax.add_patch(FancyBboxPatch((x,y),w,.76,boxstyle="round,pad=.04",fc="#f4f7f8",ec="#264b61",lw=1))
    ax.text(x+w/2,y+.38,words,ha="center",va="center",fontsize=8)
def arrow(a,b):
    ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",lw=1,color="#31536a"))
box(.05,1.1,1.65,"Dated inputs\nMonthly scores")
box(2.65,2.0,2.1,"A: retain ranking")
box(2.65,.2,2.1,"B: value candidates\nApply exclusion rule")
box(5.65,1.1,1.8,"Rank and size\nWeekly open")
box(8.2,1.1,1.65,"Fills and fees\nDaily wealth")
for y in [2.38,.58]:
    arrow((1.75,1.48),(2.6,y));arrow((4.8,y),(5.6,1.48))
arrow((7.5,1.48),(8.15,1.48))
fig.savefig(figs/"pipeline.pdf",bbox_inches="tight",pad_inches=.04);plt.close(fig)
print(inference.to_string(index=False))
print(summary.pivot(index="model",columns="period",values="total_return_pct").to_string())
for name,rows in attribution.query("period=='test'").groupby("variant"):
    print(name,rows.nlargest(3,"net")[["symbol","net"]],rows.nsmallest(3,"net")[["symbol","net"]],rows[["gross","fees","net"]].sum())
