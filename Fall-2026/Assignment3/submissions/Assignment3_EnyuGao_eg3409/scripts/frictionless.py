import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

if not os.getenv("FINROBOT_SOURCE"):
    raise SystemExit("Set FINROBOT_SOURCE to the Assignment 2 source_code directory.")
SOURCE = Path(os.environ["FINROBOT_SOURCE"]).expanduser().resolve()
OUTPUT = SOURCE / "output"
DEST = Path("analysis_results/costs")
INITIAL = 100_000
COMMISSION, SLIPPAGE = 0.0001, 0.0005
PRECISION = dict(total_return_pct=2, cagr_pct=2, volatility_pct=2, sharpe=3,
                 max_drawdown_pct=2, calmar=3, turnover_per_year=2)


def metrics(nav):
    returns = nav.pct_change().dropna()
    ratio = nav.iloc[-1] / nav.iloc[0]
    growth = ratio ** (252 / len(returns)) - 1
    volatility = returns.std(ddof=1) * np.sqrt(252)
    drawdown = (nav / nav.cummax() - 1).min()
    return dict(first_close_usd=nav.iloc[0], final_usd=nav.iloc[-1],
                initial_cash_return_pct=100 * (nav.iloc[-1] / INITIAL - 1),
                total_return_pct=100 * (ratio - 1), cagr_pct=100 * growth,
                volatility_pct=100 * volatility, sharpe=252 * returns.mean() / volatility,
                max_drawdown_pct=100 * drawdown, calmar=growth / abs(drawdown))


def calculate(period, run, folder):
    net = pd.read_csv(folder / "equity.csv", index_col=0, parse_dates=True).equity
    trades = pd.read_csv(folder / "trades.csv", parse_dates=["date"])
    stats = json.loads((folder / "stats.json").read_text())
    assert net.index.is_unique and net.index.is_monotonic_increasing and net.gt(0).all()
    assert trades.date.isin(net.index).all() and len(trades) == stats["trades"]
    np.testing.assert_allclose(trades.qty * trades.price, trades.notional, atol=1e-7, rtol=0)
    daily = trades.notional.abs().groupby(trades.date).sum().reindex(net.index, fill_value=0)
    costs = daily * (COMMISSION + SLIPPAGE)
    gross = net + costs.cumsum()
    years = len(net) / 252
    turnover = daily.sum() / net.mean() / years
    actual, free = metrics(net), metrics(gross)
    for field, precision in PRECISION.items():
        measured = turnover if field == "turnover_per_year" else actual[field]
        assert round(measured, precision) == stats[field], (period, run, field)
    # Only cash changes. Every daily dollar P&L difference must equal that day's costs.
    np.testing.assert_allclose(np.diff(gross, prepend=INITIAL) - np.diff(net, prepend=INITIAL),
                               costs, atol=1e-8, rtol=0)
    np.testing.assert_allclose(free["final_usd"] - actual["final_usd"],
                               trades.notional.abs().sum() * .0006, atol=1e-8, rtol=0)
    path = pd.DataFrame(dict(period=period, run=run, date=net.index,
                             net_usd=net, traded_usd=daily, cost_usd=costs,
                             idle_cash_added_usd=costs.cumsum(), gross_usd=gross))
    summary = dict(period=period, run=run, sessions=len(net), trades=len(trades),
                   initial_cash_usd=INITIAL, first_day_cost_usd=costs.iloc[0],
                   turnover_per_year=turnover, traded_usd=daily.sum(),
                   commission_usd=COMMISSION*daily.sum(), slippage_usd=SLIPPAGE*daily.sum(),
                   cost_usd=costs.sum(), annual_cost_usd=costs.sum()/years,
                   annual_cost_bp_avg_net_nav=1e4*costs.sum()/years/net.mean(),
                   return_drag_pp=free["total_return_pct"]-actual["total_return_pct"],
                   cagr_drag_pp=free["cagr_pct"]-actual["cagr_pct"],
                   source_dir=str(folder.relative_to(SOURCE)))
    summary.update({"net_"+k: v for k, v in actual.items()})
    summary.update({"gross_"+k: v for k, v in free.items()})
    return path, summary


def decompose(period, a, b):
    """Net gap = zero-cost gap + cost effect. Only the common base is dollar-additive."""
    gap = dict(period=period, extra_cost_usd=b["cost_usd"]-a["cost_usd"],
               extra_annual_cost_usd=b["annual_cost_usd"]-a["annual_cost_usd"],
               extra_annual_cost_bp=b["annual_cost_bp_avg_net_nav"]-a["annual_cost_bp_avg_net_nav"])
    for metric in ["final_usd", "initial_cash_return_pct", "total_return_pct", "cagr_pct",
                   "volatility_pct", "sharpe", "max_drawdown_pct", "calmar"]:
        label = metric.replace("_pct", "_pp").replace("total_return", "first_close_return")
        net = b["net_"+metric] - a["net_"+metric]
        gross = b["gross_"+metric] - a["gross_"+metric]
        gap["net_B_minus_A_"+label] = net
        gap["gross_B_minus_A_"+label] = gross
        gap["cost_effect_"+label] = net - gross
    np.testing.assert_allclose(gap["cost_effect_final_usd"], -gap["extra_cost_usd"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(gap["cost_effect_initial_cash_return_pp"],
                               -100*gap["extra_cost_usd"]/INITIAL, atol=1e-10, rtol=0)
    return gap


def main():
    paths, summaries, gaps = [], [], []
    for period in ["dev", "val", "test"]:
        a = OUTPUT / f"{period}_A_selection"
        b = OUTPUT / ("phase6/dev_grid/absolute_m30_s2_n3" if period == "dev"
                      else f"{period}_B_valuation_absolute")
        for run, folder in [("A", a), ("B", b)]:
            path, summary = calculate(period, run, folder)
            paths.append(path)
            summaries.append(summary)
        assert paths[-2].index.equals(paths[-1].index)
        gaps.append(decompose(period, *summaries[-2:]))
    DEST.mkdir(parents=True, exist_ok=True)
    pd.concat(paths).to_csv(DEST / "paths.csv", index=False)
    pd.DataFrame(summaries).to_csv(DEST / "summary.csv", index=False)
    pd.DataFrame(gaps).to_csv(DEST / "decomposition.csv", index=False)
    print(pd.DataFrame(gaps)[["period", "extra_cost_usd", "net_B_minus_A_first_close_return_pp",
                              "gross_B_minus_A_first_close_return_pp", "cost_effect_first_close_return_pp"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
