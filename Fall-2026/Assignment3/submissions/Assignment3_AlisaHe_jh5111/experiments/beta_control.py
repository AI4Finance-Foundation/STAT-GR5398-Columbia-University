"""Matched high-beta veto, as registered in experiments/configs/beta_control_registration.txt.

    PYTHONHASHSEED=0 .venv/bin/python experiments/beta_control.py dev
    PYTHONHASHSEED=0 .venv/bin/python experiments/beta_control.py val

Runs A, B, H_cov and H_neg: each control drops exactly as many names as B that week (same gate, same
top 10), choosing the highest 252-session beta to SPY. dev / val only.
Writes output/experiments/beta_control_<period>.csv and beta_control_<period>_vs_random.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import run_portfolio as rp
from rand_control import percentile_row
from selection import MonthlyScores
from selection.config import load
from shared.data_view import DataBundle
from shared.periods import resolve
from valuation import student_valuation as sv
from vol_control import KEEP, daily_returns, paired_bootstrap, risk_stats

WINDOW, MIN_OBS = 252, 200


def trailing_beta(tickers, data) -> pd.Series:
    """OLS slope on SPY of daily log returns over the last 252 sessions, closes up to as_of only."""
    c = data.close(list(tickers) + ["SPY"], lookback=WINDOW + 1)
    r = np.log(c).diff().iloc[1:]
    out = {}
    for t in tickers:
        x = r[[t, "SPY"]].dropna()
        if len(x) >= MIN_OBS and x["SPY"].var() > 0:
            out[t] = x[t].cov(x["SPY"]) / x["SPY"].var()
    return pd.Series(out, dtype=float)


def matched_beta_values(real_values, population):
    """Stand-in for sv._monthly_values: mark the m_t highest-beta names (of `population`) to drop."""
    def values(as_of, tickers, data):
        m = real_values(as_of, tickers, data)
        top = [t for t in list(tickers)[:10] if t in m.index]
        mis = m["mispricing"].reindex(top)
        m_t = min(sv.DROP_WORST_K, int((mis < 0).sum()))
        pool = top if population == "cov" else list(mis.index[mis < 0])
        beta = trailing_beta(pool, data).sort_values(ascending=False)
        drop = list(beta.index[:m_t])
        s = pd.Series(1.0, index=pd.Index(list(m.index), name="ticker"))
        s.loc[drop] = -1.0 - np.arange(len(drop))
        return pd.DataFrame({"mispricing": s, "method_spread": 1.0, "n_methods": 1.0}).astype(float)
    return values


def main():
    period = sys.argv[1]
    if period not in ("dev", "val"):
        raise SystemExit("dev or val only")
    start, end = resolve(period, None, None)
    _, options, params, prices, _, universe = load(rp.CONFIG)
    ctx = {"options": options, "params": params, "prices": prices, "universe": universe,
           "scores": MonthlyScores(), "bundle": DataBundle.load(prices=prices)}
    real_values, real_filter = sv._monthly_values, sv.filter_candidates
    drops: dict = {}

    def logging_filter(label):
        def f(as_of, candidates, data):
            kept = real_filter(as_of, candidates, data)
            drops.setdefault(label, {})[pd.Timestamp(as_of)] = frozenset(
                {c.symbol for c in candidates} - {c.symbol for c in kept})
            return kept
        return f

    def run(label, valuation):
        print("running", label, flush=True)
        s = rp.run_one(f"betactl_{period}_{label}", start, end, valuation=valuation, timing="none",
                       stops=False, ctx=ctx)
        return {"run": label, **{c: s.get(c) for c in KEEP}}

    rows = [run("A", False)]
    sv._VALUE_CACHE.clear()
    try:
        sv.filter_candidates = logging_filter("B")
        rows.append(run("B", True))
        for label, pop in (("H_cov", "cov"), ("H_neg", "neg")):
            sv._monthly_values = matched_beta_values(real_values, pop)
            sv.filter_candidates = logging_filter(label)
            rows.append(run(label, True))
            sv._monthly_values = real_values
    finally:
        sv._monthly_values, sv.filter_candidates = real_values, real_filter

    rets = {r["run"]: daily_returns(Path("output") / f"betactl_{period}_{r['run']}") for r in rows}
    b = drops["B"]
    active = [d for d, g in b.items() if g]
    for r in rows:
        r.update(risk_stats(rets[r["run"]]))
        if r["run"].startswith("H_"):
            c = drops[r["run"]]
            r["same_drops_as_B"] = round(np.mean([c.get(d) == b[d] for d in active]), 3)
            r["same_count_as_B"] = round(np.mean([len(c.get(d, ())) == len(b[d]) for d in b]), 3)
            r.update(paired_bootstrap(rets["B"], rets[r["run"]]))
    table = pd.DataFrame(rows)
    out = Path("output") / "experiments"
    table.to_csv(out / f"beta_control_{period}.csv", index=False)

    runs = pd.read_csv(out / f"rand_control_{period}_runs.csv")
    rand = runs[runs["run"].str.startswith("R_cov")]
    ref = table.set_index("run")
    pct = pd.DataFrame([percentile_row(rand, who, ref.loc[who, m], m)
                        for m in ("sharpe", "max_drawdown_pct", "downside_dev_pct")
                        for who in ("B", "H_cov", "H_neg")])
    pct.to_csv(out / f"beta_control_{period}_vs_random.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.to_string(index=False)); print()
        print(pct.to_string(index=False))


if __name__ == "__main__":
    main()
