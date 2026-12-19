"""Hindsight (oracle) references for the valuation filter, plus per-run cost metrics (Assignment 3).

Defined before running. Every rule keeps B's form: each week, drop k = 2 of the top 10
growth_tech names; the next-ranked names backfill. Only the ranking of the 10 changes.

    A           selection only
    B           the submitted rule (worst_k_rates: 2 most overvalued, only while DGS10 is rising)
    O_gate      oracle: drop the 2 names with the lowest realised return over the holding week
                (rebalance open -> next rebalance open), same rates gate as B
    O_gate_cov  same, but only among names B could value (separates ranking skill from coverage)
    O_always    oracle with no gate (every week)
    W_gate      anti-oracle: drop the 2 names with the HIGHEST realised return, same gate as B

The oracles read future prices on purpose. They are reference points, not strategies.

Cost metrics for every run: turnover / year, trades, names removed / week, and for B the filter's
wall-clock time per call and the share of the top 10 with a valuation (coverage).

    PYTHONHASHSEED=0 .venv/bin/python experiments/oracle.py dev
    PYTHONHASHSEED=0 .venv/bin/python experiments/oracle.py dev horizons    oracle ranked by 1 / 3 / 6-month returns
    PYTHONHASHSEED=0 .venv/bin/python experiments/oracle.py dev matched     oracle matched to B
Writes output/experiments/oracle_<period>.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import run_portfolio as rp
from selection import MonthlyScores
from selection.config import load
from shared.data_view import DataBundle
from shared.periods import record_test_run, resolve
from valuation import student_valuation as sv

HORIZONS = (21, 63, 126)   # sessions: about 1, 3 and 6 months
KEEP = ["total_return_pct", "cagr_pct", "volatility_pct", "sharpe", "max_drawdown_pct", "calmar",
        "trades", "turnover_per_year", "avg_removed_per_week"]


def forward_returns(prices, horizon=None, end=None):
    """as_of -> realised open-to-open return of each ticker from the rebalance day over the week the
    backtester holds it (horizon None), or over the next `horizon` sessions.

    end: if given, a window never runs past the last session on or before `end`, so the
    labels stay inside the period. The earlier runs used end=None (windows could cross the period end).
    """
    sessions, opens = prices.sessions, prices.open
    last = len(sessions) - 1 if end is None else sessions.searchsorted(pd.Timestamp(end), side="right") - 1

    def fwd(as_of, tickers):
        i0 = sessions.searchsorted(pd.Timestamp(as_of), side="right")   # rebalance day
        if i0 >= len(sessions):
            return pd.Series(dtype=float)
        week, j = sessions[i0].isocalendar()[:2], i0 + 1
        while horizon is None and j < len(sessions) and sessions[j].isocalendar()[:2] == week:
            j += 1
        if horizon is not None:
            j = i0 + horizon
        if i0 >= last:
            return pd.Series(dtype=float)
        d0, d1 = sessions[i0], sessions[min(j, last)]
        cols = [t for t in tickers if t in opens.columns]
        return (opens.loc[d1, cols] / opens.loc[d0, cols] - 1).dropna()
    return fwd


def hindsight_values(fwd, sign, restrict_to=None):
    """A stand-in for sv._monthly_values whose 'mispricing' is the realised forward return.

    worst_k drops the 2 most negative mispricings, so sign=+1 drops the worst performers (oracle) and
    sign=-1 the best (anti-oracle). Shifted by -10 so every name is eligible (worst_k needs < 0).
    """
    def values(as_of, tickers, data):
        t = list(tickers)
        if restrict_to is not None:
            t = list(restrict_to(as_of, t, data).index)
        r = fwd(as_of, t)
        return pd.DataFrame({"mispricing": sign * r - 10.0, "method_spread": 1.0, "n_methods": 1.0},
                            index=pd.Index(r.index, name="ticker")).astype(float)
    return values


def matched_hindsight_values(fwd, sign, real_values):
    """Matched oracle: same gate, same valued top-10 population and the same number of drops
    m_t as B each week; drops the m_t names with the worst (sign=+1) or best (sign=-1) realised
    holding-week return among them."""
    def values(as_of, tickers, data):
        m = real_values(as_of, tickers, data)
        top = [t for t in list(tickers)[:10] if t in m.index]
        m_t = min(sv.DROP_WORST_K, int((m["mispricing"].reindex(top) < 0).sum()))
        r = fwd(as_of, top).sort_values(ascending=sign > 0)
        drop = list(r.index[:m_t])
        s = pd.Series(1.0, index=pd.Index(list(m.index), name="ticker"))
        s.loc[drop] = -1.0 - np.arange(len(drop))
        return pd.DataFrame({"mispricing": s, "method_spread": 1.0, "n_methods": 1.0}).astype(float)
    return values


def main():
    period = sys.argv[1]
    start, end = resolve(period, None, None)
    _, options, params, prices, _, universe = load(rp.CONFIG)
    end = min(end, prices.sessions[-1].date())
    if period == "test":
        record_test_run("experiments/oracle.py", sys.argv[1:], start, end)
    ctx = {"options": options, "params": params, "prices": prices, "universe": universe,
           "scores": MonthlyScores(), "bundle": DataBundle.load(prices=prices)}
    fwd = forward_returns(prices)
    real_values, real_gate, real_filter, rule = sv._monthly_values, sv.rates_rising, sv.filter_candidates, sv.FILTER_RULE

    timing = {"calls": 0, "seconds": 0.0, "top10": 0, "valued": 0}

    def timed_filter(as_of, candidates, data):
        t0 = time.perf_counter()
        kept = real_filter(as_of, candidates, data)
        timing["seconds"] += time.perf_counter() - t0
        timing["calls"] += 1
        return kept

    def counting_values(as_of, tickers, data):
        m = real_values(as_of, tickers, data)
        top = list(tickers)[:10]
        timing["top10"] += len(top)
        timing["valued"] += int(m.index.isin(top).sum())
        return m

    def run(label, **info):
        print("running", label, flush=True)
        t0 = time.perf_counter()
        s = rp.run_one(f"oracle_{period}_{label}", start, end, valuation=label != "A", timing="none",
                       stops=False, ctx=ctx)
        return {"run": label, **{c: s.get(c) for c in KEEP}, "runtime_s": round(time.perf_counter() - t0, 1), **info}

    if sys.argv[2:] == ["horizons"]:
        # Dev only: does the valuation filter's share of the oracle's gain grow when the oracle
        # ranks by a longer forward window? B and O_gate at 1 week come from oracle_<period>.csv.
        rows = []
        try:
            sv.FILTER_RULE = "worst_k_rates"
            for h in HORIZONS:
                sv._monthly_values = hindsight_values(forward_returns(prices, h), +1)
                rows.append(run(f"O_gate_h{h}", horizon=h))
                sv._monthly_values = hindsight_values(forward_returns(prices, h), +1, restrict_to=real_values)
                rows.append(run(f"O_gate_cov_h{h}", horizon=h))
        finally:
            sv._monthly_values, sv.FILTER_RULE = real_values, rule
        table = pd.DataFrame(rows)
        table.to_csv(Path("output") / "experiments" / f"oracle_{period}_horizons.csv", index=False)
        print(table.to_string(index=False))
        return

    if sys.argv[2:] == ["matched"]:
        # Oracle matched to B (same gate, valued top 10, m_t drops), labels kept inside the period.
        # O_gate_in is the original O_gate with in-period labels, to show the effect of the clipping alone.
        fwd_in = forward_returns(prices, end=end)
        rows = [run("A")]
        sv._VALUE_CACHE.clear()
        rows.append(run("B"))
        try:
            sv.FILTER_RULE = "worst_k_rates"
            sv._monthly_values = hindsight_values(fwd_in, +1)
            rows.append(run("O_gate_in"))
            sv._monthly_values = matched_hindsight_values(fwd_in, +1, real_values)
            rows.append(run("O_match"))
            sv._monthly_values = matched_hindsight_values(fwd_in, -1, real_values)
            rows.append(run("W_match"))
        finally:
            sv._monthly_values, sv.FILTER_RULE = real_values, rule
        table = pd.DataFrame(rows)
        table.to_csv(Path("output") / "experiments" / f"oracle_{period}_matched.csv", index=False)
        print(table.to_string(index=False))
        return

    rows = [run("A")]

    sv._VALUE_CACHE.clear()
    sv.filter_candidates, sv._monthly_values = timed_filter, counting_values
    rows.append(run("B"))
    rows[-1].update(filter_ms_per_call=round(1000 * timing["seconds"] / max(timing["calls"], 1), 1),
                    filter_calls=timing["calls"], coverage_top10=round(timing["valued"] / max(timing["top10"], 1), 3))
    sv.filter_candidates, sv._monthly_values = real_filter, real_values   # value cache stays warm for O_gate_cov

    try:
        sv.FILTER_RULE = "worst_k_rates"
        sv._monthly_values = hindsight_values(fwd, +1)
        rows.append(run("O_gate"))
        sv._monthly_values = hindsight_values(fwd, +1, restrict_to=real_values)
        rows.append(run("O_gate_cov"))
        sv._monthly_values = hindsight_values(fwd, -1)
        rows.append(run("W_gate"))
        sv.rates_rising = lambda as_of, data: True
        sv._monthly_values = hindsight_values(fwd, +1)
        rows.append(run("O_always"))
    finally:
        sv._monthly_values, sv.rates_rising, sv.FILTER_RULE = real_values, real_gate, rule

    table = pd.DataFrame(rows)
    out = Path("output") / "experiments" / f"oracle_{period}.csv"
    table.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
