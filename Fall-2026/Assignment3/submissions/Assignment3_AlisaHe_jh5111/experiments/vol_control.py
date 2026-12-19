"""Matched volatility veto, as registered in experiments/configs/vol_control_registration.txt.

    PYTHONHASHSEED=0 .venv/bin/python experiments/vol_control.py dev
    PYTHONHASHSEED=0 .venv/bin/python experiments/vol_control.py val

Runs A, B (the submitted rule), V_cov and V_neg. Each control drops exactly as many names as B that
week (same gate, same top 10); only which names changes. dev / val only.
Writes output/experiments/vol_control_<period>.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import run_portfolio as rp
from selection import MonthlyScores
from selection.config import load
from shared.data_view import DataBundle
from shared.periods import resolve
from valuation import student_valuation as sv

WINDOW, MIN_OBS = 63, 50
BLOCK, DRAWS, SEED = 21, 5000, 0
KEEP = ["total_return_pct", "sharpe", "max_drawdown_pct", "volatility_pct", "turnover_per_year",
        "avg_removed_per_week"]


def trailing_vol(tickers, data) -> pd.Series:
    """63-session std of daily log returns, closes up to as_of only."""
    c = data.close(tickers, lookback=WINDOW + 1)
    r = np.log(c).diff().iloc[1:]
    v = r.std()
    return v[r.notna().sum() >= MIN_OBS].dropna()


def matched_values(real_values, population):
    """Stand-in for sv._monthly_values: the names marked negative are exactly the ones to drop.

    m_t = how many names B would drop (its negative-mispricing names in the top 10, at most 2).
    The control drops the m_t highest-volatility names of `population` ('cov' = valued top-10 names,
    'neg' = valued top-10 names with mispricing < 0). The real gate is applied afterwards by the filter.
    """
    def values(as_of, tickers, data):
        m = real_values(as_of, tickers, data)
        top = [t for t in list(tickers)[:10] if t in m.index]
        mis = m["mispricing"].reindex(top)
        m_t = min(sv.DROP_WORST_K, int((mis < 0).sum()))
        pool = top if population == "cov" else list(mis.index[mis < 0])
        vol = trailing_vol(pool, data).sort_values(ascending=False)
        drop = list(vol.index[:m_t])
        s = pd.Series(1.0, index=pd.Index(list(m.index), name="ticker"))
        s.loc[drop] = -1.0 - np.arange(len(drop))
        return pd.DataFrame({"mispricing": s, "method_spread": 1.0, "n_methods": 1.0}).astype(float)
    return values


def daily_returns(label_dir: Path) -> pd.Series:
    e = pd.read_csv(label_dir / "equity.csv", index_col=0, parse_dates=True)["equity"]
    return e.pct_change().dropna()


def sharpe(r) -> float:
    return float(np.sqrt(252) * r.mean() / r.std()) if r.std() > 0 else np.nan


def mdd(r) -> float:
    w = np.cumprod(1 + np.asarray(r))
    return float((w / np.maximum.accumulate(w) - 1).min() * 100)


def risk_stats(r: pd.Series) -> dict:
    q = r.quantile(0.05)
    return {"downside_dev_pct": round(float(np.sqrt((np.minimum(r, 0) ** 2).mean() * 252) * 100), 2),
            "cvar5_daily_pct": round(float(r[r <= q].mean() * 100), 3)}


def paired_bootstrap(rb: pd.Series, rc: pd.Series) -> dict:
    """Circular block bootstrap of Sharpe(B) - Sharpe(control) and MDD(B) - MDD(control)."""
    x = pd.concat([rb, rc], axis=1).dropna().to_numpy()
    n = len(x)
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n, size=(DRAWS, int(np.ceil(n / BLOCK))))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(DRAWS, -1)[:, :n] % n
    ds, dm = np.empty(DRAWS), np.empty(DRAWS)
    for i in range(DRAWS):
        s = x[idx[i]]
        ds[i] = sharpe(pd.Series(s[:, 0])) - sharpe(pd.Series(s[:, 1]))
        dm[i] = mdd(s[:, 0]) - mdd(s[:, 1])
    return {"sharpe_B_minus_ctrl": round(sharpe(rb) - sharpe(rc), 3),
            "sharpe_diff_ci": [round(float(v), 3) for v in np.percentile(ds, [2.5, 97.5])],
            "p_B_beats_ctrl_sharpe": round(float((ds > 0).mean()), 3),
            "mdd_B_minus_ctrl_pp": round(mdd(rb) - mdd(rc), 2),
            "mdd_diff_ci": [round(float(v), 2) for v in np.percentile(dm, [2.5, 97.5])]}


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
            gone = {c.symbol for c in candidates} - {c.symbol for c in kept}
            drops.setdefault(label, {})[pd.Timestamp(as_of)] = frozenset(gone)
            return kept
        return f

    def run(label, valuation):
        print("running", label, flush=True)
        s = rp.run_one(f"volctl_{period}_{label}", start, end, valuation=valuation, timing="none",
                       stops=False, ctx=ctx)
        return {"run": label, **{c: s.get(c) for c in KEEP}}

    rows = [run("A", False)]
    sv._VALUE_CACHE.clear()
    try:
        sv.filter_candidates = logging_filter("B")
        rows.append(run("B", True))
        for label, pop in (("V_cov", "cov"), ("V_neg", "neg")):
            sv._monthly_values = matched_values(real_values, pop)
            sv.filter_candidates = logging_filter(label)
            rows.append(run(label, True))
            sv._monthly_values = real_values
    finally:
        sv._monthly_values, sv.filter_candidates = real_values, real_filter

    rets = {r["run"]: daily_returns(Path("output") / f"volctl_{period}_{r['run']}") for r in rows}
    b = drops["B"]
    active = [d for d, g in b.items() if g]
    for r in rows:
        r.update(risk_stats(rets[r["run"]]))
        if r["run"] in ("V_cov", "V_neg"):
            c = drops[r["run"]]
            r["weeks_with_drops"] = len(active)
            r["same_drops_as_B"] = round(np.mean([c.get(d) == b[d] for d in active]), 3) if active else np.nan
            r["same_count_as_B"] = round(np.mean([len(c.get(d, ())) == len(b[d]) for d in b]), 3)
            r.update(paired_bootstrap(rets["B"], rets[r["run"]]))
    table = pd.DataFrame(rows)
    out = Path("output") / "experiments" / f"vol_control_{period}.csv"
    table.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
