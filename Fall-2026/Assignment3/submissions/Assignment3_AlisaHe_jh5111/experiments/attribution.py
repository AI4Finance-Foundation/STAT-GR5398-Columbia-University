"""Decision-aligned attribution of B - A, as registered in experiments/configs/attribution_registration.txt.

    PYTHONHASHSEED=0 .venv/bin/python experiments/attribution.py dev
    PYTHONHASHSEED=0 .venv/bin/python experiments/attribution.py val

Runs A and B once (same as run_portfolio), rebuilds daily holdings from trades.csv and splits the
daily active return into OUT / IN / COMMON names plus a rebalance-day residual. dev / val only.
Writes output/experiments/attribution_<period>_{split,exposure,drops,weeks}.csv.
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

OUT_DIR = Path("output") / "experiments"


def holdings(trades: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """End-of-day share counts per session (trades happen at the open, so they count that day)."""
    t = trades.assign(date=pd.to_datetime(trades["date"]))
    q = t.pivot_table(index="date", columns="symbol", values="qty", aggfunc="sum").reindex(sessions).fillna(0)
    return q.cumsum()


def daily_split(qa, qb, close, eq_a, eq_b, rebal_days):
    """Per session: active return and its OUT / IN / COMMON split (non-rebalance days only)."""
    syms = sorted(set(qa.columns) | set(qb.columns))
    qa, qb, px = qa.reindex(columns=syms, fill_value=0), qb.reindex(columns=syms, fill_value=0), close[syms]
    r = px.pct_change()
    wa = (qa.shift(1) * px.shift(1)).div(eq_a.shift(1), axis=0)
    wb = (qb.shift(1) * px.shift(1)).div(eq_b.shift(1), axis=0)
    ha, hb = qa.shift(1) > 0, qb.shift(1) > 0
    out = (-(wa * r)).where(ha & ~hb).sum(axis=1)
    inn = (wb * r).where(hb & ~ha).sum(axis=1)
    com = ((wb - wa) * r).where(ha & hb).sum(axis=1)
    ra, rb = eq_a.pct_change(), eq_b.pct_change()
    d = pd.DataFrame({"r_A": ra, "r_B": rb, "active": rb - ra, "OUT": out, "IN": inn, "COMMON": com})
    d["rebalance_day"] = d.index.isin(rebal_days)
    d.loc[d["rebalance_day"], ["OUT", "IN", "COMMON"]] = np.nan
    d["check"] = d["active"] - d[["OUT", "IN", "COMMON"]].sum(axis=1, min_count=1)
    return d.iloc[1:], wa, wb


def nw_ols(y: pd.Series, X: pd.DataFrame, lags=5) -> pd.DataFrame:
    """OLS with Newey-West (Bartlett) standard errors."""
    Z = np.column_stack([np.ones(len(X)), X.to_numpy()])
    yv = y.to_numpy()
    beta = np.linalg.lstsq(Z, yv, rcond=None)[0]
    e = yv - Z @ beta
    S = (Z * e[:, None]).T @ (Z * e[:, None])
    for L in range(1, lags + 1):
        G = (Z[L:] * e[L:, None]).T @ (Z[:-L] * e[:-L, None])
        S += (1 - L / (lags + 1)) * (G + G.T)
    inv = np.linalg.inv(Z.T @ Z)
    se = np.sqrt(np.diag(inv @ S @ inv))
    return pd.DataFrame({"coef": beta, "t_nw": beta / se}, index=["const", *X.columns])


def main():
    period = sys.argv[1]
    if period not in ("dev", "val"):
        raise SystemExit("dev or val only")
    start, end = resolve(period, None, None)
    _, options, params, prices, _, universe = load(rp.CONFIG)
    ctx = {"options": options, "params": params, "prices": prices, "universe": universe,
           "scores": MonthlyScores(), "bundle": DataBundle.load(prices=prices)}
    real_filter = sv.filter_candidates
    log = {}

    def logging_filter(as_of, candidates, data):
        kept = real_filter(as_of, candidates, data)
        log[pd.Timestamp(as_of)] = {"dropped": sorted({c.symbol for c in candidates} - {c.symbol for c in kept}),
                                    "gate": sv.rates_rising(as_of, data)}
        return kept

    rp.run_one(f"attr_{period}_A", start, end, valuation=False, timing="none", stops=False, ctx=ctx)
    sv._VALUE_CACHE.clear()
    sv.filter_candidates = logging_filter
    try:
        rp.run_one(f"attr_{period}_B", start, end, valuation=True, timing="none", stops=False, ctx=ctx)
    finally:
        sv.filter_candidates = real_filter

    sessions = prices.sessions[(prices.sessions >= pd.Timestamp(start)) & (prices.sessions <= pd.Timestamp(end))]
    eq = {k: pd.read_csv(Path("output") / f"attr_{period}_{k}" / "equity.csv", index_col=0,
                         parse_dates=True)["equity"].reindex(sessions) for k in "AB"}
    tr = {k: pd.read_csv(Path("output") / f"attr_{period}_{k}" / "trades.csv") for k in "AB"}
    q = {k: holdings(tr[k], sessions) for k in "AB"}
    close = prices.close.reindex(index=sessions)
    weeks = pd.Series(sessions, index=sessions).groupby([sessions.isocalendar().year.values,
                                                         sessions.isocalendar().week.values]).transform("first")
    rebal_days = sorted(set(weeks))
    d, wa, wb = daily_split(q["A"], q["B"], close, eq["A"], eq["B"], rebal_days)

    # gate per session: the gate B saw at that week's rebalance
    gate_by_reb = {sessions[sessions.searchsorted(a, side="right")]: v["gate"] for a, v in log.items()
                   if sessions.searchsorted(a, side="right") < len(sessions)}
    d["week"] = weeks.reindex(d.index)
    d["gate"] = d["week"].map(gate_by_reb).fillna(False).astype(bool)

    # Q1 / Q2 split
    worst = d["r_A"] <= d["r_A"].quantile(0.10)
    parts = {"all": d.index == d.index, "gate_on": d["gate"], "gate_off": ~d["gate"],
             "A_worst10pct": worst, "A_down_days": d["r_A"] < 0}
    rows = []
    for name, m in parts.items():
        x = d[m]
        rows.append({"days": name, "n": int(len(x)),
                     "active_sum_pct": round(x["active"].sum() * 100, 2),
                     "OUT_pct": round(x["OUT"].sum() * 100, 2), "IN_pct": round(x["IN"].sum() * 100, 2),
                     "COMMON_pct": round(x["COMMON"].sum() * 100, 2),
                     "rebalance_day_pct": round(x.loc[x["rebalance_day"], "active"].sum() * 100, 2),
                     "max_abs_check": float(x["check"].abs().max())})
    split = pd.DataFrame(rows)
    dd = lambda r: np.sqrt((np.minimum(r, 0) ** 2).mean() * 252) * 100
    split.attrs["downside"] = (dd(d["r_A"]), dd(d["r_B"]))

    # Q3 exposures
    rates = pd.read_parquet("data/macro/DGS10.parquet")
    rates = rates.set_index(pd.to_datetime(rates["date"]))["value"].dropna()
    x = pd.DataFrame({"SPY": prices.close["SPY"].reindex(sessions).pct_change(),
                      "dDGS10": rates.reindex(sessions).ffill().diff()}).reindex(d.index)
    exp_rows = []
    for name, m in (("all", d.index == d.index), ("gate_on", d["gate"].to_numpy()), ("gate_off", ~d["gate"].to_numpy())):
        ok = m & x.notna().all(axis=1).to_numpy() & d["active"].notna().to_numpy()
        res = nw_ols(d.loc[ok, "active"] * 1e4, x[ok] * pd.Series({"SPY": 1e2, "dDGS10": 1e2}))   # bp of active per 1% SPY move, per 1 bp yield change
        for k, row in res.iterrows():
            exp_rows.append({"days": name, "n": int(ok.sum()), "term": k,
                             "coef": round(row["coef"], 4), "t_nw": round(row["t_nw"], 2)})
    exposure = pd.DataFrame(exp_rows)

    # Q4 dropped vs entered names, per rebalance with drops
    logc = np.log(prices.close)
    spy_r = logc["SPY"].diff()
    nxt = {rebal_days[i]: (rebal_days[i + 1] if i + 1 < len(rebal_days) else sessions[-1])
           for i in range(len(rebal_days))}
    drop_rows = []
    for a, v in sorted(log.items()):
        if not v["dropped"]:
            continue
        i = sessions.searchsorted(a, side="right")
        if i >= len(sessions):
            continue
        day = sessions[i]
        held_a = set(q["A"].columns[q["A"].loc[day] > 0])
        held_b = set(q["B"].columns[q["B"].loc[day] > 0])
        entered = sorted(held_b - held_a)
        end_day = sessions[max(sessions.searchsorted(nxt[day]) - 1, i)]
        hist = logc.loc[:a].diff()

        def feats(names):
            if not names:
                return {}
            r = hist[names].tail(252)
            vol = r.tail(63).std() * np.sqrt(252)
            beta = r.apply(lambda c: c.cov(spy_r.loc[r.index]) / spy_r.loc[r.index].var())
            fwd = close.loc[end_day, names] / close.loc[day, names] - 1
            return {"vol63": vol.mean(), "beta252": beta.mean(), "fwd_week": fwd.mean(),
                    "fwd_week_neg": np.minimum(fwd, 0).mean()}
        fd, fe = feats(v["dropped"]), feats(entered)
        drop_rows.append({"rebalance_day": day.date(), "n_dropped": len(v["dropped"]), "n_entered": len(entered),
                          **{f"dropped_{k}": val for k, val in fd.items()},
                          **{f"entered_{k}": val for k, val in fe.items()}})
    drops = pd.DataFrame(drop_rows)
    pair = []
    for k in ("vol63", "beta252", "fwd_week", "fwd_week_neg"):
        both = drops[[f"dropped_{k}", f"entered_{k}"]].dropna()
        diff = both[f"dropped_{k}"] - both[f"entered_{k}"]
        pair.append({"feature": k, "weeks": len(both), "dropped_mean": round(both.iloc[:, 0].mean(), 4),
                     "entered_mean": round(both.iloc[:, 1].mean(), 4), "diff_mean": round(diff.mean(), 4),
                     "t": round(diff.mean() / (diff.std() / np.sqrt(len(diff))), 2) if len(diff) > 1 else np.nan,
                     "share_dropped_worse": round(float((diff < 0).mean()), 3) if k.startswith("fwd") else np.nan})
    pair = pd.DataFrame(pair)

    # Q5 concentration (weekly sums of active return)
    wk = d.groupby("week")["active"].sum()
    s = wk.sort_values()
    conc = pd.DataFrame([{"total_pct": round(wk.sum() * 100, 2), "best5_pct": round(s.tail(5).sum() * 100, 2),
                          "worst5_pct": round(s.head(5).sum() * 100, 2),
                          "best5_weeks": ", ".join(str(x.date()) for x in s.tail(5).index[::-1])}])
    yearly = wk.groupby(pd.DatetimeIndex(wk.index).year).sum().mul(100).round(2)

    split.to_csv(OUT_DIR / f"attribution_{period}_split.csv", index=False)
    exposure.to_csv(OUT_DIR / f"attribution_{period}_exposure.csv", index=False)
    drops.to_csv(OUT_DIR / f"attribution_{period}_drops.csv", index=False)
    pair.to_csv(OUT_DIR / f"attribution_{period}_drops_summary.csv", index=False)
    pd.concat([conc, pd.DataFrame([yearly.to_dict()]).add_prefix("year_")], axis=1).to_csv(
        OUT_DIR / f"attribution_{period}_weeks.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("downside dev A / B:", [round(v, 2) for v in split.attrs["downside"]])
        print(split.to_string(index=False)); print()
        print(exposure.to_string(index=False)); print()
        print(pair.to_string(index=False)); print()
        print(conc.to_string(index=False)); print(yearly.to_string())


if __name__ == "__main__":
    main()
