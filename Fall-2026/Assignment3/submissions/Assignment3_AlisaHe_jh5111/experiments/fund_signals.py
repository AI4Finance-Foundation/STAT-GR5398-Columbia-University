"""Stage 1 of experiments/configs/fund_signals_registration.txt: dev IC screen of BG and G6. No rule.

    PYTHONHASHSEED=0 .venv/bin/python experiments/fund_signals.py panel   one B run on dev, records the
                                                                         top 15 valued each rebalance
    PYTHONHASHSEED=0 .venv/bin/python experiments/fund_signals.py ic      signals, labels, IC table

Implementation details not spelled out in the registration (fixed before computing anything):
  - G6 variance components need at least 8 of the last 16 quarters; a name missing any of the six
    components gets no G6 (it is not scored on fewer items).
  - capex enters as its absolute value (the database stores it with either sign).
  - Each month's BG coefficients and G6 medians come from the first recorded as_of in that month.
Writes output/experiments/fund_signals_panel_dev.csv, fund_signals_values_dev.csv, fund_signals_ic_dev.csv,
  fund_signals_coverage_dev.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

D = Path("output") / "experiments"
PANEL = D / "fund_signals_panel_dev.csv"
FLOW = ["EPS", "revenue_per_share", "ocf_per_share", "fcf_per_share", "capex_per_share", "DPS"]
STOCK = ["BPS", "tangible_bvps", "cash_per_share", "interest_debt_per_share"]
MAX_AGE, MIN_VAR_Q, MIN_NAMES = 183, 8, 8
HORIZONS = {5: 2, 21: 5}   # h -> Newey-West lag


# ---------------------------------------------------------------- panel
def record_panel():
    import run_portfolio as rp
    from selection import MonthlyScores
    from selection.config import load
    from shared.data_view import DataBundle
    from shared.periods import resolve
    from valuation import student_valuation as sv

    start, end = resolve("dev", None, None)
    _, options, params, prices, _, universe = load(rp.CONFIG)
    ctx = {"options": options, "params": params, "prices": prices, "universe": universe,
           "scores": MonthlyScores(), "bundle": DataBundle.load(prices=prices)}
    real, rows = sv._monthly_values, []

    def recorder(as_of, tickers, data):
        m = real(as_of, tickers, data)
        gate = sv.rates_rising(as_of, data)
        for i, t in enumerate(tickers):
            rows.append({"as_of": pd.Timestamp(as_of), "rank": i + 1, "ticker": t, "gate": gate,
                         "mispricing": m["mispricing"].get(t, np.nan)})
        return m

    sv._VALUE_CACHE.clear()
    sv._monthly_values = recorder
    try:
        s = rp.run_one("fundsig_dev_B_record", start, end, valuation=True, timing="none", stops=False, ctx=ctx)
    finally:
        sv._monthly_values = real
    print("recording run: sharpe", s.get("sharpe"), "total", s.get("total_return_pct"))
    pd.DataFrame(rows).to_csv(PANEL, index=False)


# ---------------------------------------------------------------- signals
def features(view, sv):
    """Per-ticker items for BG and G6 on view.as_of, over all index members with usable filings."""
    members = sorted(view.members())
    f = view.fundamentals(members)
    closes = view.close(members, lookback=252 * 6)
    last = view.last_close(members)
    rows = []
    for t, g in f.groupby("ticker"):
        g = sv.known_filings(g)
        if g.empty:
            continue
        g = g.assign(datadate=pd.to_datetime(g["datadate"])).sort_values("datadate")
        g = g.drop_duplicates("datadate", keep="last")
        p = last.get(t)
        if p is None or not (np.isfinite(p) and p > 0):
            continue
        if (view.as_of - g["datadate"].iloc[-1]).days > MAX_AGE or not sv.contiguous_quarters(g["datadate"], 4):
            continue
        if not sv.basis_ok(g.iloc[-1], p) or not sv.basis_stable(g, closes[t] if t in closes else None):
            continue
        n = lambda c: pd.to_numeric(g[c], errors="coerce")
        r = {"ticker": t, "gsector": g["gsector"].iloc[-1], "price": p}
        for c in FLOW:
            r[c] = n(c).iloc[-4:].sum(min_count=4)
        r["capex_per_share"] = abs(r["capex_per_share"])
        for c in STOCK:
            r[c] = n(c).iloc[-1]
        roa_q = n("net_income_ratio") * n("asset_turnover")
        cfoa_q = n("ocf_to_sales") * n("asset_turnover")
        capa_q = (n("capex_per_share").abs() / n("revenue_per_share").where(n("revenue_per_share") > 0)) * n("asset_turnover")
        growth = n("revenue_per_share") / n("revenue_per_share").shift(4).where(n("revenue_per_share").shift(4) > 0) - 1
        r["roa"] = roa_q.iloc[-4:].sum(min_count=4)
        r["cfoa"] = cfoa_q.iloc[-4:].sum(min_count=4)
        r["capa"] = capa_q.iloc[-4:].sum(min_count=4)
        r["cfo_gt_ni"] = float(r["ocf_per_share"] > r["EPS"]) if np.isfinite(r["ocf_per_share"]) and np.isfinite(r["EPS"]) else np.nan
        v = roa_q.iloc[-16:].dropna()
        r["var_roa"] = v.var() if len(v) >= MIN_VAR_Q else np.nan
        v = growth.iloc[-16:].dropna()
        r["var_growth"] = v.var() if len(v) >= MIN_VAR_Q else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("ticker")


def bg_fair(x: pd.DataFrame) -> pd.Series:
    cols = FLOW + STOCK
    d = x.dropna(subset=cols + ["price"])
    X = d[cols].apply(lambda c: c.clip(c.quantile(0.01), c.quantile(0.99)))
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    coef, *_ = np.linalg.lstsq(A, d["price"].to_numpy(), rcond=None)
    return pd.Series(A @ coef, index=d.index), len(d)


def g6(x: pd.DataFrame) -> pd.Series:
    comps = ["roa", "cfoa", "cfo_gt_ni", "var_roa", "var_growth", "capa"]
    med = x.groupby("gsector")[["roa", "cfoa", "var_roa", "var_growth", "capa"]].transform("median")
    s = pd.DataFrame({"roa": x["roa"] > med["roa"], "cfoa": x["cfoa"] > med["cfoa"],
                      "cfo_gt_ni": x["cfo_gt_ni"] == 1, "var_roa": x["var_roa"] < med["var_roa"],
                      "var_growth": x["var_growth"] < med["var_growth"], "capa": x["capa"] > med["capa"]}).astype(float)
    complete = x[comps].notna().all(axis=1)
    return s.sum(axis=1).where(complete)


def run_ic():
    from beta_control import trailing_beta
    from ic_purged import nw_t_calendar
    from shared.data_view import DataBundle, DataView
    from shared.periods import resolve
    from valuation import student_valuation as sv

    _, end = resolve("dev", None, None)
    end = pd.Timestamp(end)
    bundle = DataBundle.load()
    sessions, opens = bundle.prices.sessions, bundle.prices.open
    panel = pd.read_csv(PANEL, parse_dates=["as_of"])
    weeks = pd.DatetimeIndex(sorted(panel["as_of"].unique()))

    monthly, coverage = {}, []
    for ym, grp in pd.Series(weeks, index=weeks).groupby([weeks.year, weeks.month]):
        first = grp.iloc[0]
        x = features(DataView(bundle, first), sv)
        fair, n_reg = bg_fair(x)
        monthly[ym] = pd.DataFrame({"fair": fair, "G6": g6(x), "roa": x["roa"]})
        coverage.append({"month": f"{ym[0]}-{ym[1]:02d}", "members_with_items": len(x), "bg_regression_n": n_reg})
        print("month", ym, len(x), n_reg, flush=True)

    rows = []
    for as_of, g in panel.groupby("as_of"):
        view = DataView(bundle, as_of)
        mv = monthly[(as_of.year, as_of.month)]
        price = view.last_close(list(g["ticker"]))
        beta = trailing_beta(list(g["ticker"]), view)
        pos = sessions.searchsorted(as_of, side="right")          # rebalance day = next session
        for _, r in g.iterrows():
            t = r["ticker"]
            out = {**r.to_dict(), "beta": beta.get(t, np.nan)}
            fair = mv["fair"].get(t, np.nan)
            out["BG"] = fair / price[t] - 1 if t in price and np.isfinite(fair) else np.nan
            out["G6"] = mv["G6"].get(t, np.nan)
            out["roa"] = mv["roa"].get(t, np.nan)
            for h in HORIZONS:
                ok = pos + h < len(sessions) and sessions[pos + h] <= end
                o0 = opens[t].get(sessions[pos], np.nan) if pos < len(sessions) and t in opens else np.nan
                o1 = opens[t].get(sessions[pos + h], np.nan) if ok and t in opens else np.nan
                out[f"ret_{h}"] = o1 / o0 - 1 if ok else np.nan
            rows.append(out)
    df = pd.DataFrame(rows)
    df.to_csv(D / "fund_signals_values_dev.csv", index=False)

    def weekly_ic(d, sig, h, resid=False):
        def one(w):
            w = w.dropna(subset=[sig, f"ret_{h}"] + (["beta"] if resid else []))
            if len(w) < MIN_NAMES:
                return np.nan
            s = w[sig].rank()
            if resid:
                b = w["beta"].rank()
                s = s - np.polyval(np.polyfit(b, s, 1), b)
            return s.corr(w[f"ret_{h}"], method="spearman")
        return d.groupby("as_of").apply(one).dropna()

    res = []
    subsets = {"top15_all": df, "top10_all": df[df["rank"] <= 10],
               "top15_gate_on": df[df["gate"].astype(bool)]}
    for sig in ("BG", "G6", "mispricing"):
        for name, d in subsets.items():
            row = {"signal": sig, "subset": name, "weeks": d["as_of"].nunique(),
                   "names_with_signal_per_week": round(d.dropna(subset=[sig]).groupby("as_of").size().mean(), 1)}
            for other in ("beta", "mispricing"):
                if other != sig:
                    c = d.dropna(subset=[sig, other]).groupby("as_of").apply(
                        lambda w: w[sig].corr(w[other], method="spearman") if len(w) >= MIN_NAMES else np.nan).dropna()
                    row[f"corr_{other}"] = round(c.mean(), 3)
            for h, lag in HORIZONS.items():
                ic = weekly_ic(d, sig, h)
                row[f"ic{h}"], row[f"t{h}"] = round(ic.mean(), 4), round(nw_t_calendar(ic, lag, weeks), 2)
                row[f"ic{h}_weeks"] = len(ic)
            ic = weekly_ic(d, sig, 5, resid=True)
            row["ic5_beta_resid"], row["t5_beta_resid"] = round(ic.mean(), 4), round(nw_t_calendar(ic, 2, weeks), 2)
            res.append(row)
    out = pd.DataFrame(res)
    out["passes_registered_bar"] = out.apply(
        lambda r: bool(r["subset"] == "top15_all" and r["signal"] != "mispricing" and r["ic5"] > 0 and r["t5"] > 2
                       and r["ic21"] > 0 and r["ic5_beta_resid"] > 0), axis=1)
    out.to_csv(D / "fund_signals_ic_dev.csv", index=False)
    pd.DataFrame(coverage).to_csv(D / "fund_signals_coverage_dev.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.to_string(index=False))


if __name__ == "__main__":
    {"panel": record_panel, "ic": run_ic}[sys.argv[1]]()
