"""Dev-only diagnostics of two valuation-side ideas (registered before running). No backtest.

Motivation (seen on dev, so any rule built from it must still pass val once): the DCF has the most
negative rank IC, yet leaving it out hurts the filter most. Hypothesis H1: what the DCF flags as most
overvalued are the longest-duration names, and the filter works by avoiding duration while rates
rise (Dechow, Sloan & Soliman 2004), not by finding mispricing.

Signals, on the course evaluator's sample (monthly, top 20 growth_tech names, dev):
  dur        DCF-implied Macaulay duration of enterprise value: sum_t t PV(FCF_t) plus the terminal
             value's PV times (n + (1 + wacc) / (wacc - g)), over EV. Base-case DCF inputs.
  tv_share   PV(terminal value) / EV
  mis_sector value()'s mispricing minus the median mispricing of the same GICS sector that month
             (H2: raw mispricing mostly compares sectors; Asness, Porter & Stevens 2000)
Reported: rank IC with the next 63 / 126 / 252-session return, over all months and split by the
rates gate (DGS10 above its level 182 days earlier); the monthly rank correlation of dur with raw
mispricing (H1 predicts negative: long duration = looks overvalued).
Expected signs if H1 holds: IC(dur) < 0 when the gate is on.\nFollow-up after the first run: neg_beta (= -beta) and dur_resid (rank of dur net of rank of beta).

    PYTHONHASHSEED=0 .venv/bin/python experiments/duration_diagnostics.py
Writes output/experiments/duration_diagnostics_dev.csv (IC table) and duration_signals_dev.csv (panel).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from ic_diagnostics import HORIZONS, MIN_NAMES, nw_t
from shared.data_view import DataBundle, DataView
from shared.guard import student_call
from valuation import student_valuation as sv
from valuation.finrobot import DCFInputs, calculate_dcf

D = Path("output") / "experiments"


def dcf_duration(inputs: dict):
    try:
        res = calculate_dcf(DCFInputs(**inputs))
    except Exception:
        return np.nan, np.nan
    r, g, n = res.wacc, inputs["terminal_growth_rate"], res.projection_years
    pv = [f / (1 + r) ** (i + 1) for i, f in enumerate(res.projected_fcf)]
    ev = res.enterprise_value
    if not (np.isfinite(ev) and ev > 0):
        return np.nan, np.nan
    dur = (sum((i + 1) * p for i, p in enumerate(pv)) + res.pv_terminal * (n + (1 + r) / (r - g))) / ev
    return float(dur), float(res.pv_terminal / ev)


def sectors(as_of, tickers, view):
    f = sv.known_filings(view.fundamentals(tickers), as_of).sort_values(["ticker", "datadate"])
    return f.groupby("ticker")["gsector"].last().astype(str).str.strip()


def gate_on(rates, as_of):
    past, now = rates.loc[: as_of - pd.Timedelta(days=sv.RATE_LOOKBACK_DAYS)], rates.loc[:as_of]
    return bool(len(past) and now.iloc[-1] > past.iloc[-1])


def main():
    panel = pd.read_csv(Path("output") / "valuation_eval_dev.csv", parse_dates=["as_of"])
    bundle = DataBundle.load()
    rates = pd.read_parquet("data/macro/DGS10.parquet")
    rates = rates.set_index(pd.to_datetime(rates["date"]))["value"].dropna()
    parts = []
    for as_of, g in panel.groupby("as_of"):
        tickers = list(g["ticker"])
        view = DataView(bundle, as_of.date())
        with student_call():
            table = sv.dcf_inputs_table(as_of, tickers, view)
            sec = sectors(as_of, tickers, view)
        fields = [c for c in table.columns if c not in ("ticker", "reason")]
        dur = {r["ticker"]: dcf_duration({k: r[k] for k in fields}) if not r["reason"] else (np.nan, np.nan)
               for r in table.to_dict("records")}
        beta = {r["ticker"]: r.get("beta", np.nan) for r in table.to_dict("records")}
        g = g.assign(dur=g["ticker"].map(lambda t: dur.get(t, (np.nan, np.nan))[0]),
                     tv_share=g["ticker"].map(lambda t: dur.get(t, (np.nan, np.nan))[1]),
                     sector=g["ticker"].map(sec), gate=gate_on(rates, as_of),
                     beta=g["ticker"].map(beta))
        g["mis_sector"] = g["mispricing"] - g.groupby("sector")["mispricing"].transform("median")
        parts.append(g)
    panel = pd.concat(parts)
    # follow-up added after the first run: dur rises as WACC falls, so check it against beta
    ok = panel.dropna(subset=["dur", "beta"])
    panel["dur_resid"] = ok.groupby("as_of", group_keys=False).apply(
        lambda x: x["dur"].rank() - np.polyval(np.polyfit(x["beta"].rank(), x["dur"].rank(), 1), x["beta"].rank())
        if len(x) >= MIN_NAMES else x["dur"] * np.nan)
    panel["neg_beta"] = -panel["beta"]
    panel.to_csv(D / "duration_signals_dev.csv", index=False)

    rows = []
    for sig in ("mispricing", "mis_sector", "dur", "tv_share", "neg_beta", "dur_resid"):
        for h in HORIZONS:
            ic = panel.dropna(subset=[sig, f"ret_{h}"]).groupby("as_of").apply(
                lambda x: x[sig].corr(x[f"ret_{h}"], method="spearman") if len(x) >= MIN_NAMES else np.nan).dropna()
            gate = panel.groupby("as_of")["gate"].first().reindex(ic.index).astype(bool)
            for part, s in (("all", ic), ("gate_on", ic[gate]), ("gate_off", ic[~gate])):
                rows.append({"signal": sig, "horizon": h, "months": part, "n": len(s),
                             "mean_ic": round(s.mean(), 3), "t_nw": round(nw_t(s, max(1, h // 21)), 2)})
    link = panel.dropna(subset=["dur", "mispricing"]).groupby("as_of").apply(
        lambda x: x["dur"].corr(x["mispricing"], method="spearman") if len(x) >= MIN_NAMES else np.nan).dropna()
    rows.append({"signal": "corr(dur, mispricing)", "horizon": 0, "months": "all", "n": len(link),
                 "mean_ic": round(link.mean(), 3), "t_nw": round(nw_t(link, 1), 2)})
    lb = panel.dropna(subset=["dur", "beta"]).groupby("as_of").apply(
        lambda x: x["dur"].corr(x["beta"], method="spearman") if len(x) >= MIN_NAMES else np.nan).dropna()
    rows.append({"signal": "corr(dur, beta)", "horizon": 0, "months": "all", "n": len(lb),
                 "mean_ic": round(lb.mean(), 3), "t_nw": round(nw_t(lb, 1), 2)})
    out = pd.DataFrame(rows)
    out.to_csv(D / "duration_diagnostics_dev.csv", index=False)
    print("coverage dur", round(panel["dur"].notna().mean(), 2), "sector", round(panel["sector"].notna().mean(), 2))
    print(out.pivot_table(index=["signal", "months"], columns="horizon", values=["mean_ic", "t_nw"]).to_string())


if __name__ == "__main__":
    main()
