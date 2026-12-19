"""Corrected rank-IC diagnostics, dev only. No new signal, no backtest.

Two fixes to experiments/ic_diagnostics.py and duration_diagnostics.py, applied to their saved panels:
  1. Purged labels: a forward return whose end session (as_of + h sessions) falls after the end of
     dev (2021-12-31) is dropped, so no label uses prices from val or later.
  2. Calendar-aware Newey-West: the IC series is put on the full monthly grid of the panel; months that
     are missing (too few names) or outside a subset (gate on / off) count as zero after demeaning,
     so lag k always means k calendar months. For a gap-free series this equals the old formula.
Reported next to the old numbers (old labels, old NW after dropna).

    PYTHONHASHSEED=0 .venv/bin/python experiments/ic_purged.py
Writes output/experiments/ic_purged_dev.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from ic_diagnostics import HORIZONS, MIN_NAMES, nw_t
from shared.data_view import DataBundle
from shared.periods import resolve

D = Path("output") / "experiments"


def nw_t_calendar(ic: pd.Series, lag: int, grid: pd.DatetimeIndex) -> float:
    """t of the mean of `ic` (indexed by month) with Bartlett HAC on the full monthly `grid`."""
    ic = ic.dropna()
    n = len(ic)
    if n < 3:
        return np.nan
    mu = ic.mean()
    u = (ic - mu).reindex(grid).fillna(0.0).to_numpy()
    s = u @ u
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k])
    return float(mu / np.sqrt(s / n ** 2)) if s > 0 else np.nan


def purge(df: pd.DataFrame, sessions: pd.DatetimeIndex, end: pd.Timestamp) -> pd.DataFrame:
    df = df.copy()
    pos = sessions.searchsorted(pd.to_datetime(df["as_of"]))
    for h in HORIZONS:
        stop = pos + h
        late = (stop >= len(sessions)) | (sessions[np.minimum(stop, len(sessions) - 1)] > end)
        df.loc[late, f"ret_{h}"] = np.nan
    return df


def monthly_ic(df, signal, h):
    d = df.dropna(subset=[signal, f"ret_{h}"])
    return d.groupby("as_of").apply(
        lambda g: g[signal].corr(g[f"ret_{h}"], method="spearman") if len(g) >= MIN_NAMES else np.nan).dropna()


def main():
    _, end = resolve("dev", None, None)
    end = pd.Timestamp(end)
    sessions = DataBundle.load().prices.sessions

    value = pd.read_csv(Path("output") / "valuation_eval_dev.csv", parse_dates=["as_of"])
    value["std"] = np.log(value["fair_value"] / value["price"]) / np.log(value["high"] / value["low"]).replace(0, np.nan)
    panels = {("value", s): (value, s) for s in ("mispricing", "std")}
    for m in ("dcf", "ev", "peer_pe"):
        x = pd.read_csv(D / f"method_eval_{m}_dev.csv", parse_dates=["as_of"])
        panels[(m, "mispricing")] = (x, "mispricing")
    dur = pd.read_csv(D / "duration_signals_dev.csv", parse_dates=["as_of"])
    for s in ("dur", "neg_beta", "dur_resid", "mis_sector"):
        panels[("duration_panel", s)] = (dur, s)
    gate = dur.groupby("as_of")["gate"].first().astype(bool)

    rows = []
    for (source, sig), (df, col) in panels.items():
        grid = pd.DatetimeIndex(sorted(df["as_of"].unique()))
        clean = purge(df, sessions, end)
        for h in HORIZONS:
            lag = max(1, h // 21)
            old, new = monthly_ic(df, col, h), monthly_ic(clean, col, h)
            subsets = {"all": (old, new)}
            if source in ("value", "duration_panel"):
                for name, flag in (("gate_on", True), ("gate_off", False)):
                    pick = lambda ic: ic[gate.reindex(ic.index).fillna(not flag).astype(bool) == flag]
                    subsets[name] = (pick(old), pick(new))
            for name, (o, n) in subsets.items():
                rows.append({"source": source, "signal": sig, "horizon": h, "months": name,
                             "n_old": len(o), "ic_old": round(o.mean(), 3), "t_old": round(nw_t(o, lag), 2),
                             "n_new": len(n), "ic_new": round(n.mean(), 3),
                             "t_new": round(nw_t_calendar(n, lag, grid), 2)})
    out = pd.DataFrame(rows)
    out.to_csv(D / "ic_purged_dev.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
