"""Dev-only ranking diagnostics before any new change (pre-registered). No backtest.

Reads the course-evaluator outputs of experiments/eval_method.py (monthly, top 20 growth_tech names):
output/experiments/method_eval_{dcf,ev,peer_pe}_dev.csv and output/valuation_eval_dev.csv (value()). Rank IC = Spearman correlation, per
month, of a signal with the next 63 / 126 / 252-session return; mean over months, Newey-West t
(lag = horizon in months).

Signals compared
  raw        mispricing = fair / price - 1 of value() (the submitted signal)
  std        log(fair / price) / log(high / low): mispricing in units of the value() band width
  pw         precision-weighted fair value: exp(sum_m w_m log fair_m / sum_m w_m), w_m = 1 / log(high_m / low_m)^2
  pw_std     pw's log mispricing over its own band width (pooled weights, same w_m)
  dcf / ev / peer_pe   each method alone (on the names it values)

    .venv/bin/python experiments/ic_diagnostics.py
Writes output/experiments/ic_diagnostics_dev.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

D = Path("output") / "experiments"
HORIZONS = (63, 126, 252)
MIN_NAMES = 5


def nw_t(x: pd.Series, lag: int) -> float:
    x = x.dropna().to_numpy()
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else np.nan


def ic_rows(df: pd.DataFrame, signal: str, name: str) -> list[dict]:
    rows = []
    for h in HORIZONS:
        d = df.dropna(subset=[signal, f"ret_{h}"])
        ic = d.groupby("as_of").apply(
            lambda g: g[signal].corr(g[f"ret_{h}"], method="spearman") if len(g) >= MIN_NAMES else np.nan).dropna()
        rows.append({"signal": name, "horizon": h, "months": len(ic), "names_per_month": round(d.groupby("as_of").size().mean(), 1),
                     "mean_ic": round(ic.mean(), 3), "t_nw": round(nw_t(ic, max(1, h // 21)), 2),
                     "share_positive": round((ic > 0).mean(), 2)})
    return rows


def main():
    rets = [f"ret_{h}" for h in HORIZONS]
    value = pd.read_csv(Path("output") / "valuation_eval_dev.csv")
    value["std"] = np.log(value["fair_value"] / value["price"]) / np.log(value["high"] / value["low"]).replace(0, np.nan)

    parts = []
    for m in ("dcf", "ev", "peer_pe"):
        x = pd.read_csv(D / f"method_eval_{m}_dev.csv")
        x = x[(x["fair_value"] > 0) & (x["low"] > 0) & (x["high"] > x["low"])]
        parts.append(x.assign(method=m))
    methods = pd.concat(parts)
    methods["logfair"] = np.log(methods["fair_value"])
    methods["w"] = 1 / np.log(methods["high"] / methods["low"]) ** 2
    pw = methods.groupby(["as_of", "ticker"]).apply(lambda g: pd.Series({
        "pw_logfair": (g["w"] * g["logfair"]).sum() / g["w"].sum(),
        "pw_width": 1 / np.sqrt(g["w"].sum()), "price": g["price"].iloc[0],
        **{r: g[r].iloc[0] for r in rets}})).reset_index()
    pw["pw"] = np.exp(pw["pw_logfair"]) / pw["price"] - 1
    pw["pw_std"] = (pw["pw_logfair"] - np.log(pw["price"])) / pw["pw_width"]

    rows = ic_rows(value, "mispricing", "raw") + ic_rows(value, "std", "std")
    rows += ic_rows(pw, "pw", "pw") + ic_rows(pw, "pw_std", "pw_std")
    for m, x in methods.groupby("method"):
        rows += ic_rows(x, "mispricing", m)
    table = pd.DataFrame(rows)
    table.to_csv(D / "ic_diagnostics_dev.csv", index=False)
    print(table.pivot(index="signal", columns="horizon", values=["mean_ic", "t_nw"]).to_string())


if __name__ == "__main__":
    main()
