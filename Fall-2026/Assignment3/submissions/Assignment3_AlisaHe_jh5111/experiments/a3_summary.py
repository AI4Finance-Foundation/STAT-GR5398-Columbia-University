"""One baseline / cost table for Assignment 3, dev and val, from runs already on disk. No new runs.

Every number is recomputed the same way from each run's output/<run>/equity.csv (and stats.json for
turnover); SPY / QQQ from the price store over the same sessions.
Roles (A3 baseline spectrum):
  general      A (selection only), SPY, QQQ buy and hold
  naive        same rule fed by the course's trailing-P/E valuation  (baseline_filter.py)
  oracle       O_match / W_match: best / worst names to drop with B's gate and budget  (oracle.py matched)
  system       course engine timing without (C) and with (D) the filter  (engine_ablation.py)
  proposed     B (worst_k_rates)
  control      V_cov (volatility), H_cov (beta), R_cov median of 200 random seeds  (vol/beta/rand_control.py)
Costs: output/experiments/cost_sensitivity_<period>.csv (A and B at 6 / 12 / 20 bp).

    .venv/bin/python experiments/a3_summary.py
Writes output/experiments/a3_summary.csv and a3_costs.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from shared.data_view import DataBundle
from shared.periods import resolve

OUT = Path("output")
RUNS = [("general", "A", "{p}_A_selection"), ("naive", "trailing P/E filter", "basefilter_{p}_trailing_pe"),
        ("oracle", "O_match", "oracle_{p}_O_match"), ("oracle", "W_match", "oracle_{p}_W_match"),
        ("system", "C engine timing", "engine_{p}_C_timing_engine"),
        ("system", "D engine timing + filter", "engine_{p}_D_both_engine"),
        ("proposed", "B", "{p}_B_valuation"),
        ("control", "V_cov (volatility)", "volctl_{p}_V_cov"), ("control", "H_cov (beta)", "betactl_{p}_H_cov")]


def stats(eq: pd.Series) -> dict:
    eq = eq.dropna()
    r = eq.pct_change().dropna()
    return {"total_return_pct": round((eq.iloc[-1] / eq.iloc[0] - 1) * 100, 2),
            "sharpe": round(float(r.mean() / r.std() * np.sqrt(252)), 3),
            "max_drawdown_pct": round(float((eq / eq.cummax() - 1).min() * 100), 2),
            "downside_dev_pct": round(float(np.sqrt((np.minimum(r, 0) ** 2).mean() * 252) * 100), 2)}


def main():
    close = DataBundle.load().prices.close
    rows = []
    for p in ("dev", "val"):
        start, end = resolve(p, None, None)
        for role, label, d in RUNS:
            run = OUT / d.format(p=p)
            eq = pd.read_csv(run / "equity.csv", index_col=0, parse_dates=True)["equity"]
            turnover = json.loads((run / "stats.json").read_text()).get("turnover_per_year")
            rows.append({"period": p, "role": role, "strategy": label, **stats(eq), "turnover_per_year": turnover})
        sessions = eq.index
        for b in ("SPY", "QQQ"):
            rows.append({"period": p, "role": "general", "strategy": f"{b} buy and hold",
                         **stats(close[b].reindex(sessions)), "turnover_per_year": 0.0})
        rnd = pd.read_csv(OUT / "experiments" / f"rand_control_{p}_runs.csv")
        rnd = rnd[rnd["run"].str.startswith("R_cov")]
        rows.append({"period": p, "role": "control", "strategy": "R_cov random (median of 200)",
                     **{c: round(float(rnd[c].median()), 3) for c in
                        ("total_return_pct", "sharpe", "max_drawdown_pct", "downside_dev_pct", "turnover_per_year")}})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "experiments" / "a3_summary.csv", index=False)

    costs = pd.concat([pd.read_csv(OUT / "experiments" / f"cost_sensitivity_{p}.csv").assign(period=p)
                       for p in ("dev", "val")])
    wide = costs.pivot_table(index=["period", "cost_bps"], columns="run", values=["sharpe", "total_return_pct"])
    wide.columns = [f"{m}_{r}" for m, r in wide.columns]
    wide["sharpe_B_minus_A"] = (wide["sharpe_B"] - wide["sharpe_A"]).round(3)
    wide["return_B_minus_A_pp"] = (wide["total_return_pct_B"] - wide["total_return_pct_A"]).round(2)
    wide.reset_index().to_csv(OUT / "experiments" / "a3_costs.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False)); print(); print(wide.to_string())


if __name__ == "__main__":
    main()
