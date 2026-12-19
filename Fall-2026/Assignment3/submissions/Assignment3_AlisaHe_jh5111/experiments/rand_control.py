"""Matched random drops, as registered in experiments/configs/rand_control_registration.txt.

    PYTHONHASHSEED=0 .venv/bin/python experiments/rand_control.py dev
    PYTHONHASHSEED=0 .venv/bin/python experiments/rand_control.py val
    PYTHONHASHSEED=0 .venv/bin/python experiments/rand_control.py dev --seeds 2     quick timing check

Runs A, B and R_cov (seeds 0..199): each week drop as many names as B, chosen at random among the
top-10 names B can value. dev / val only.
Writes output/experiments/rand_control_<period>_runs.csv (one row per run) and
rand_control_<period>.csv (summary with B's and V_cov's percentile in the random distribution).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import run_portfolio as rp
from selection import MonthlyScores
from selection.config import load
from shared.data_view import DataBundle
from shared.periods import resolve
from valuation import student_valuation as sv
from vol_control import daily_returns, risk_stats

SEEDS = 200
KEEP = ["total_return_pct", "sharpe", "max_drawdown_pct", "turnover_per_year", "avg_removed_per_week"]
HIGHER_IS_BETTER = {"sharpe": True, "total_return_pct": True, "max_drawdown_pct": True,
                    "downside_dev_pct": False, "turnover_per_year": False}


def random_values(real_values, seed):
    """Stand-in for sv._monthly_values: mark m_t random valued top-10 names as the ones to drop."""
    def values(as_of, tickers, data):
        m = real_values(as_of, tickers, data)
        top = [t for t in list(tickers)[:10] if t in m.index]
        mis = m["mispricing"].reindex(top)
        m_t = min(sv.DROP_WORST_K, int((mis < 0).sum()))
        rng = np.random.default_rng([seed, pd.Timestamp(as_of).toordinal()])
        drop = list(rng.choice(sorted(top), size=m_t, replace=False)) if m_t else []
        s = pd.Series(1.0, index=pd.Index(list(m.index), name="ticker"))
        s.loc[drop] = -1.0 - np.arange(len(drop))
        return pd.DataFrame({"mispricing": s, "method_spread": 1.0, "n_methods": 1.0}).astype(float)
    return values


def percentile_row(runs: pd.DataFrame, label: str, value: float, metric: str) -> dict:
    r = runs[metric].to_numpy()
    better = r >= value if HIGHER_IS_BETTER[metric] else r <= value
    return {"metric": metric, "who": label, "value": value,
            "rand_mean": round(float(r.mean()), 3), "rand_median": round(float(np.median(r)), 3),
            "rand_p5": round(float(np.percentile(r, 5)), 3), "rand_p95": round(float(np.percentile(r, 95)), 3),
            "share_rand_at_least_as_good": round(float(better.mean()), 3),
            "p": round((1 + int(better.sum())) / (len(r) + 1), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("period", choices=["dev", "val"])
    ap.add_argument("--seeds", type=int, default=SEEDS)
    a = ap.parse_args()
    start, end = resolve(a.period, None, None)
    _, options, params, prices, _, universe = load(rp.CONFIG)
    ctx = {"options": options, "params": params, "prices": prices, "universe": universe,
           "scores": MonthlyScores(), "bundle": DataBundle.load(prices=prices)}
    real_values = sv._monthly_values

    def run(label, valuation):
        name = f"randctl_{a.period}/{label}"
        s = rp.run_one(name, start, end, valuation=valuation, timing="none", stops=False, ctx=ctx)
        return {"run": label, **{c: s.get(c) for c in KEEP}, **risk_stats(daily_returns(Path("output") / name))}

    rows = [run("A", False)]
    sv._VALUE_CACHE.clear()
    rows.append(run("B", True))
    t0 = time.perf_counter()
    try:
        for seed in range(a.seeds):
            sv._monthly_values = random_values(real_values, seed)
            rows.append({**run(f"R_cov_{seed}", True), "seed": seed})
            if seed % 20 == 0:
                print(f"seed {seed} done, {time.perf_counter() - t0:.0f}s", flush=True)
    finally:
        sv._monthly_values = real_values

    out = Path("output") / "experiments"
    runs = pd.DataFrame(rows)
    runs.to_csv(out / f"rand_control_{a.period}_runs.csv", index=False)
    rand = runs[runs["run"].str.startswith("R_cov")]
    ref = runs.set_index("run")
    vol = pd.read_csv(out / f"vol_control_{a.period}.csv").set_index("run")
    summary = []
    for metric in HIGHER_IS_BETTER:
        summary.append(percentile_row(rand, "B", ref.loc["B", metric], metric))
        summary.append(percentile_row(rand, "A", ref.loc["A", metric], metric))
        if metric in vol.columns:
            summary.append(percentile_row(rand, "V_cov", vol.loc["V_cov", metric], metric))
    summary = pd.DataFrame(summary)
    summary.to_csv(out / f"rand_control_{a.period}.csv", index=False)
    print(f"{len(rand)} random runs; share with max DD better than A:",
          round(float((rand["max_drawdown_pct"] > ref.loc["A", "max_drawdown_pct"]).mean()), 3))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
