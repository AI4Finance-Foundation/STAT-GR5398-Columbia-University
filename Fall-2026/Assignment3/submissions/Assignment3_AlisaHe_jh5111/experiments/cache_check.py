"""Does B depend on the state of the monthly valuation cache? (dev / val only)

_VALUE_CACHE keeps a fair value per (ticker, month), computed on the first as_of in that month on which
the ticker was asked for (never later data). So a result could depend on which run filled the cache.
  B_cold   cache cleared first (how every reported B was run)
  B_warm   cache first filled by B on the retrained 'unified' scores (other names, other entry
           dates), then B on the course scores without clearing
  B_nocache cache cleared before every call: fair values recomputed every week
Compares each run's trades with B_cold.

    PYTHONHASHSEED=0 .venv/bin/python experiments/cache_check.py dev
Writes output/experiments/cache_check_<period>.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import run_portfolio as rp
from selection import MonthlyScores
from selection.config import load
from shared.data_view import DataBundle
from shared.periods import resolve
from valuation import student_valuation as sv

KEEP = ["total_return_pct", "sharpe", "max_drawdown_pct", "turnover_per_year", "avg_removed_per_week"]
UNIFIED = Path("output") / "retrained" / "unified" / "scores.parquet"


def main():
    period = sys.argv[1]
    if period not in ("dev", "val"):
        raise SystemExit("dev or val only")
    start, end = resolve(period, None, None)
    _, options, params, prices, _, universe = load(rp.CONFIG)
    base = {"options": options, "params": params, "prices": prices, "universe": universe,
            "bundle": DataBundle.load(prices=prices)}
    course, unified = {**base, "scores": MonthlyScores()}, {**base, "scores": MonthlyScores(UNIFIED)}

    def run(label, ctx):
        print("running", label, flush=True)
        s = rp.run_one(f"cachechk_{period}_{label}", start, end, valuation=True, timing="none", stops=False, ctx=ctx)
        return {"run": label, **{c: s.get(c) for c in KEEP}}

    rows = []
    sv._VALUE_CACHE.clear()
    rows.append(run("B_cold", course))
    sv._VALUE_CACHE.clear()
    run("warmup_unified", unified)
    rows.append(run("B_warm", course))

    real = sv._monthly_values

    def nocache(as_of, tickers, data):
        sv._VALUE_CACHE.clear()
        return real(as_of, tickers, data)
    sv._monthly_values = nocache
    try:
        rows.append(run("B_nocache", course))
    finally:
        sv._monthly_values = real

    ref = pd.read_csv(Path("output") / f"cachechk_{period}_B_cold" / "trades.csv")
    for r in rows:
        t = pd.read_csv(Path("output") / f"cachechk_{period}_{r['run']}" / "trades.csv")
        r["trades_identical_to_cold"] = bool(t.equals(ref))
        r["n_trades"] = len(t)
    table = pd.DataFrame(rows)
    table.to_csv(Path("output") / "experiments" / f"cache_check_{period}.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
