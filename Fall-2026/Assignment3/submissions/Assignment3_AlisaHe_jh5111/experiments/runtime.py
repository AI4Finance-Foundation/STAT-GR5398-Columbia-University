"""Wall-clock cost of the valuation filter per weekly rebalance (A2 frozen config), dev and val only.

    PYTHONHASHSEED=0 .venv/bin/python experiments/runtime.py

Per rebalance: time inside filter_candidates, split into fresh valuations (cache misses, first week of a
month) and the rate gate; per method time on cache-miss weeks. Whole backtests A and B are timed too, so
B - A is the filter's added cost. Nothing is written to output/<run>; results go to
output/experiments/runtime_{calls,methods,summary}.csv.
"""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

D = Path("output") / "experiments"


def main():
    import run_portfolio as rp
    from portfolio.backtester import BacktestConfig, run_backtest
    from portfolio.hooks import FilteredPredictions
    from selection import MonthlyScores
    from selection.config import load
    from shared.data_view import DataBundle
    from shared.periods import resolve
    from valuation import student_valuation as sv

    t0 = time.perf_counter()
    _, options, params, prices, _, universe = load(rp.CONFIG)
    scores, bundle = MonthlyScores(), DataBundle.load(prices=prices)
    load_s = time.perf_counter() - t0
    unified = options.inference_mode == "global-unified"

    calls, methods, summary = [], [], []
    cur = {}
    real_filter, real_combined, real_gate, real_methods = (sv.filter_candidates, sv.combined_table,
                                                            sv.rates_rising, sv.VALUE_METHODS)

    def timed_method(name, fn):
        def run(as_of, tickers, data):
            t = time.perf_counter()
            out = fn(as_of, tickers, data)
            methods.append({**cur["key"], "method": name, "tickers": len(list(tickers)),
                            "seconds": time.perf_counter() - t})
            return out
        return run

    def combined(as_of, tickers, data):
        t = time.perf_counter()
        out = real_combined(as_of, tickers, data)
        cur["valued"] += len(list(tickers))
        cur["valuation_s"] += time.perf_counter() - t
        return out

    def gate(as_of, data):
        t = time.perf_counter()
        out = real_gate(as_of, data)
        cur["gate_s"] += time.perf_counter() - t
        return out

    def filt(as_of, candidates, data):
        cur.update(key={"period": cur["period"], "as_of": pd.Timestamp(as_of)}, valued=0, valuation_s=0.0, gate_s=0.0)
        t = time.perf_counter()
        out = real_filter(as_of, candidates, data)
        calls.append({**cur["key"], "filter_s": time.perf_counter() - t, "valuation_s": cur["valuation_s"],
                      "gate_s": cur["gate_s"], "tickers_valued": cur["valued"], "kept": len(out),
                      "removed": len(candidates) - len(out)})
        return out

    sv.combined_table, sv.rates_rising = combined, gate
    sv.VALUE_METHODS = tuple((n, timed_method(n, f)) for n, f in real_methods)
    try:
        for p in ("dev", "val"):
            start, end = resolve(p, None, None)
            end = min(end, prices.sessions[-1].date())
            cur["period"] = p
            row = {"period": p}
            for name, use_filter in (("A", False), ("B", True)):
                sv._VALUE_CACHE.clear()
                preds = FilteredPredictions(scores, filt, bundle) if use_filter else scores
                t = time.perf_counter()
                res = run_backtest(prices, preds, params, universe, BacktestConfig(start=start, end=end),
                                   global_unified=unified)
                row[f"{name}_backtest_s"] = time.perf_counter() - t
                row["rebalances"] = len(res.weekly_targets)
                row[f"{name}_final_equity"] = round(float(res.equity.iloc[-1]), 2)
            summary.append(row)
            print(p, row, flush=True)
    finally:
        sv.filter_candidates, sv.combined_table, sv.rates_rising, sv.VALUE_METHODS = (
            real_filter, real_combined, real_gate, real_methods)

    D.mkdir(parents=True, exist_ok=True)
    c, m, s = pd.DataFrame(calls), pd.DataFrame(methods), pd.DataFrame(summary)
    s["data_load_s"] = load_s
    s["machine"] = f"{platform.machine()} {platform.platform()} python {platform.python_version()}"
    c.to_csv(D / "runtime_calls.csv", index=False)
    m.to_csv(D / "runtime_methods.csv", index=False)
    s.to_csv(D / "runtime_summary.csv", index=False)

    c["week"] = c["tickers_valued"].gt(0).map({True: "fresh valuation", False: "cached"})
    with pd.option_context("display.width", 200):
        print(s.T.to_string())
        print(c.groupby(["period", "week"])["filter_s"].describe(percentiles=[.5, .9]).round(3))
        print(c.groupby("period")["filter_s"].describe(percentiles=[.5, .9]).round(3))
        print(m.groupby(["period", "method"])[["seconds", "tickers"]].describe().round(3).T)


if __name__ == "__main__":
    main()
