"""Duration veto backtests, as registered in experiments/configs/duration_rule_registration.txt.

    PYTHONHASHSEED=0 .venv/bin/python experiments/duration_rule.py dev
    PYTHONHASHSEED=0 .venv/bin/python experiments/duration_rule.py dev --scores output/retrained/unified/scores.parquet
    PYTHONHASHSEED=0 .venv/bin/python experiments/duration_rule.py val --only D1      only rules that passed dev

Runs A (selection only), B (the submitted rule), D1, D2 and the control CB. dev / val only.
Writes output/experiments/duration_rule_<period>[_<scores>].csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import run_portfolio as rp
from duration_diagnostics import dcf_duration
from selection import MonthlyScores
from selection.config import load
from shared.data_view import DataBundle
from shared.periods import resolve
from valuation import student_valuation as sv

KEEP = ["total_return_pct", "cagr_pct", "volatility_pct", "sharpe", "max_drawdown_pct", "calmar",
        "trades", "turnover_per_year", "avg_removed_per_week"]
RULES = ("D1", "D2", "CB")
_CACHE: dict = {}   # (ticker, year, month) -> (as_of computed on, duration, beta)


def duration_beta(as_of, tickers, data):
    """Per ticker: base-case DCF duration and the DCF's beta, cached per month (never later data)."""
    as_of = pd.Timestamp(as_of)
    ym = (as_of.year, as_of.month)
    need = [t for t in tickers if (t, *ym) not in _CACHE or _CACHE[(t, *ym)][0] > as_of]
    if need:
        table = sv.dcf_inputs_table(as_of, need, data)
        fields = [c for c in table.columns if c not in ("ticker", "reason")]
        for r in table.to_dict("records"):
            dur = dcf_duration({k: r[k] for k in fields})[0] if not r["reason"] else np.nan
            _CACHE[(r["ticker"], *ym)] = (as_of, dur, r.get("beta", np.nan) if not r["reason"] else np.nan)
        for t in need:
            _CACHE.setdefault((t, *ym), (as_of, np.nan, np.nan))
    return {t: _CACHE[(t, *ym)][1:] for t in tickers}


def signal(kind):
    """A stand-in for sv._monthly_values: worst_k drops the 2 most negative 'mispricing' values."""
    def values(as_of, tickers, data):
        db = duration_beta(as_of, list(tickers), data)
        if kind == "duration":
            s = {t: -d for t, (d, b) in db.items() if np.isfinite(d) and d > 0}        # longest first
        else:
            s = {t: b - 100.0 for t, (d, b) in db.items() if np.isfinite(b)}           # lowest beta first
        idx = pd.Index(list(s), name="ticker")
        return pd.DataFrame({"mispricing": list(s.values()), "method_spread": 1.0, "n_methods": 1.0},
                            index=idx).astype(float)
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("period", choices=["dev", "val"])
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--only", nargs="*", choices=RULES)
    a = ap.parse_args()
    start, end = resolve(a.period, None, None)
    _, options, params, prices, _, universe = load(rp.CONFIG)
    ctx = {"options": options, "params": params, "prices": prices, "universe": universe,
           "scores": MonthlyScores(a.scores) if a.scores else MonthlyScores(),
           "bundle": DataBundle.load(prices=prices)}
    tag = f"{a.period}" + (f"_{a.scores.parent.name}" if a.scores else "")

    def run(label, valuation):
        print("running", label, flush=True)
        s = rp.run_one(f"durrule_{tag}_{label}", start, end, valuation=valuation, timing="none", stops=False, ctx=ctx)
        return {"run": label, **{c: s.get(c) for c in KEEP}}

    real_values, real_gate = sv._monthly_values, sv.rates_rising
    rows = [run("A", False), run("B", True)]
    try:
        for rule in a.only or RULES:
            sv._monthly_values = signal("beta" if rule == "CB" else "duration")
            sv.rates_rising = real_gate if rule == "D2" else (lambda as_of, data: True)
            rows.append(run(rule, True))
    finally:
        sv._monthly_values, sv.rates_rising = real_values, real_gate

    out = Path("output") / "experiments" / f"duration_rule_{tag}.csv"
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
