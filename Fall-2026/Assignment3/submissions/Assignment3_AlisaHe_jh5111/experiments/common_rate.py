"""Common discount rate in the DCF (beta = 1.0), as registered in
experiments/configs/common_rate_registration.txt. Dev, IC only.

    PYTHONHASHSEED=0 .venv/bin/python experiments/common_rate.py eval     runs the course evaluator twice
    PYTHONHASHSEED=0 .venv/bin/python experiments/common_rate.py ic       IC table from the saved panels
Writes output/experiments/method_eval_dcf_beta1_dev.csv, valuation_eval_beta1_dev.csv and
common_rate_ic_dev.csv. output/valuation_eval_dev.csv is restored after the runs.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

D = Path("output") / "experiments"
OFFICIAL = Path("output") / "valuation_eval_dev.csv"


def run_eval():
    import evaluate_valuation
    from eval_method import as_value
    from valuation import student_valuation as sv
    sv._weekly_betas = lambda tickers, data: {t: 1.0 for t in tickers}
    saved = OFFICIAL.read_bytes()
    real_value = sv.value
    try:
        sv.value = as_value(sv.dcf_value)
        evaluate_valuation.main(["--period", "dev"])
        OFFICIAL.replace(D / "method_eval_dcf_beta1_dev.csv")
        sv.value = real_value
        evaluate_valuation.main(["--period", "dev"])
        OFFICIAL.replace(D / "valuation_eval_beta1_dev.csv")
    finally:
        sv.value = real_value
        OFFICIAL.write_bytes(saved)


def run_ic():
    from ic_purged import HORIZONS, monthly_ic, nw_t_calendar, purge
    from shared.data_view import DataBundle
    from shared.periods import resolve
    _, end = resolve("dev", None, None)
    sessions = DataBundle.load().prices.sessions
    sig = pd.read_csv(D / "duration_signals_dev.csv", parse_dates=["as_of"])[["as_of", "ticker", "beta", "dur"]]
    panels = {"dcf_current": D / "method_eval_dcf_dev.csv", "dcf_U1": D / "method_eval_dcf_beta1_dev.csv",
              "value_current": OFFICIAL, "value_U1": D / "valuation_eval_beta1_dev.csv"}
    rows = []
    for name, path in panels.items():
        df = pd.read_csv(path, parse_dates=["as_of"]).merge(sig, on=["as_of", "ticker"], how="left")
        grid = pd.DatetimeIndex(sorted(df["as_of"].unique()))
        clean = purge(df, sessions, pd.Timestamp(end))
        row = {"signal": name, "names_per_month": round(df.groupby("as_of").size().mean(), 1)}
        for other in ("beta", "dur"):
            c = df.dropna(subset=["mispricing", other]).groupby("as_of").apply(
                lambda g: g["mispricing"].corr(g[other], method="spearman") if len(g) >= 5 else np.nan).dropna()
            row[f"corr_{other}"] = round(c.mean(), 3)
        for h in HORIZONS:
            ic = monthly_ic(clean, "mispricing", h)
            row[f"ic{h}"] = round(ic.mean(), 3)
            row[f"t{h}"] = round(nw_t_calendar(ic, max(1, h // 21), grid), 2)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(D / "common_rate_ic_dev.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    {"eval": run_eval, "ic": run_ic}[sys.argv[1]]()
