"""Deflated Sharpe with the trial ledger updated for the A3 work. Saved equity curves only.

Same method as experiments/bootstrap_dsr.py (whose output stays as the A2 record). Two ledgers:
  narrow  the A2 ledger + the candidate rules tried since (duration veto D1, D2 on dev)
  broad   narrow + every other filter configuration whose backtest we saw this week, controls
          included (CB, V_cov, V_neg, H_cov, H_neg on dev; V_cov, V_neg, H_cov, H_neg on val).
          Excluded: hindsight oracles (they read future prices) and the 200 random-drop seeds
          (placebos, not configurations anyone would pick).
Both B's Sharpe and the Sharpe of its daily edge over A (B - A) are deflated. Note: the edge's Sharpe
is a different statistic from the difference of the two Sharpe ratios.

    .venv/bin/python experiments/dsr_update.py
Writes output/experiments/dsr_update.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from bootstrap_dsr import OUT, deflated_sharpe, returns, sharpe, trials

NEW_CANDIDATES = {"dev": ["durrule_dev_D1", "durrule_dev_D2"], "val": []}
NEW_CONTROLS = {"dev": ["durrule_dev_CB", "volctl_dev_V_cov", "volctl_dev_V_neg", "betactl_dev_H_cov", "betactl_dev_H_neg"],
                "val": ["volctl_val_V_cov", "volctl_val_V_neg", "betactl_val_H_cov", "betactl_val_H_neg"]}


def main():
    res = {}
    for period in ("dev", "val"):
        ra, rb = returns(OUT / f"{period}_A_selection"), returns(OUT / f"{period}_B_valuation")
        base = trials(period)
        ledgers = {"a2": base,
                   "narrow": {**base, **{n: OUT / n for n in NEW_CANDIDATES[period]}},
                   "broad": {**base, **{n: OUT / n for n in NEW_CANDIDATES[period] + NEW_CONTROLS[period]}}}
        res[period] = {}
        for name, tr in ledgers.items():
            tr = {k: v for k, v in tr.items() if (v / "equity.csv").exists()}
            rets = {k: returns(p) for k, p in tr.items()}
            srs = {k: sharpe(r) for k, r in rets.items()}
            keep = list({round(v, 6): k for k, v in srs.items()}.values())   # identical configs count once
            edge = lambda r: pd.concat([r, ra], axis=1).dropna().pipe(lambda d: d.iloc[:, 0] - d.iloc[:, 1])
            edge_srs = [sharpe(edge(rets[k])) for k in keep if np.std(edge(rets[k])) > 0]
            dsr_b = deflated_sharpe(rb, [srs[k] for k in keep])
            dsr_e = deflated_sharpe(edge(rb), edge_srs)
            for d in (dsr_b, dsr_e):
                d.pop("trial_sharpes_ann")
            res[period][name] = {"trials": len(keep), "deflated_sharpe_B": dsr_b, "deflated_sharpe_edge": dsr_e}
        print(period, json.dumps(res[period], indent=1))
    (OUT / "experiments" / "dsr_update.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
