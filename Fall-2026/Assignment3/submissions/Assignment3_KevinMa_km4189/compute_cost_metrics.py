"""Compute normalized transaction costs from archived A2 results, without a backtest.
Usage: python compute_cost_metrics.py /path/to/Assignment2/output
"""
import argparse
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('output_dir', type=Path)
a = p.parse_args()
rows = []
for period in ('dev', 'val', 'test'):
    for strategy, folder in [('Selection only', 'A_selection'), ('Hybrid', 'C_timing_student')]:
        d = a.output_dir / f'{period}_{folder}'
        nav = pd.read_csv(d / 'equity.csv')['equity']
        notional = pd.read_csv(d / 'trades.csv')['notional']
        cost = 0.0006 * notional.abs().sum()
        bps = 1e4 * cost / nav.mean() * 252 / (len(nav) - 1)
        rows.append(dict(period=period, strategy=strategy, cost_usd=cost, annual_cost_bps=bps))
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f'{x:.2f}'))
