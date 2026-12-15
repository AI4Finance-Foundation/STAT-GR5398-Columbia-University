"""Recompute the paired portfolio results from normalized research outputs.

Run python3 analysis/audit.py from the paper directory. Use --figures to
regenerate the three PDF figures with ReportLab. No market database is used.
"""
from pathlib import Path
import csv, math, statistics, sys

ROOT = Path(__file__).resolve().parent
with (ROOT / 'validation_indices.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
dates = [row['date'] for row in rows]
assert len(dates) == 501 and sorted(set(dates)) == dates
assert dates[0] == '2022-01-03' and dates[-1] == '2023-12-29'
indices = {k: [float(row[k]) for row in rows] for k in rows[0] if k != 'date'}
assert len(indices) == 8 and all(v[0] == 100 and min(v) > 0 for v in indices.values())


def summarize(values):
    peak = values[0]
    depths = [0.0]
    for v in values[1:]:
        peak = max(peak, v)
        depths.append(100 * (1 - v / peak))
    trough = depths.index(max(depths))
    high = max(values[:trough+1])
    recovery = next((dates[i] for i in range(trough+1, len(values))
                     if values[i] >= high), 'censored')
    count = math.ceil(.05 * (len(values) - 1))
    return dict(net=100 * (values[-1] / values[0] - 1),
                maximum=max(depths), mean=statistics.mean(depths[1:]),
                tail=statistics.mean(sorted(depths[1:])[-count:]),
                trough=dates[trough], recovery=recovery, daily=depths)


def comparisons():
    checks = {('original','PPO'): (-1.901,2.155,.882,1.796,.862),
              ('original','A2C'): (-2.290,1.268,1.806,7.280,1.837),
              ('conversion','PPO'): (-1.870,2.222,.841),
              ('conversion','A2C'): (-2.721,1.069,2.546)}
    results = {}
    for (scenario, algo), expected in checks.items():
        off, on = [summarize(indices[f'{scenario}_{algo}_{v}10']) for v in (0,1)]
        if scenario == 'original':
            assert off['trough'] == on['trough'] == '2022-10-12'
            assert off['recovery'] == '2023-12-26' and on['recovery'] == 'censored'
        diff = on['net'] - off['net']
        saved = off['maximum'] - on['maximum']
        prices = [-diff / (off[k] - on[k]) for k in ('maximum','mean','tail')]
        assert all(round(x,3) == ref for x,ref in zip([diff,saved]+prices,expected))
        results[scenario,algo] = (diff,saved,prices[0])
        print(f'{scenario:11} {algo}   change {diff:+.3f} pp   saved {saved:.3f} pp'
              f'   break-even {prices[0]:.3f}   score at one {diff+saved:+.3f}')
    return results


if __name__ == '__main__':
    results = comparisons()
    if '--figures' in sys.argv:
        from draw import render
        render(indices, results, summarize, dates)
