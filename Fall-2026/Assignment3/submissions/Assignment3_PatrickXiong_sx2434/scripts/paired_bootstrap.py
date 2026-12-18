"""Paired circular block intervals for the two published A2 equity series.

Pass the directory Assignment2_sx2434_jx2687/output/formal. Only the four
development and validation CSVs are read. No strategy is replayed.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

BLOCK, DRAWS, SEED, SESSIONS = 20, 5000, 20261124, 252


def read_nav(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        if header[1:] != ["equity"]:
            raise ValueError(f"Unexpected columns in {path}")
        dates, values = zip(*rows)
    values = np.array(values, dtype=float)
    if list(dates) != sorted(set(dates)) or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"Invalid dates or NAVs in {path}")
    return dates, values


def metrics(r):
    # First close to last close. Use simple returns and sample SD for Sharpe.
    growth = 100 * np.expm1(SESSIONS * np.log1p(r).mean(axis=0))
    sharpe = np.sqrt(SESSIONS) * r.mean(axis=0) / r.std(axis=0, ddof=1)
    return np.array([growth, sharpe])


def summarize(formal, split):
    dates_a, a = read_nav(formal / f"{split}_A_selection_equity.csv")
    dates_b, b = read_nav(formal / f"{split}_B_valuation_equity.csv")
    if dates_a != dates_b:
        raise ValueError(f"{split} dates differ")
    nav = np.column_stack((a, b))
    r = nav[1:] / nav[:-1] - 1
    point = metrics(r)
    n = len(r)
    # Reinitialize for each split, as in A2's ANET interval procedure.
    rng = np.random.default_rng(SEED)
    delta = np.empty((DRAWS, 2))
    for i in range(DRAWS):
        starts = rng.integers(n, size=(n + BLOCK - 1) // BLOCK)
        indices = ((starts[:, None] + np.arange(BLOCK)) % n).ravel()[:n]
        sample = metrics(r[indices])
        delta[i] = sample[:, 1] - sample[:, 0]
    lo, hi = np.quantile(delta, [0.025, 0.975], axis=0)
    for j, (metric, unit, digits) in enumerate((("CAGR", "pp", 2), ("Sharpe", "ratio", 3))):
        # Preserve the course's main table precision for displayed point gaps.
        a, b = point[j]
        gap = round(round(float(b), digits) - round(float(a), digits), digits)
        yield dict(split=split, metric=metric, unit=unit, sessions=n, A=a, B=b,
                   raw_delta=b-a, course_delta=gap, lo95=lo[j], hi95=hi[j],
                   block=BLOCK, draws=DRAWS, seed=SEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal", type=Path)
    parser.add_argument("--out", type=Path, default=Path("paired_bootstrap.csv"))
    args = parser.parse_args()
    rows = [row for split in ("dev", "val") for row in summarize(args.formal, split)]
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
