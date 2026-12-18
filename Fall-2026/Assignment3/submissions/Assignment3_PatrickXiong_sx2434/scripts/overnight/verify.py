"""Read-only checks on saved outcomes and bounded inputs. Never start a backtest."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bound import audit_dates
from study_io import (ARMS, COMMON, DIFFS, HERE, LEDGER, METRICS, OUT, PROTOCOL, SOURCE,
                      SPLITS, activate, compare_nav, differences, load_function, metrics,
                      require, sha, write_json)


def read(name, **kwargs):
    return pd.read_csv(OUT / name, float_precision="round_trip", **kwargs)


def check_fills(work, paths):
    from portfolio.backtester import BacktestConfig
    from shared.prices import PriceStore
    prices = PriceStore(work / SOURCE / "data/prices/daily_adjusted.parquet")
    turnover = load_function(work / COMMON, "turnover")
    nav = read("daily_execution.csv", parse_dates=["date"])
    trades = read("trades_execution.csv", parse_dates=["date"])
    keys = ["split", "policy", "arm"]
    require(not nav.duplicated(keys+["date"]).any() and not trades.duplicated(keys+["fill_id"]).any(),
            "Duplicate date or fill_id")
    groups = nav.groupby(keys)
    fills = trades.groupby(keys)
    expected_keys = set(map(tuple, paths.loc[paths.status == "ok", keys].to_numpy()))
    require(set(groups.groups) == set(fills.groups) == expected_keys, "Execution group mismatch")
    checks = []
    for key, group in groups:
        split, policy, arm = key
        start, end = SPLITS[split]
        cfg = BacktestConfig(start, end)
        cost = cfg.commission + cfg.slippage
        e = group.set_index("date").equity
        t = fills.get_group(key)
        require(e.index.equals(prices.sessions[(prices.sessions.date >= start) & (prices.sessions.date <= end)]),
                f"{key} sessions")
        require(t.date.isin(e.index).all() and t.date.is_monotonic_increasing
                and t.fill_id.tolist() == list(range(len(t))) and (t.reason == "rebalance").all()
                and (t.qty != 0).all() and (t.qty % 1 == 0).all(), f"{key} fills")
        require(not ((t.qty > 0).astype(int).groupby(t.date).diff() < 0).any(), "Sells after buys")
        # Saved prices and notionals are display-rounded. Reconcile with the actual course opens.
        cash, held, min_cash, cursor = cfg.initial_cash, Counter(), cfg.initial_cash, 0
        items = list(t.itertuples())
        close = prices.close.ffill()
        reconciled = []
        for day in e.index:
            while cursor < len(items) and items[cursor].date == day:
                f = items[cursor]
                px = float(prices.open.at[day, f.symbol])
                value = f.qty * px
                require(round(px, 4) == f.price and round(value, 2) == f.notional, f"Bad fill {f}")
                cash -= value + abs(value) * cost
                held[f.symbol] += f.qty
                min_cash = min(min_cash, cash)
                require(held[f.symbol] >= 0 and cash >= -1e-6, f"Negative shares/cash on {day}")
                if not held[f.symbol]:
                    del held[f.symbol]
                cursor += 1
            reconciled.append(cash + sum(q * float(close.at[day, s]) for s, q in held.items()))
        reset = pd.Series(reconciled, index=e.index)
        error = compare_nav(reset, e, t, str(key))
        saved = paths[(paths.split == split) & (paths.policy == policy) & (paths.arm == arm)].iloc[0]
        for m, value in metrics(SimpleNamespace(equity=e, trades=t), turnover).items():
            require(value == saved[m], f"{key} {m} differs from saved values")
        if policy == "course":
            ref = pd.read_csv(work / "formal" / f"{split}_{ARMS[arm]}_equity.csv",
                              index_col=0, parse_dates=True, float_precision="round_trip").equity
            compare_nav(e, ref, t, str(key))
        checks.append(dict(split=split, policy=policy, arm=arm, sessions=len(e), trades=len(t),
                           max_reconstructed_error_usd=error, min_cash_usd=min_cash))
    return checks


def check_gaps(frame, name, baseline):
    contrast_arm = "P" if name == "placebo" else "B"
    for row in frame[frame.status == "ok"].to_dict("records"):
        if name == "execution":
            a = frame[(frame.split == row["split"]) & (frame.policy == row["policy"])
                      & (frame.arm == "A")].iloc[0]
            other = row
            if a.status != "ok":
                continue
        else:
            a = {m: row["A_"+m] for m in METRICS}
            other = {m: row[contrast_arm+"_"+m] for m in METRICS}
            if name == "placebo":
                require(all(a[m] == baseline[row["split"]]["A"][m] for m in METRICS)
                        and 0 <= row["Jaccard"] <= 1, "Invalid placebo baseline or overlap")
        require(other["MDD"] >= 0 and other["trades"] > 0, f"Invalid {name} metrics")
        gap = differences(other, a)
        require(all(abs(row[k]-v) < 1e-12 for k, v in gap.items()), f"Wrong gap {name} {row['path_id']}")


def check_statistics(summary, frame, name):
    for row in summary[summary.experiment == name].itertuples():
        block = frame[frame.split == row.split]
        ok = block[block.status == "ok"]
        require(row.n == len(ok) and row.failed == len(block)-len(ok), "Wrong denominator")
        if not len(ok):
            continue
        field = row.metric if row.metric in DIFFS or row.metric == "Jaccard" else row.series+"_"+row.metric
        x = ok[field].sort_values().to_list()
        def q(level):
            rank = level*(len(x)-1)
            left, right = math.floor(rank), math.ceil(rank)
            return x[left]+(x[right]-x[left])*(rank-left)
        checks = [(row.mean, math.fsum(x)/len(x)), (row.median, q(.5)),
                  (row.q05, q(.05)), (row.q95, q(.95)), (row.q025, q(.025)), (row.q975, q(.975))]
        below = sum(v < row.reference for v in x)
        tied = sum(v == row.reference for v in x)
        checks.append((row.reference_percentile, (below+.5*tied)*100/len(x)))
        if row.metric in DIFFS:
            checks.append((row.fraction_gt_zero, sum(v > 0 for v in x)/len(x)))
        if name == "placebo":
            checks.append((row.conditional_placebo_exceedance_rate, (len(x)-below)/len(x)))
        require(all(abs(v-z) < 1e-10 for v, z in checks), f"Bad summary {row}")


def verify(work, through):
    work = activate(work, need_baseline=True)
    info = json.loads((work / "bounded.json").read_text())
    require(sha(work / LEDGER) == info["sha256"][str(LEDGER)] and
            audit_dates(work) == info["maxima"], "Ledger or data boundaries changed")
    require(sha(work / "baseline.json") == sha(OUT / "reproduction.json"), "Baseline changed")
    baseline = json.loads((OUT / "reproduction.json").read_text())["baseline"]
    signature = json.loads((OUT / "execution_checks.json").read_text())["signature"]
    require(signature == dict(protocol=sha(HERE / "protocol.json"), workspace=sha(work / "bounded.json"),
                              drops=sha(work / "formal_drops.json")), "Provenance mismatch")
    summary = read("summary.csv")
    checks = dict(signature=signature, ledger_unchanged=True, cutoff=info["cutoff"], counts={})
    errors = 0
    for name in ("execution", "placebo", "order"):
        frame = read(f"paths_{name}.csv")
        require(set(frame.status).issubset({"ok", "failed"}) and set(frame.split).issubset(SPLITS)
                and not frame.duplicated(["split", "path_id"]).any(), f"Bad keys for {name}")
        errors += int(frame.error_1.count() + frame.error_2.count())
        require(((frame.status == "failed") == frame.error_2.notna()).all(), "Unlogged failure")
        check_gaps(frame, name, baseline)
        checks["counts"][name] = {}
        for split in SPLITS:
            block = frame[frame.split == split]
            target = 6 if name == "execution" else 500
            require(set(block.path_id).issubset(range(target)), "Invalid path_id")
            checks["counts"][name][split] = dict(completed=int((block.status == "ok").sum()),
                                                failed=int((block.status == "failed").sum()),
                                                missing=target-len(block))
        if name == "execution":
            checks["fills"] = check_fills(work, frame)
        else:
            check_statistics(summary, frame, name)
        if name == "placebo":
            counts = read("placebo_counts.csv")
            require((counts.k_1_10 + counts.k_11_20 + counts.k_21_plus == counts.eligible_drops).all()
                    and (counts.eligible_drops <= counts.formal_drops).all(), "Incorrect rank counts")
            for split in SPLITS:
                require(len(counts[counts.split == split]) == baseline[split]["B"]["weeks"], split)
        if name == through:
            break
    with (OUT / "errors.csv").open() as f:
        require(len(list(csv.DictReader(f))) == errors, "Attempt log count")
    checks["error_attempts"] = errors
    checks["expected_experiment_order"] = PROTOCOL["experiment_order"]
    print(json.dumps(checks["counts"], indent=2))
    if through == "order":
        write_json(OUT / "verification.json", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--through", choices=["execution", "placebo", "order"], default="order")
    args = parser.parse_args()
    verify(args.work, args.through)
