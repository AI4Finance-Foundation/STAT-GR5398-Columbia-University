"""Re-run only formal A and B, recording the original filter's exclusions for replay."""
import argparse
import json
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from study_io import (ARMS, COMMON, OUT, LEDGER, METRICS, PROTOCOL, SPLITS, activate,
                      compare_nav, load_function, metrics, require, sha, write_json)


def reproduce(work):
    work = activate(work)
    import pandas as pd
    import run_portfolio as official
    from valuation import student_valuation as student

    require(student.DEFAULT_RULE == "two_of_three", "Unexpected formal filter")
    turnover = load_function(work / COMMON, "turnover")
    _, options, params, prices, _, universe = official.load(official.CONFIG)
    ctx = dict(options=options, params=params, prices=prices, universe=universe,
               scores=official.MonthlyScores(), bundle=official.DataBundle.load(prices=prices))
    baseline = {}
    drops = {}
    runner, rule = official.run_backtest, student.filter_candidates

    for split, (start, end) in SPLITS.items():
        reference = pd.read_csv(work / "formal" / f"{split}_rules.csv", index_col="rule")
        baseline[split] = {}
        for arm, suffix in ARMS.items():
            runs, decisions = [], []
            label = f"{split}_{suffix}"

            def capture(*args, **kwargs):
                t0 = time.perf_counter()
                run = runner(*args, **kwargs)
                runs.append((run, time.perf_counter() - t0))
                return run

            def record(as_of, candidates, data):
                kept = rule(as_of, candidates, data)
                kept_names = {r.symbol for r in kept}
                decisions.append((as_of, [r.symbol for r in candidates if r.symbol not in kept_names]))
                return kept

            print(f"Formal {label} {start} to {end}", flush=True)
            with patch.object(official, "run_backtest", capture), patch.object(student, "filter_candidates", record):
                stats = official.run_one(label, start, end, valuation=arm == "B", timing="none",
                                         stops=False, ctx=ctx)
            (run, elapsed), = runs
            if arm == "B":
                drops[split] = {}
                for week, (prior, removed) in zip(run.weekly_targets, decisions, strict=True):
                    day = week["date"]
                    require(prior == prices.last_session_on_or_before(day - timedelta(days=1))
                            and week["model_cutoff"] <= prior < day and start <= day <= end,
                            f"Point-in-time check failed for {day}")
                    drops[split][str(day)] = removed
                require(len(drops[split]) == len(decisions) and
                        round(sum(map(len, drops[split].values())) / len(decisions), 1)
                        == stats["avg_removed_per_week"], "Mismatch in weekly filter counts")
            else:
                require(not decisions, "A was filtered")
            target = pd.read_csv(work / "formal" / f"{label}_equity.csv", index_col=0,
                                 parse_dates=True, float_precision="round_trip").equity
            error = compare_nav(run.equity, target, run.trades, label)
            values = metrics(run, turnover)
            ref = reference.loc["baseline" if arm == "A" else "two_of_three"]
            published = [ref.cagr_pct, abs(ref.max_drawdown_pct), ref.sharpe, ref.calmar,
                         ref.turnover, ref.trades]
            observed = [round(values[m], 2) if m == "annual_turnover" else values[m] for m in METRICS]
            require(observed == published == PROTOCOL["formal"]["expected"][split][arm]
                    and observed[4] == stats["turnover_per_year"],
                    f"{label} metrics mismatch {observed} vs {published}")
            baseline[split][arm] = dict(**values, sessions=len(target), weeks=len(run.weekly_targets),
                                       max_abs_nav_error_usd=error, elapsed_sec=round(elapsed, 5))
            print(label, baseline[split][arm], flush=True)
    write_json(work / "formal_drops.json", drops)
    info = json.loads((work / "bounded.json").read_text())
    require(sha(work / LEDGER) == info["sha256"][str(LEDGER)], "Ledger changed")
    result = dict(passed=True, course_commit=info["course_commit"], workspace_sha256=sha(work / "bounded.json"),
                  drops_sha256=sha(work / "formal_drops.json"), baseline=baseline,
                  input_maxima=info["maxima"], ledger_sha256=sha(work / LEDGER))
    write_json(work / "baseline.json", result)
    write_json(OUT / "reproduction.json", result)
    # The full valuation filter runs only in this gate. Subsequent paths use its exact weekly lists.
    seconds = sum(baseline[s]["A"]["elapsed_sec"] for s in SPLITS)
    print(f"Unadjusted time for 1500 replays of each split, single CPU: {seconds * 1500 / 3600:.3f} h")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    reproduce(parser.parse_args().work)
