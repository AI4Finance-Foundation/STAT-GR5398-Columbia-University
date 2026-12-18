#Compare the course exposure engine with selection alone through 2023.
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

if not os.getenv("FINROBOT_SOURCE"):
    raise SystemExit("Set FINROBOT_SOURCE to the Assignment 2 source_code directory.")
SOURCE = Path(os.environ["FINROBOT_SOURCE"]).expanduser().resolve()
OUTPUT = Path("analysis_results/risk")
END = pd.Timestamp("2023-12-29")
GROWTH = "selection/configs/growth.json"
WEIGHTS = ("VIX", "YIELD_CURVE", "HY_SPREAD", "MOMENTUM", "BREADTH", "NEWS_SENTIMENT")


def prepare(work):
    """Stage unchanged course modules and date-limited inputs in a temporary folder."""
    for package in ("portfolio", "selection", "shared", "timing"):
        (work / package).mkdir()
        for file in (SOURCE / package).glob("*.py"):
            shutil.copyfile(file, work / package / file.name)
    (work / GROWTH).parent.mkdir()
    shutil.copyfile(SOURCE / GROWTH, work / GROWTH)

    data = work / "data"
    for name in ("selection/monthly_scores", "prices/daily_adjusted", "prices/market_series",
                 "macro/T10Y2Y", "macro/BAMLH0A0HYM2"):
        key = "month" if name == "selection/monthly_scores" else "date"
        file = Path(name + ".parquet")
        frame = pd.read_parquet(SOURCE / "data" / file, filters=[(key, "<=", END)])
        assert frame[key].max() <= END
        if key == "month":
            assert (frame.cutoff < frame.month).all()
        (data / file).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(data / file, index=False)

    # The selection portfolio needs dated membership and symbol changes only.
    db = (SOURCE / "data/fundamentals.db").as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(db, uri=True) as src, sqlite3.connect(data / "fundamentals.db") as dst:
        for table, date in [("universe_membership", "snapshot_date"), ("symbol_changes", "change_date")]:
            rows = pd.read_sql(f"SELECT * FROM {table} WHERE {date} <= ?", src, params=[str(END.date())])
            rows.to_sql(table, dst, index=False)
    src.close()
    dst.close()


def exposure_log(bundle, targets, recorded):
    """Check each logged multiplier against the engine's historical components."""
    from shared.data_view import DataView
    from shared.guard import student_call
    from timing.engine import SECTOR_ETFS, exposure_from_history

    rows = []
    for target, (day, multiplier) in zip(targets, recorded, strict=True):
        view = DataView(bundle, day)
        market, macro = view.market_frame(), view.macro_dict()
        last = market.date.max()
        assert target["model_cutoff"] <= day < target["date"]
        assert last <= pd.Timestamp(day)
        assert all(s.empty or s.index.max() <= pd.Timestamp(day) for s in macro.values())
        with student_call():
            result = exposure_from_history(market, macro, day)
        assert result is not None and result.exposureMultiplier == multiplier
        assert round(0.95 * multiplier, 4) == target["budget"]
        hy = macro["BAMLH0A0HYM2"]
        assert result.components["news_sentiment_score"] == 0.5
        if hy.empty:
            assert result.components["hy_spread_score"] == 0.5
        counts = market.symbol.value_counts()
        rows.append(dict(rebalance=target["date"], as_of=day, score_cutoff=target["model_cutoff"],
                         market_through=last.date(), yield_curve_through=macro["T10Y2Y"].index.max().date(),
                         hy_through="" if hy.empty else hy.index.max().date(),
                         sectors_ready=sum(counts.get(t, 0) >= 200 for t in SECTOR_ETFS),
                         multiplier=multiplier, target_budget=0.95 * multiplier,
                         realized_spy_vol=result.raw_inputs["realized_vol_annualized"],
                         risk_score=result.risk_score, **result.components))
    return pd.DataFrame(rows)


def portfolio_metrics(nav, trades, config):
    from shared.metrics import performance

    notional = trades.notional.abs().sum()
    costs = notional * (config.commission + config.slippage)
    return dict(**performance(nav), trades=len(trades),
                turnover_per_year=round(notional * 252 / nav.sum(), 2),
                gross_notional_usd=round(notional, 2), cost_6bp_usd=round(costs, 2))


def run_period(period, prices, scores, params, universe, bundle):
    from portfolio.backtester import BacktestConfig, run_backtest
    from portfolio.hooks import exposure_fn
    from shared.periods import PERIODS
    from timing.baselines import engine

    start, end = PERIODS[period]
    if period not in ("dev", "val") or end > END.date():
        raise ValueError("Only development and validation are permitted")
    config = BacktestConfig(start, end, stops=False, use_exposure_engine=True)
    archive = SOURCE / "output" / f"{period}_A_selection"
    baseline = pd.read_csv(archive / "equity.csv", index_col=0, parse_dates=True).equity
    fills = pd.read_csv(archive / "trades.csv")
    saved = json.loads((archive / "stats.json").read_text())
    a = portfolio_metrics(baseline, fills, config)
    assert all(saved[key] == value for key, value in a.items() if key in saved)
    assert saved["start"] == str(start) and saved["end"] == str(end)

    # Keep the course timing function, guard and portfolio execution unchanged.
    history = []

    def logged_engine(day, view):
        value = engine(day, view)
        history.append((day, value))
        return value

    replay = run_backtest(prices, scores, params, universe, config,
                          global_unified=False, exposure_fn=exposure_fn(logged_engine, bundle))
    assert (baseline.index == replay.equity.index).all()
    log = exposure_log(bundle, replay.weekly_targets, history)
    risk = portfolio_metrics(replay.equity, replay.trades, config)
    for row, exposure in [(a, 1.0), (risk, log.multiplier.mean())]:
        row.update(mean_multiplier=exposure, mean_target_budget=(1 - config.cash_buffer) * exposure)
    changes = {k: risk[k] - a[k] for k in a}
    summary = [dict(period=period, run=label, start=start, end=end, **values)
               for label, values in [("A", a), ("engine", risk), ("engine-A", changes)]]
    folder = OUTPUT / period
    folder.mkdir(parents=True, exist_ok=True)
    replay.equity.to_csv(folder / "equity.csv", index_label="date")
    replay.trades.to_csv(folder / "trades.csv", index=False)
    log.to_csv(folder / "exposure.csv", index=False, float_format="%.9g")
    audit = dict(backtest=asdict(config), sessions=len(baseline), weeks=len(log),
                 baseline=f"output/{archive.name}/", baseline_metrics_verified=True,
                 neutral_hy_weeks=int(log.hy_through.eq("").sum()),
                 neutral_news_weeks=len(log), incomplete_breadth_weeks=int(log.sectors_ready.lt(11).sum()),
                 min_multiplier=log.multiplier.min(), max_multiplier=log.multiplier.max())
    return summary, audit


def run(work):
    from selection import MonthlyScores
    from selection.config import load
    from shared.data_view import DataBundle
    from timing import engine

    growth, options, params, prices, _, universe = load(work / GROWTH)
    assert options.inference_mode == "mixed-alpha" and prices.sessions.max() <= END
    bundle = DataBundle.load(prices)
    scores = MonthlyScores()
    rows, periods = [], {}
    for split in ("dev", "val"):
        summary, periods[split] = run_period(split, prices, scores, params, universe, bundle)
        rows.extend(summary)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "summary.csv", index=False, float_format="%.10g")
    config = dict(
        method="Course timing.baselines.engine on selection only. No valuation or stop rules.",
        source="FINROBOT_SOURCE", latest_allowed_date=str(END.date()), periods=periods,
        growth_config=growth, scores="data/selection/monthly_scores.parquet",
        target_vol=engine.DEFAULT_TARGET_VOL, exposure_bounds=[0.10, 1.0],
        factor_weights={key.lower(): getattr(engine, "WEIGHT_" + key) for key in WEIGHTS},
        python=platform.python_version(), hash_seed=os.environ["PYTHONHASHSEED"],
        packages={k: version(k) for k in ("pandas", "numpy", "pyarrow", "scikit-learn")},
        source_sha256={str(p.relative_to(work)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(work.rglob("*.py"))},
        interpretation=[
            "This supplementary exposure benchmark changes portfolio risk. It does not measure the filter's marginal contribution.",
            "SPY proxies for the index. Scaling uses 20-session SPY volatility. A 16% target does not guarantee 16% portfolio volatility.",
            "News is fixed at 0.5. Missing high-yield spreads receive 0.5. Breadth uses sectors with 200 closes.",
            "The first rebalance uses the preceding calendar day as its cutoff. Later weeks use the previous session.",
            "Market and macro observations are restricted by date. Release timestamps and historical revisions are unavailable.",
            "Budget is 95% of the weekly multiplier. Actual invested weights can differ after whole-share rounding and trade limits.",
            "Period metrics start at the first close. Differences subtract displayed values. Costs are 6 bp of gross traded notional.",
        ],
    )
    (OUTPUT / "run.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("Use PYTHONHASHSEED=0 for deterministic order ties.")
    with TemporaryDirectory(prefix="gr5398-risk-") as folder:
        temp = Path(folder)
        prepare(temp)
        sys.path.insert(0, str(temp))
        run(temp)
