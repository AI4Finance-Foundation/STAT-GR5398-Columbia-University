"""Replay frozen course predictions and exclusions. No entry points from the K study."""
import hashlib
import inspect
import json
import math
from datetime import date, timedelta
from itertools import pairwise

from study_io import (COMMON, PLAN, PROTOCOL, SPLITS, activate, differences,
                      load_function, metrics, require)

PLACEBO_SEED = PROTOCOL["experiments"]["3"]["seed"]
ORDER_SEED = PROTOCOL["experiments"]["2"]["seed"]


def priority(seed, path_id, time_key, ticker):
    return hashlib.sha256(f"{seed}:{path_id}:{time_key}:{ticker}".encode()).hexdigest()


def ordered(items, key):
    scores = [(key(item), item) for item in items]
    require(len({k for k, _ in scores}) == len(scores), "Duplicate ticker or SHA-256 collision")
    return [item for _, item in sorted(scores, key=lambda pair: pair[0])]


def order_buys(orders, day, path_id):
    sells = sorted((o for o in orders if o[1] < 0), key=lambda o: o[1])
    buys = (o for o in orders if o[1] > 0)
    key = day.date().isoformat()
    return sells + ordered(buys, lambda o: priority(ORDER_SEED, path_id, key, o[0]))


def jaccard(weeks):
    return math.fsum(len(a & b) / len(a | b) if a or b else 1.0
                     for a, b in pairwise(weeks)) / (len(weeks) - 1)


class Screen:
    def __init__(self, scores, drops):
        self.scores, self.drops = scores, drops

    def get(self, day):
        preds = self.scores.get(day)
        self.cutoff = self.scores.cutoff
        require(self.cutoff < day, "Scores not lagged")
        if self.drops is None:
            return preds
        removed = self.drops[day]
        return tuple(item for item in preds if item.symbol not in removed)


class Replay:
    """One process-local context. All portfolio state is fresh on each invocation."""
    def __init__(self, work, *, worker=False):
        self.work = activate(work, need_baseline=True, worker=worker)
        from portfolio import backtester as engine
        from selection import MonthlyScores
        from selection.config import load
        import pandas as pd
        self.engine = engine
        _, opts, self.params, self.prices, _, self.universe = load("selection/configs/growth.json")
        require(opts.inference_mode == "mixed-alpha" and self.params.picks_per_bucket == {"growth_tech": 10},
                "Unexpected selection config")
        self.scores = MonthlyScores()
        self.turnover = load_function(self.work / COMMON, "turnover")
        self.baseline = json.loads((self.work / "baseline.json").read_text())["baseline"]
        raw = json.loads((self.work / "formal_drops.json").read_text())
        self.formal = {s: {date.fromisoformat(d): frozenset(v) for d, v in raw[s].items()}
                       for s in SPLITS}
        self.weeks = {}
        self.strata = {}
        for split, (start, end) in SPLITS.items():
            sessions = self.prices.sessions
            dates = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= pd.Timestamp(end))]
            self.weeks[split] = [day.date() for i, day in enumerate(dates)
                                 if not i or day.isocalendar()[:2] != dates[i-1].isocalendar()[:2]]
            require(self.weeks[split] == list(self.formal[split])
                    and len(dates) == self.baseline[split]["A"]["sessions"],
                    f"{split} mismatch in sessions or formal weekly masks")
        # The course function is called unmodified for course mode, including every placebo.
        # Alternatives alter only the expression providing the sequence of executable orders.
        source = inspect.getsource(engine.run_backtest)
        anchor = "for sym, delta, px in sorted(orders, key=lambda o: o[1]):"
        require(source.count(anchor) == 1, "Unexpected execution loop")
        self.code = compile(source.replace(anchor, "for sym, delta, px in execute(orders, cash, day):"),
                            "<course backtester with execution hook>", "exec")

    def run(self, split, removed, policy="course", path_id=None):
        start, end = SPLITS[split]
        cfg = self.engine.BacktestConfig(start=start, end=end)
        engine = self.engine.run_backtest
        logs = []
        if policy != "course":
            if policy == "order":
                require(0 <= path_id < 500, "Missing paired path ID")

                def execute(orders, cash, day):
                    return order_buys(orders, day, path_id)
            else:
                require(policy in ("pro_rata_floor", "pro_rata_remainders"), policy)
                plan = load_function(self.work / PLAN, "buy_plan", math=math, COST=cfg.commission + cfg.slippage)

                def execute(orders, cash, day):
                    adjusted = plan(orders, cash, day, policy, logs)
                    return sorted(adjusted, key=lambda o: o[1])

            bindings = dict(vars(self.engine), execute=execute)
            exec(self.code, bindings)
            engine = bindings["run_backtest"]
        run = engine(self.prices, Screen(self.scores, removed), self.params, self.universe, cfg)
        if logs:
            planned = {(row["day"].date(), sym): qty for row in logs for sym, qty in row["planned"].items()}
            actual = {(t.date, t.symbol): t.qty for t in run.trades.itertuples()}
            require(len(actual) == len(run.trades) and planned == actual, "Allocation differs from fills")
        require([w["date"] for w in run.weekly_targets] == self.weeks[split]
                and run.equity.index[0].date() == start and run.equity.index[-1].date() == end
                and run.equity.notna().all(), "Invalid backtest period or NAV")
        return run, metrics(run, self.turnover), sum(row["cash_ratio"] < 1 for row in logs)

    def groups(self, split):
        """Original ranking before any valuation screen, with course eligibility."""
        if split in self.strata:
            return self.strata[split]
        from pandas import Timestamp
        groups = {}
        for i, day in enumerate(self.weeks[split]):
            # On the very first session run_backtest uses yesterday for membership.
            prev = day - timedelta(days=1)
            membership_day = self.prices.last_session_on_or_before(prev) if i else prev
            members = self.universe.members_at(membership_day)
            opens = self.prices.open.loc[Timestamp(day)]
            candidates = [p for p in self.scores.get(day)
                          if p.bucket == "growth_tech" and p.symbol in members
                          and p.symbol not in self.params.blacklist
                          and math.isfinite(float(opens.get(p.symbol, math.nan)))]
            ranked = [r.symbol for r in sorted(candidates, key=lambda r: r.rank_score, reverse=True)]
            require(len(set(ranked)) == len(ranked) and self.scores.cutoff < day,
                    f"Invalid candidates on {day}")
            removed = self.formal[split][day]
            groups[day] = [(names, len(removed.intersection(names)))
                           for names in (ranked[:10], ranked[10:20], ranked[20:])]
        self.strata[split] = groups
        return groups

    def removal_audit(self, split):
        formal = self.formal[split]
        eligible = []
        rows = []
        for day, groups in self.groups(split).items():
            drop = formal[day].intersection(t for names, _ in groups for t in names)
            require(len(drop) == sum(k for _, k in groups), f"Incorrect matched count on {day}")
            eligible.append(drop)
            row = dict(split=split, date=day, formal_drops=len(formal[day]), eligible_drops=len(drop))
            for label, (names, k) in zip(("1_10", "11_20", "21_plus"), groups, strict=True):
                row[f"n_{label}"], row[f"k_{label}"] = len(names), k
            rows.append(row)
        return rows, dict(Jaccard=jaccard(eligible), raw_Jaccard=jaccard(list(formal.values())),
                          weeks=len(rows), raw_drops=sum(map(len, formal.values())),
                          eligible_drops=sum(map(len, eligible)))

    def placebo(self, split, path_id):
        drops, cache = {}, {}
        for day, groups in self.groups(split).items():
            month = day.isoformat()[:7]
            def score(ticker):
                key = (month, ticker)
                if key not in cache:
                    cache[key] = priority(PLACEBO_SEED, path_id, month, ticker)
                return cache[key]
            chosen = set()
            for names, k in groups:
                if k:
                    chosen.update(ordered(names, score)[:k])
                require(len(chosen.intersection(names)) == k, f"Stratum mismatch on {day}")
            drops[day] = chosen
        return drops

    def path(self, experiment, split, path_id):
        require(split in SPLITS and 0 <= path_id < 500, "Invalid path")
        if experiment == "placebo":
            drops = self.placebo(split, path_id)
            a = self.baseline[split]["A"]
            _, other, _ = self.run(split, drops)
            extra = {"Jaccard": jaccard(list(drops.values()))}
            arm = "P"
        elif experiment == "order":
            _, a, _ = self.run(split, None, "order", path_id)
            _, other, _ = self.run(split, self.formal[split], "order", path_id)
            extra, arm = {}, "B"
        else:
            raise ValueError(experiment)
        return {**{f"A_{m}": a[m] for m in other}, **{f"{arm}_{m}": v for m, v in other.items()},
                **differences(other, a), **extra}
