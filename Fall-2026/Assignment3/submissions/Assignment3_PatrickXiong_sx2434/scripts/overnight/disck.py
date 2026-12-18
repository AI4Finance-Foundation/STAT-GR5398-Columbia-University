"""Validation only. Instrument a private copy of the original function for the DISCK check."""

import argparse
import hashlib
import inspect
import json
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd
from experiments import save_csv
from followup import check_workspace, digest, fixed_masks, rows
from replay import ORDER_SEED, PLACEBO_SEED, Replay, Screen, jaccard, order_buys
from study_io import (
    HERE,
    LEDGER,
    METRICS,
    OUT,
    PLAN,
    SOURCE,
    SPLITS,
    environment,
    load_function,
    metrics,
    require,
    sha,
    verify_archive,
)

SPEC_PATH = HERE / "protocol_disck.json"
SPEC = json.loads(SPEC_PATH.read_text())
EVENT = SPEC["event"]
CLOSE = date.fromisoformat(EVENT["record_at_close"])
EFFECTIVE = date.fromisoformat(EVENT["before_open"])
PREV = tuple(EVENT["from"])
WBD = EVENT["to"]
START, END = SPLITS["val"]
C, R = SPEC["design"]["policies"]
ORDER = "random_buys"
N = SPEC["design"]["order"]["pairs"]
BATCH = SPEC["operations"]["parent_only_atomic_checkpoint"]
PATHS = OUT / "paths_disck.csv"
# One row per book. A random buy path has two paired rows.
COLUMNS = [
    "split",
    "kind",
    "policy",
    "path_id",
    "arm",
    "status",
    "error_1",
    "error_2",
    "DISCA_0408",
    "DISCK_0408",
    "WBD_0408",
    "WBD_added",
    "WBD_after_exchange",
    "WBD_open_trade",
    "original_cash_weeks",
    "converted_cash_weeks",
    *(side + "_" + m for side in ("original", "converted") for m in METRICS),
    "original_close_NAV",
    "converted_close_NAV",
    "original_nav_sha256",
    "original_fills_sha256",
    "converted_nav_sha256",
    "converted_fills_sha256",
    "original_jaccard",
    "converted_jaccard",
    "pre_event_identical",
    "max_rebuilt_error_usd",
]
CONTEXT = None


def guard():
    environment()
    verify_archive()
    require(
        (str(START), str(END)) == (SPEC["data"]["start"], SPEC["data"]["end"])
        and SPEC["data"]["split"] == "val"
        and ORDER_SEED == SPEC["design"]["order"]["seed"]
        and PLACEBO_SEED == SPEC["design"]["placebo"]["seed"]
        and N == SPEC["design"]["placebo"]["paths_per_policy"],
        "Protocol mismatch",
    )


def validation(file):
    # The two full execution logs are rebuilt locally by the execution stage.
    directory = OUT if file in ("daily_execution.csv", "trades_execution.csv") else HERE
    return [r for r in rows(directory / file) if r["split"] == "val"]


def original():
    """Use the archived metrics, never substitute values from an instrumented control."""
    records = {}

    def add(kind, policy, i, arm, source, prefix):
        key = (kind, policy, i, arm)
        require(key not in records and source["status"] == "ok", "Bad archived path")
        records[key] = {m: source[prefix + m] for m in METRICS}
        for k in ("Jaccard", "exclusions_sha256", "constrained_weeks"):
            if source.get(k):
                records[key][k] = source[k]

    for r in validation("paths_execution.csv"):
        if r["policy"] in (C, R):
            add("formal", r["policy"], -1, r["arm"], r, "")
    for r in validation("paths_order.csv"):
        for arm in "AB":
            add("order", ORDER, int(r["path_id"]), arm, r, arm + "_")
    for r in validation("paths_placebo.csv"):
        add("monthly_audit", C, int(r["path_id"]), "P", r, "P_")
    for r in validation("paths_followup.csv"):
        kind = "fixed" if r["priority"] == "fixed" else "monthly_audit"
        add(kind, r["policy"], int(r["path_id"]), "P", r, "P_")
    require(len(records) == 4 + 6 * N, "Archive incomplete")
    return records


def same(old, kind, i, keys):
    return all(float(old[kind, C, i, "P"][m]) == float(old[kind, R, i, "P"][m]) for m in keys)


def units(old):
    # Replay just the prefixes needed for monthly ties. No converted monthly portfolios.
    return {
        "formal": [("formal", policy, -1) for policy in (C, R)],
        "order": [("order", ORDER, i) for i in range(N)],
        "fixed": [("fixed", policy, i) for policy in (C, R) for i in range(N)],
        "monthly_audit": [
            ("monthly_audit", policy, i)
            for policy in (C, R)
            for i in range(N)
            if same(old, "monthly_audit", i, ["CAGR"])
        ],
    }


def convert(pos, entry, bought_at):
    """Adapted from Zeyu Gu's A2 discovery.py:19–30, cited in protocol_disck.json."""
    for ticker in PREV:
        q = pos.pop(ticker, 0)
        if not q:
            continue
        current = pos.get(WBD, 0)
        basis = entry.get(WBD, 0) * current + entry.pop(ticker) * q
        first = bought_at.pop(ticker)
        pos[WBD] = current + q
        entry[WBD] = basis / (current + q)
        bought_at[WBD] = min(first, bought_at.get(WBD, first))


def engine_code(ctx, policy):
    """Bind the event and non-mutating diagnostics at pinned points of the original loop."""
    src = inspect.getsource(ctx.engine.run_backtest)
    hooks = {
        "        opens = prices.open.loc[day]": """
        if day.date() == EFFECTIVE:
            require(not pending_stops and not cfg.stops, 'Unexpected stop')
            require(event['holdings']==pos, 'Position changed before exchange')
            before=cash
            if converted:
                convert(pos,entry,bought_at)
            require(cash==before, 'Cash changed at exchange')
            event['after']=pos.copy()""",
        "            tradeable -= {s for s, until in cooldown.items() if until > i}": """
            if converted and day.date() >= EFFECTIVE:
                tradeable.difference_update(PREV)""",
        '        curve[day] = cash + mark(day, "close")': """
        if day.date() == CLOSE:
            event['holdings']=pos.copy()
        if converted and day.date() >= EFFECTIVE:
            require(not any(t in pos for t in PREV), 'Retired position reappeared')""",
    }
    for line, hook in hooks.items():
        require(src.count(line) == 1, "Unexpected course event anchor")
        src = src.replace(line, line + hook)
    anchor = "            for sym, delta, px in sorted(orders, key=lambda o: o[1]):"
    require(src.count(anchor) == 1, "Unexpected order loop")
    # Observe cash before allocation with the same frozen routine used for remainders.
    # Leave the original course sort expression, quantities and tie behavior intact.
    if policy == C:
        code = "            plan(orders, cash, day, COURSE, logs)\n" + anchor
    elif policy == R:
        code = "            orders = plan(orders, cash, day, REM, logs)\n" + anchor
    else:
        require(policy == ORDER, "Unsupported allocation")
        code = (
            "            plan(orders, cash, day, COURSE, logs)\n"
            "            for sym, delta, px in order_buys(orders, day, pid):"
        )
    return compile(src.replace(anchor, code), "<validation exchange and audit hooks>", "exec")


def fingerprint(run):
    nav = hashlib.sha256(run.equity.to_numpy(dtype="<f8").tobytes()).hexdigest()
    fills = hashlib.sha256(run.trades.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    return nav, fills


def quantities(run):
    return [(t.date, t.symbol, t.qty, t.price, t.notional, t.reason) for t in run.trades.itertuples()]


class Context:
    def __init__(self, work):
        self.ctx = ctx = Replay(work, worker=True)
        self.archive = original()
        self.weeks = ctx.weeks["val"]
        self.prices = ctx.prices
        sessions = self.prices.sessions
        self.calendar = sessions[(sessions >= str(START)) & (sessions <= str(END))]
        require(
            self.calendar[self.calendar.get_loc(pd.Timestamp(CLOSE)) + 1].date() == EFFECTIVE
            and self.prices.open.at[pd.Timestamp(EFFECTIVE), WBD] > 0
            and self.prices.close.at[pd.Timestamp(EFFECTIVE), WBD] > 0,
            "Wrong event calendar",
        )
        require(
            sha(work / SOURCE / "portfolio/backtester.py")
            == SPEC["references"]["course_backtester_sha256"],
            "Unexpected course engine",
        )
        self.codes = {p: engine_code(ctx, p) for p in (C, R, ORDER)}
        self.alloc = load_function(
            work / PLAN, "buy_plan", math=math, COST=self.cfg().commission + self.cfg().slippage
        )
        self.groups = ctx.groups("val")
        # Old codes must be excluded in the random masks as well as at target selection.
        # Verify this is already true for this sealed eligible universe.
        require(
            all(
                not set(names).intersection(PREV)
                for d, bins in self.groups.items()
                if d >= EFFECTIVE
                for names, _ in bins
            ),
            "Retired code in placebo pool",
        )
        quotas, formal = ctx.removal_audit("val")
        require(
            [{k: str(x) for k, x in z.items()} for z in quotas] == validation("placebo_counts.csv")
            and formal == json.loads((HERE / "formal_exclusions.json").read_text())["val"],
            "Placebo quotas changed",
        )
        self.formal_nav = validation("daily_execution.csv")
        self.formal_fills = validation("trades_execution.csv")
        self.close = self.prices.close.ffill().loc[self.calendar]
        self.start_nav = self.cfg().initial_cash
        self.price_lookup = {}

    def cfg(self, prefix=False):
        return self.ctx.engine.BacktestConfig(start=START, end=CLOSE if prefix else END)

    def replay(self, policy, pid, drops, converted, prefix):
        logs, event = [], {}
        cfg = self.cfg(prefix)
        bindings = dict(
            vars(self.ctx.engine),
            event=event,
            logs=logs,
            converted=converted,
            EFFECTIVE=EFFECTIVE,
            CLOSE=CLOSE,
            PREV=PREV,
            require=require,
            convert=convert,
            plan=self.alloc,
            COURSE=C,
            REM=R,
            pid=pid,
            order_buys=order_buys,
        )
        exec(self.codes[policy], bindings)
        ctx = self.ctx
        run = bindings["run_backtest"](
            self.prices, Screen(ctx.scores, drops), ctx.params, ctx.universe, cfg
        )
        expected = [d for d in self.weeks if d <= cfg.end]
        require(
            [r["date"] for r in run.weekly_targets] == expected
            and [item["day"].date() for item in logs] == expected
            and run.equity.notna().all()
            and run.equity.index[-1].date() == cfg.end,
            "Calendar or week count changed",
        )
        if policy == R:
            planned = {(item["day"].date(), s): q for item in logs for s, q in item["planned"].items()}
            actual = {(t.date, t.symbol): t.qty for t in run.trades.itertuples()}
            require(
                actual == planned and len(actual) == len(run.trades), "Allocation differs from fills"
            )
        if converted:
            require(
                all(
                    not set(t["weights"]).intersection(PREV)
                    for t in run.weekly_targets
                    if t["date"] >= EFFECTIVE
                ),
                "Retired target",
            )
        before = event["holdings"]
        check = {}
        for t in run.trades.itertuples():
            if t.date <= CLOSE:
                check[t.symbol] = check.get(t.symbol, 0) + int(t.qty)
            elif converted:
                require(t.symbol not in PREV, "Retired fill")
        require(
            {s: q for s, q in check.items() if q} == before, "April 8 close does not match signed fills"
        )
        if not prefix:
            want = before.copy()
            if converted:
                total = sum(want.pop(t, 0) for t in PREV)
                if total:
                    want[WBD] = want.get(WBD, 0) + total
            require(event["after"] == want, "Incorrect conversion")
        return run, before, sum(int(r["cash_ratio"] < 1) for r in logs)

    def reconcile(self, run, before, converted):
        """Rebuild NAV from signed market fills plus a separate zero-cash share journal."""
        import numpy as np

        require(run.equity.index.equals(self.calendar), "Unexpected session")
        names = sorted(set(run.trades.symbol).union(PREV, [WBD]))
        col = {s: j for j, s in enumerate(names)}
        steps = np.zeros((len(self.calendar), len(names)), dtype=np.int64)
        cash = np.zeros(len(self.calendar))
        for t in run.trades.itertuples():
            k = t.date, t.symbol
            if k not in self.price_lookup:
                day = pd.Timestamp(t.date)
                self.price_lookup[k] = (
                    self.calendar.get_loc(day),
                    float(self.prices.open.at[day, t.symbol]),
                )
            i, price = self.price_lookup[k]
            signed = price * t.qty
            require(
                round(price, 4) == t.price
                and round(signed, 2) == t.notional
                and int(t.qty) == t.qty
                and t.reason == "rebalance",
                "Invalid market fill",
            )
            steps[i, col[t.symbol]] += t.qty
            cash[i] -= signed + abs(signed) * 0.0006
        if converted:
            i = self.calendar.get_loc(pd.Timestamp(EFFECTIVE))
            for sym in PREV:
                steps[i, col[sym]] -= before.get(sym, 0)
                steps[i, col[WBD]] += before.get(sym, 0)
        pos = steps.cumsum(axis=0)
        funds = self.start_nav + cash.cumsum()
        marks = self.close[names].to_numpy()
        require(
            np.all(pos >= 0) and np.min(funds) >= -1e-6 and np.all((pos == 0) | np.isfinite(marks)),
            "Invalid marked position or cash",
        )
        nav = funds + np.sum(pos * np.nan_to_num(marks), axis=1)
        error = abs(nav - run.equity.to_numpy()).max()
        require(error <= 1e-6, f"NAV differs by {error}")
        return float(error)

    def verify_formal(self, policy, arm, run):
        def matched(r):
            return r["policy"] == policy and r["arm"] == arm

        a = [(d.date().isoformat(), float(v)) for d, v in run.equity.items()]
        b = [(r["date"], float(r["equity"])) for r in self.formal_nav if matched(r)]
        require(a == b, "Archived formal NAV mismatch")
        b = [
            (
                date.fromisoformat(r["date"]),
                r["symbol"],
                int(r["qty"]),
                float(r["price"]),
                float(r["notional"]),
                r["reason"],
            )
            for r in self.formal_fills
            if matched(r)
        ]
        require(quantities(run) == b, "Archived formal trades mismatch")

    def book(self, kind, policy, i, arm):
        src = self.archive[kind, policy, i, arm]
        audit = kind == "monthly_audit"
        if kind == "fixed":
            drops = fixed_masks(self.groups, i)
            require(digest(drops) == src["exclusions_sha256"], "Original fixed masks differ")
        elif audit:
            drops = self.ctx.placebo("val", i)
            if "exclusions_sha256" in src:
                require(digest(drops) == src["exclusions_sha256"], "Original monthly masks differ")
        else:
            drops = None if arm == "A" else self.ctx.formal["val"]
        result = dict(
            split="val",
            kind=kind,
            policy=policy,
            path_id=i,
            arm=arm,
            status="ok",
            error_1="",
            error_2="",
        )
        result.update({"original_" + m: src[m] for m in METRICS})
        if arm == "P":
            score = jaccard(list(drops.values()))
            require(score == float(src["Jaccard"]), "Archived overlap mismatch")
            result["original_jaccard"] = score
            if not audit:
                result["converted_jaccard"] = score
        # The archived CSV supplies the actual comparison values. Recover the missing
        # holdings and weekly cash flags from the corresponding unmodified control.
        base, before, weeks = self.replay(policy, i, drops, False, audit)
        for sym in (*PREV, WBD):
            result[sym + "_0408"] = before.get(sym, 0)
        if audit:
            return result
        stats = metrics(base, self.ctx.turnover)
        for key in METRICS:
            require(
                stats[key] == float(src[key]), f"Archive differs for {kind}/{policy}/{i}/{arm}/{key}"
            )
        if kind == "formal":
            self.verify_formal(policy, arm, base)
            if "constrained_weeks" in src:
                require(weeks == int(src["constrained_weeks"]), "Archived constraint count mismatch")
        adjusted, check, new_weeks = self.replay(policy, i, drops, True, False)
        require(
            before == check
            and base.equity.loc[: str(CLOSE)].equals(adjusted.equity.loc[: str(CLOSE)])
            and [r for r in quantities(base) if r[0] <= CLOSE]
            == [r for r in quantities(adjusted) if r[0] <= CLOSE]
            and [r for r in base.weekly_targets if r["date"] <= CLOSE]
            == [r for r in adjusted.weekly_targets if r["date"] <= CLOSE],
            "Pre-event histories differ",
        )
        exchanged = sum(before.get(s, 0) for s in PREV)
        order = sum(
            t.qty for t in adjusted.trades.itertuples() if t.symbol == WBD and t.date == EFFECTIVE
        )
        result.update(
            WBD_added=exchanged,
            WBD_after_exchange=exchanged + before.get(WBD, 0),
            WBD_open_trade=order,
            original_cash_weeks=weeks,
            converted_cash_weeks=new_weeks,
            pre_event_identical=1,
            max_rebuilt_error_usd=max(
                self.reconcile(base, before, False), self.reconcile(adjusted, before, True)
            ),
        )
        for side, book in (("original", base), ("converted", adjusted)):
            result[side + "_close_NAV"] = float(book.equity.iloc[-1])
            result[side + "_nav_sha256"], result[side + "_fills_sha256"] = fingerprint(book)
        result.update({"converted_" + k: v for k, v in metrics(adjusted, self.ctx.turnover).items()})
        return result


def arms(kind):
    return "AB" if kind in ("order", "formal") else "P"


def init(work):
    global CONTEXT
    CONTEXT = Context(work)


def one(key):
    return [CONTEXT.book(*key, arm) for arm in arms(key[0])]


def read_checkpoint(plan):
    saved = {}
    expected = {k for jobs in plan.values() for k in jobs}
    if PATHS.exists():
        for row in rows(PATHS):
            key = row["kind"], row["policy"], int(row["path_id"])
            require(
                list(row) == COLUMNS
                and key in expected
                and row["split"] == "val"
                and row["status"] in ("ok", "failed"),
                "Bad checkpoint",
            )
            saved.setdefault(key, []).append(row)
        for k, v in saved.items():
            require(
                "".join(r["arm"] for r in v) == arms(k[0]) and len(set(r["status"] for r in v)) == 1,
                "Incomplete checkpoint unit",
            )
    return saved


def result(pool, job, key):
    errors = []
    for attempt in (1, 2):
        try:
            values = job.result()
            if errors:
                for row in values:
                    row["error_1"] = errors[0]
            return values
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            if attempt == 1:
                job = pool.submit(one, key)
    return [
        dict(
            split="val",
            kind=key[0],
            policy=key[1],
            path_id=key[2],
            arm=arm,
            status="failed",
            error_1=errors[0],
            error_2=errors[1],
        )
        for arm in arms(key[0])
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    guard()
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        require(os.environ.get(var) == "1", f"Set {var}=1 before starting Python")
    work = check_workspace(args.workspace)
    plan = units(original())
    saved = read_checkpoint(plan)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn"), initializer=init, initargs=(work,)
    ) as pool:
        for kind, keys in plan.items():
            todo = [k for k in keys if k not in saved]
            for offset in range(0, len(todo), BATCH):
                jobs = {k: pool.submit(one, k) for k in todo[offset : offset + BATCH]}
                for k, job in jobs.items():
                    saved[k] = result(pool, job, k)
                records = [r for group in plan.values() for k in group for r in saved.get(k, [])]
                save_csv(PATHS, records, COLUMNS)
                done = [saved[k][0] for k in keys if k in saved]
                failures = [r for r in done if r["status"] == "failed"]
                print(f"{kind} {len(done)}/{len(keys)} units, failed={len(failures)}", flush=True)
                if kind == "formal":
                    require(not failures, failures)
            if kind == "formal":
                require(all(saved[k][0]["status"] == "ok" for k in keys), "Formal check failed")
    require(
        sha(work / LEDGER) == json.loads((HERE / "reproduction.json").read_text())["ledger_sha256"],
        "Ledger changed",
    )
    guard()


if __name__ == "__main__":
    main()
