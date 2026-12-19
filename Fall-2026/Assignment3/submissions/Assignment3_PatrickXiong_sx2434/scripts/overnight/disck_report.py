"""Check the saved DISCK conversion records and print the validation comparison."""

from decimal import Decimal as D, ROUND_HALF_UP

from disck import (
    C,
    R,
    METRICS,
    N,
    ORDER,
    guard,
    original,
    read_checkpoint,
    same,
    units,
    validation,
)
from study_io import require

SIDES = ("original", "converted")
MEASURES = ("CAGR", "MDD", "Sharpe")
DIGITS = {"CAGR": 2, "MDD": 2, "Sharpe": 3, "Calmar": 3}
POLICIES = {C: "Course", R: "Remainders"}


def fmt(x, d=2, sign=False):
    y = D(x).quantize(D(1).scaleb(-d), rounding=ROUND_HALF_UP)
    prefix = "+" if sign and y > 0 else ""
    return prefix + str(y).replace("-", "−")


def quantiles(values):
    """Linear interpolation directly on exact decimal CSV strings."""
    vals = sorted(values)
    require(len(vals) > 0, "No data for quantile")

    def q(p):
        ix, res = divmod(p * (len(vals) - 1), 100)
        return vals[ix] if res == 0 else vals[ix] + (vals[ix + 1] - vals[ix]) * D(res) / 100

    return q(5), q(50), q(95)


def value(book, side, metric):
    return D(book[side + "_" + metric])


def pct(n, total):
    return fmt(D(n) * 100 / total, 1) + "%"


def interval(values):
    lo, med, hi = quantiles(values)

    def trim(x):
        return str(x.normalize()) if x != x.to_integral_value() else str(int(x))

    return trim(med) + " [" + trim(lo) + ", " + trim(hi) + "]"


class Comparison:
    def __init__(self):
        guard()
        self.archive = old = original()
        plan = units(old)
        saved = read_checkpoint(plan)
        require(set(saved) == {k for group in plan.values() for k in group}, "Wait for all units")
        self.retries = sum(bool(pair[0]["error_1"]) for pair in saved.values())
        self.failed = [key for key, book in saved.items() if book[0]["status"] != "ok"]
        self.books = {}
        for key, book in saved.items():
            if key in self.failed:
                continue
            for r in book:
                ident = (*key, r["arm"])
                require(
                    all(D(old[ident][m]) == D(r["original_" + m]) for m in METRICS),
                    f"Archived metric mismatch {ident}",
                )
                if r["kind"] != "monthly_audit":
                    require(
                        r["pre_event_identical"] == "1" and D(r["max_rebuilt_error_usd"]) <= D("1e-6"),
                        "Pre-event or NAV check",
                    )
                    require(
                        int(r["WBD_added"]) == int(r["DISCA_0408"]) + int(r["DISCK_0408"])
                        and int(r["WBD_after_exchange"]) == int(r["WBD_0408"]) + int(r["WBD_added"]),
                        "Share mismatch",
                    )
                    require(all(D(r["converted_" + m]).is_finite() for m in METRICS), "Missing metric")
                self.books[ident] = r
        self.weeks = len(validation("placebo_counts.csv"))
        self.official = {p: [self.books["formal", p, -1, a] for a in "AB"] for p in POLICIES}
        self.buys = [
            tuple(self.books["order", ORDER, i, a] for a in "AB")
            for i in range(N)
            if ("order", ORDER, i, "A") in self.books
        ]
        self.random = {
            p: [self.books["fixed", p, i, "P"] for i in range(N) if ("fixed", p, i, "P") in self.books]
            for p in POLICIES
        }
        self.ranks = {}
        self.width = {}
        self.counts = {}
        self.check_ownership()
        for p, pop in self.random.items():
            require(
                all(x["original_jaccard"] == x["converted_jaccard"] for x in pop),
                "Placebo assignments changed",
            )
            for side in SIDES:
                for m in (*MEASURES, "Calmar"):
                    # For MDD use the signed improvement over the same A. Larger is better.
                    a, b = [value(r, side, m) for r in self.official[p]]
                    ref = a - b if m == "MDD" else b
                    samples = [a - value(t, side, m) if m == "MDD" else value(t, side, m) for t in pop]
                    below = sum(v < ref for v in samples)
                    tied = sum(v == ref for v in samples)
                    self.ranks[p, side, m] = (
                        D(100) * (below + D(tied) / 2) / len(samples),
                        len(samples) - below,
                        len(samples),
                        tied,
                    )
        for side in SIDES:
            for m in MEASURES:
                pairs = [(value(a, side, m), value(b, side, m)) for a, b in self.buys]
                xs, ys = zip(*pairs, strict=True)
                for label, x in zip(
                    ("A", "B", "B-A"), (xs, ys, [b - a for a, b in pairs]), strict=True
                ):
                    lo, _, hi = quantiles(x)
                    self.width[side, m, label] = (lo, hi, hi - lo)

    def check_ownership(self):
        for kind in ("fixed", "monthly_audit"):
            for rule, fields in (("six", METRICS), ("three", MEASURES), ("CAGR", ("CAGR",))):
                ids = [i for i in range(N) if same(self.archive, kind, i, fields)]
                holdings = []
                for i in ids:
                    require(all((kind, p, i, "P") in self.books for p in POLICIES), "Missing holdings")
                    holdings.append(
                        tuple(int(self.books[kind, p, i, "P"]["DISCK_0408"]) for p in POLICIES)
                    )
                self.counts[kind, rule] = dict(
                    total=len(ids),
                    empty=sum(x == y == 0 for x, y in holdings),
                    course=sum(x > 0 for x, _ in holdings),
                    rem=sum(y > 0 for _, y in holdings),
                    different=sum(x != y for x, y in holdings),
                    exceptions=[i for i, (x, y) in zip(ids, holdings, strict=True) if x or y],
                )
        pairs = [
            (self.books["fixed", C, i, "P"], self.books["fixed", R, i, "P"])
            for i in range(N)
            if all(("fixed", p, i, "P") in self.books for p in POLICIES)
        ]
        self.identical = sum(
            all(x["original_" + k] == y["original_" + k] for k in ("nav_sha256", "fills_sha256"))
            for x, y in pairs
        )
        self.different_owner = sum(x["DISCK_0408"] != y["DISCK_0408"] for x, y in pairs)

    def formal(self, p, side, m):
        a, b = [value(t, side, m) for t in self.official[p]]
        return a, b, b - a

    def rank_text(self, p, side, m):
        rank, reach, n, _ = self.ranks[p, side, m]
        return "P" + fmt(rank, 1) + " / " + pct(reach, n)

    def table(self):
        lines = [
            "|Validation|Original|Converted|",
            "|---|---:|---:|",
        ]

        def add(label, values):
            lines.append("|" + label + "|" + "|".join(values) + "|")

        for p, title in POLICIES.items():
            for m in MEASURES:
                d = DIGITS[m]

                def show(s):
                    a, b, gap = self.formal(p, s, m)
                    if m == "Sharpe":
                        return f"{fmt(a, d)} / {fmt(b, d)} / {fmt(gap, d, True)}"
                    return f"{fmt(a, d)}% / {fmt(b, d)}% / {fmt(gap, d, True)} pp"

                add(
                    f"**{title}** · {m} (A / B / B−A)",
                    [show(s) for s in SIDES],
                )
            add(
                f"{title} · Cash shortfall weeks A / B",
                [" / ".join(t[s + "_cash_weeks"] for t in self.official[p]) for s in SIDES],
            )
            for m in (*MEASURES, "Calmar"):
                label = "MDD improvement" if m == "MDD" else m
                add(
                    f"{title} · Random exclusions, {label} (B percentile / share ≥ B)",
                    [self.rank_text(p, s, m) for s in SIDES],
                )
            add(
                f"{title} · Random exclusions, cash shortfall weeks, median [P5, P95]",
                [interval([value(t, s, "cash_weeks") for t in self.random[p]]) for s in SIDES],
            )
        for m in MEASURES:
            unit = "" if m == "Sharpe" else " (pp)"
            add(
                f"**Random buy order** · {m} P5–P95 width{unit} A / B / B−A",
                [
                    " / ".join(fmt(self.width[s, m, k][2], DIGITS[m] + 2) for k in ("A", "B", "B-A"))
                    for s in SIDES
                ],
            )
        add(
            "Random buy order · Cash shortfall weeks, median [P5, P95] A / B",
            [
                " / ".join(
                    interval([value(pair[i], s, "cash_weeks") for pair in self.buys]) for i in (0, 1)
                )
                for s in SIDES
            ],
        )
        return "\n".join(lines)

    def check_consistency(self):
        first = self.official[C]
        require(
            all(
                arm["converted_nav_sha256"] == self.official[R][i]["converted_nav_sha256"]
                and arm["converted_fills_sha256"] == self.official[R][i]["converted_fills_sha256"]
                for i, arm in enumerate(first)
            ),
            "Allocation equivalence needs review",
        )
        require(
            all(
                len({r[s + "_cash_weeks"] for data in self.official.values() for r in data}) == 1
                for s in SIDES
            ),
            "Check separate cash counts",
        )
        require(
            all(
                value(book, "converted", m) == value(first[i], "converted", m)
                for pair in self.buys
                for i, book in enumerate(pair)
                for m in MEASURES
            ),
            "Review buy priority spread",
        )
        require(
            not self.failed and len(self.buys) == N and all(len(v) == N for v in self.random.values()),
            "Check denominators",
        )


def main():
    comparison = Comparison()
    comparison.check_consistency()
    print(comparison.table())
    for (kind, rule), counts in comparison.counts.items():
        print(kind, rule, counts)
    print(f"Identical paths: {comparison.identical}, different DISCK holdings: {comparison.different_owner}")


if __name__ == "__main__":
    main()
