"""Typeset and audit saved A2 and overnight results. No portfolio code is imported."""
import argparse
import csv
import json
from collections import defaultdict
from datetime import date
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
ON = ROOT / "scripts/overnight"
COURSE = "course"
REM = "pro_rata_remainders"
AUDIT = []
DEFS = {}
SPLITS = ("dev", "val")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (TABLES / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def one(rows, **keys):
    result, = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    return result


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fmt(x, digits=2, sign=False, thousands=False):
    v = D(x).quantize(D(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return ("+" if sign and v > 0 else "") + (f"{v:,f}" if thousands else str(v))


def tex(value):
    s = str(value)
    return ("$" + s[0] + "$" + s[1:]) if s.startswith(("+", "-")) else s


def row(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def table(name, lines):
    (TABLES / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def record(where, key, measure, source, operation, raw, printed, unit=""):
    AUDIT.append(dict(location=where, case=key, quantity=measure, unit=unit, csv=source,
                      row_or_calculation=operation, raw=str(raw), displayed=str(printed)))


def define(name, value):
    check(name not in DEFS, name)
    DEFS[name] = str(value)


def quantile(values, pct):
    ordered = sorted(values)
    left, r = divmod((len(ordered) - 1) * pct, 100)
    if not r:
        return ordered[left]
    return ordered[left] + (ordered[left + 1] - ordered[left]) * r / 100


def interval(lo, hi):
    return r"[" + tex(lo) + r",\," + tex(hi) + "]"


def samples_ok(rows, n):
    check(len(rows) == n and {int(r["path_id"]) for r in rows} == set(range(n))
          and all(r["status"] == "ok" for r in rows), "Incomplete or duplicate path IDs")


def bootstrap():
    data = read(TABLES / "paired_bootstrap.csv")
    published = read(TABLES / "changes.csv")
    level, = [k[2:] for k in data[0] if k.startswith("lo") and k[2:].isdigit()]
    check("hi" + level in data[0], "Bootstrap interval columns")
    define("BootLevel", level + r"\%")
    record("7.2", "dev + val", "confidence", "tables/paired_bootstrap.csv",
           "lo and hi column suffix", level, level, "%")
    lines = []
    for split in SPLITS:
        d = one(published, split=split)
        for metric, key, digits in (("CAGR", "cagr_pp", 2), ("Sharpe", "sharpe_change", 3)):
            r = one(data, split=split, metric=metric)
            check(D(d[key]) == D(r["course_delta"]), (split, metric))
            values = []
            for field in ("course_delta", "lo95", "hi95"):
                s = fmt(r[field], digits, sign=True)
                values.append(s)
                record("7.2", split, metric + " " + field, "tables/paired_bootstrap.csv",
                       f"{split} / {metric} / {field}", r[field], s, r["unit"])
            lines.append(row(split.title() + "." if metric == "CAGR" else "",
                             metric + (" (pp)" if metric == "CAGR" else ""),
                             tex(values[0]), interval(*values[1:])))
    for field, key in (("block", "BlockSize"), ("draws", "DrawCount"), ("seed", "BootSeed")):
        value, = {r[field] for r in data}
        s = fmt(value, 0, thousands=field == "draws")
        define(key, s)
        record("7.2", "dev + val", field, "tables/paired_bootstrap.csv", field, value, s)
    table("bootstrap", lines)


def nvda(output):
    cases = output / "formal/cases"
    a, b = "nvda_episode_equity.csv", "one_week_exemption_equity.csv"
    episode, week = read(cases / a), read(cases / b)
    check([(r[""], r["frozen"]) for r in episode] == [(r[""], r["frozen"]) for r in week],
          "Mismatched NVDA windows")
    for key, r in (("NVStart", episode[0]), ("NVEnd", episode[-1])):
        define(key, r[""])
        record("7.4", "NVDA", key, "formal/cases/" + a, "first/last session", r[""], r[""])
    frozen = D(episode[-1]["frozen"])
    lines = []
    for label, source, path, key in [
        ("Exclude", a, episode, "frozen"),
        ("Allow for one week", b, week, "NVDA"),
        ("Allow throughout episode", a, episode, "exempt_NVDA_first_episode")
    ]:
        val = D(path[-1][key])
        gap = (val - frozen) * 100 / frozen
        check(abs(gap) < 1, "NVDA exemption gap")
        usd = fmt(val, thousands=True)
        change = fmt(gap, sign=True)
        src = "formal/cases/" + source
        record("7.4", label, "ending NAV", src, path[-1][""] + " / " + key, val, usd, "USD")
        record("7.4", label, "relative gap", src, "100 * (ending NAV / frozen - 1)", gap, change, "%")
        lines.append(row(label, r"\$" + usd, tex(change) + r"\%"))
    table("nvda", lines)


def weighted(output):
    base = output / "extension/anet"
    cases = read(base / "val_counterfactuals.csv")
    old_week = read(TABLES / "anet_week.csv")
    lines = []
    for label, key in [("ANET", "anet_week_pnl"), ("Portfolio", "portfolio_week_pnl")]:
        results = []
        for policy in (COURSE, "June6_ANET_first_buy"):
            gap = D(one(cases, execution=policy, arm="all")[key]) - D(
                one(cases, execution=policy, arm="baseline")[key])
            if policy == COURSE:
                check(abs(D(one(old_week, item=label)["gap_usd"]) - gap) < D("1e-8"), label)
            s = fmt(gap, sign=True)
            results.append(tex(s))
            record("Table 17", policy, label, "extension/anet/val_counterfactuals.csv",
                   policy + " / all minus baseline / " + key, gap, s, "USD")
        lines.append(row(label, *results))
    table("anet_priority", lines)
    vals = read(base / "val_comparison.csv")
    starts = read(base / "execution_gap_by_start.csv")
    level, = [k[2:-3] for k in vals[0] if k.startswith("lo") and k.endswith("_pp")]
    check("hi" + level + "_pp" in vals[0], "ANET interval columns")
    define("WeightedLevel", level + r"\%")
    record("Table 18", "weighted", "confidence", "extension/anet/val_comparison.csv",
           "lo and hi columns for gap_pp", level, level, "%")
    lines = []
    for name, policy in [("Course", COURSE), ("Floor", "pro_rata_floor"), ("Remainders", REM)]:
        r = one(vals, policy=policy)
        s = one(starts, policy=policy)
        check(D(s["first_close_gap_pp"]) == D(r["gap_pp"])
              and fmt(r["portfolio_delta_usd"]) == fmt(s["ending_gap_usd"]), policy)
        cells = []
        for field in ("gap_pp", "lo90_pp", "hi90_pp", "initial_capital_gap_pp", "portfolio_delta_usd"):
            cash = field == "initial_capital_gap_pp"
            dollars = field == "portfolio_delta_usd"
            f = "execution_gap_by_start.csv" if cash else "val_comparison.csv"
            value = (s if cash else r)[field]
            displayed = fmt(value, 2 if dollars else 3, sign=True, thousands=dollars)
            cells.append(displayed)
            record("Table 18", policy, field, "extension/anet/" + f,
                   policy + " / " + field, value, displayed, "USD" if dollars else "pp")
        lines.append(row(name, tex(cells[0]), interval(*cells[1:3]), tex(cells[3]), tex(cells[4])))
    table("policies", lines)


def exchange(output, data):
    src = "paths_disck.csv"
    formal = {arm: one(data, kind="formal", policy=COURSE, arm=arm) for arm in "AB"}
    stale = read(output / "extension/anet/disck_unpriced.csv")
    first = min(r["day"] for r in stale if r["no_tradable_open"] == "True")
    dates = [r[""] for r in read(output / "formal/val_A_selection_equity.csv")]
    prior = dates[dates.index(first) - 1]
    event = json.loads((ON / "protocol_disck.json").read_text())["event"]
    check((prior, first) == (event["record_at_close"], event["before_open"]), "Event dates")
    for name, value, source, method in [
        ("FinalQuote", prior, "formal/val_A_selection_equity.csv", "session before first untradable open"),
        ("FirstWBD", first, "extension/anet/disck_unpriced.csv", "first untradable DISCK open")
    ]:
        s = date.fromisoformat(value).strftime("%B %-d, %Y")
        define(name, s)
        record("7.5", "DISCK", name, source, method, value, s)
    for arm, r in formal.items():
        shares = r["DISCK_0408"]
        check(r["DISCA_0408"] == "0" and shares == r["WBD_added"]
              and int(r["WBD_after_exchange"]) == int(r["WBD_0408"]) + int(shares), "WBD journal")
        define("Disck" + arm, shares)
        record("7.5", arm, "DISCK shares", src, "formal/course/" + arm + " / DISCK_0408", shares, shares)
    ratio, = {D(r["WBD_added"]) / D(r["DISCK_0408"]) for r in formal.values()}
    check(ratio == D(event["exchange_ratio"]), "Conversion ratio")
    define("ExchangeRatio", str(ratio) + r"\!:\!1")
    record("7.5", "A and B", "shares added per DISCK", src, "WBD_added / DISCK_0408", ratio, str(ratio)+":1")
    weeks, = {r["original_cash_weeks"] for r in formal.values()}
    define("CashWeeks", weeks)
    orders = {a: {r["path_id"]: r for r in data if r["kind"] == "order" and r["arm"] == a}
              for a in "AB"}
    n = len(orders["A"])
    check(n == json.loads((ON / "protocol_disck.json").read_text())["design"]["order"]["pairs"],
          "Paired buy order count")
    for arm in "AB":
        samples_ok([r for r in data if r["kind"] == "order" and r["arm"] == arm], n)
    define("OrderPairs", n)
    record("7.5", "order", "matched pairs", src, "pair A and B by path_id", n, n)
    widths = []
    lines = []
    for label, side in (("Course", "original"), ("WBD", "converted")):
        gaps = [D(orders["B"][i][side + "_CAGR"]) - D(orders["A"][i][side + "_CAGR"])
                for i in orders["A"]]
        width = quantile(gaps, 95) - quantile(gaps, 5)
        w = fmt(width)
        widths.append(w)
        record("Table 19", label, "random buy width", src, side + " / order / P95(B-A) - P5(B-A)", width, w, "pp")
        for arm, r in formal.items():
            cells = []
            for key, digits, unit in [("CAGR", 2, "%"), ("MDD", 2, "%"), ("Sharpe", 3, "ratio"),
                                      ("cash_weeks", 0, "weeks")]:
                value = r[side + "_" + key]
                s = fmt(value, digits)
                cells.append(tex(s))
                record("Table 19", f"{label} {arm}", key, src,
                       f"formal/course/{arm} / {side}_{key}", value, s, unit)
            lines.append(row(label + " " + arm, *cells))
    lines.append(r"\midrule")
    lines.append(row(r"\multicolumn{3}{l}{Buy-order width (pp), course to WBD}",
                     r"\multicolumn{2}{r}{" + widths[0] + r" $\to$ " + widths[1] + "}"))
    table("conversion", lines)
    return formal


METRICS = {
    "CAGR": ("CAGR", 2, "%"),
    "MDD_improvement": ("MDD gain", 2, "pp"),
    "Sharpe": ("Sharpe", 3, "ratio"),
    "Calmar": ("Calmar", 3, "ratio"),
    "annual_turnover": ("Turnover", 2, "NAV/yr"),
    "Jaccard": ("Jaccard", 4, "fraction")
}


def distribution(split, priority, policy, event, metric, b, samples, source, location):
    hits = sum(x >= b for x in samples)
    n = len(samples)
    stat = dict(split=split, priority=priority, policy=policy, exchange=event, metric=metric,
                n=n, B=b, median=quantile(samples, 50), q05=quantile(samples, 5),
                q95=quantile(samples, 95), at_least_B=hits, rate_pct=D(hits) * 100 / n)
    _, decimals, unit = METRICS[metric]
    case = " / ".join((split, priority, policy, event))
    for field in ("B", "median", "q05", "q95", "at_least_B", "rate_pct"):
        places = {"rate_pct": 1, "at_least_B": 0}.get(field, decimals)
        label = {"rate_pct": "%", "at_least_B": "paths"}.get(field, unit)
        value = stat[field]
        shown = fmt(value, places)
        operation = {"at_least_B": "count(x >= B)", "rate_pct": f"100 * {hits} / {n}"}.get(field, field)
        where = location
        if event == "WBD":
            where = {"B": "Table 20 / Fig. 7", "at_least_B": "Table 20 / README",
                     "rate_pct": "Abstract / Table 20 / README"}.get(field, "Table 20")
        record(where, case, metric + " " + field, source, operation, value, shown, label)
    return stat


def lines_for(r, count=False):
    digits = METRICS[r["metric"]][1]
    b, med, lo, hi = (fmt(r[k], digits) for k in ("B", "median", "q05", "q95"))
    frequency = fmt(r["rate_pct"], 1) + r"\%"
    if count:
        frequency = f"{r['at_least_B']}/{r['n']} (" + frequency + ")"
    return [tex(b), tex(med), interval(lo, hi), frequency]


def random_exclusions(data, formal):
    summary = read(ON / "table_followup.csv")
    execution = read(ON / "paths_execution.csv")
    groups = defaultdict(list)
    for r in read(ON / "paths_followup.csv"):
        groups[r["split"], r["priority"], r["policy"]].append(r)
    for r in read(ON / "paths_placebo.csv"):
        groups[r["split"], "monthly", COURSE].append(r)
    n, = {int(r[p + "_n"]) for r in summary for p in (COURSE, REM)}
    define("NumPaths", n)
    record("7.6 / Appendix B", "all", "paths per cell", "table_followup.csv",
           "course_n and pro_rata_remainders_n, verified against unique IDs", n, n)
    quota = read(ON / "placebo_counts.csv")
    check(all(sum(int(r[k]) for k in r if k.startswith("k_")) == int(r["eligible_drops"]) for r in quota),
          "Rank quotas")
    bands = [k[2:].replace("_plus", "+").replace("_", "--") for k in quota[0] if k.startswith("k_")]
    define("RankBands", ", ".join(bands[:-1]) + " and " + bands[-1])
    record("7.6", "rank strata", "eligible ranks", "placebo_counts.csv", "k_* column names",
           ", ".join(bands), DEFS["RankBands"])
    stats = {}
    for (split, mode, policy), paths in groups.items():
        samples_ok(paths, n)
        refs = {arm: one(execution, split=split, policy=policy, arm=arm) for arm in "AB"}
        file = "paths_placebo.csv" if (mode, policy) == ("monthly", COURSE) else "paths_followup.csv"
        check(all(D(x["A_MDD"]) == D(refs["A"]["MDD"]) for x in paths), "A control")
        for metric in METRICS:
            expected = one(summary, split=split, priority=mode, metric=metric)
            def ref(field):
                return D(expected[policy + "_" + field])
            if metric == "MDD_improvement":
                b = D(refs["A"]["MDD"]) - D(refs["B"]["MDD"])
                x = [D(r["A_MDD"]) - D(r["P_MDD"]) for r in paths]
            elif metric == "Jaccard":
                b, = {D(r["B_Jaccard"]) for r in groups[split, "fixed", policy]}
                x = [D(r["Jaccard"]) for r in paths]
            else:
                b = D(refs["B"][metric])
                x = [D(r["P_" + metric]) for r in paths]
            key = (split, mode, policy, metric)
            where = "Appendix B"
            if (mode, policy) == ("fixed", COURSE) and metric in ("CAGR", "MDD_improvement"):
                where = "Table 20 / Appendix B"
            rec = distribution(split, mode, policy, "original", metric, b, x,
                               "table_followup.csv + " + file + " + paths_execution.csv", where)
            for name in ("B", "median", "q05", "q95", "at_least_B"):
                check(abs(rec[name] - ref(name)) < D("1e-10"), (key, name))
            check(ref("failed") == 0 and ref("conditional_placebo_exceedance_rate") * 100 == rec["rate_pct"], key)
            stats[key] = rec
    for split in SPLITS:
        z = stats[split, "fixed", COURSE, "Jaccard"]
        check(z["B"] > z["q95"], "Stability comparison changed")
        for label, item in (("B", "B"), ("Med", "median")):
            define("Overlap" + split.title() + label, fmt(z[item], 4))
        aux = []
        for mode in ("fixed", "monthly"):
            if aux:
                aux.append(r"\midrule")
            for idx, (metric, (label, digits, unit)) in enumerate(METRICS.items()):
                cells = []
                for policy in (COURSE, REM):
                    cells.extend(lines_for(stats[split, mode, policy, metric]))
                aux.append(row(mode.title() if not idx else "", label, *cells))
        table("matrix_" + split, aux)
    converted = [r for r in data if r["kind"] == "fixed" and r["policy"] == COURSE]
    samples_ok(converted, n)
    prior = {r["path_id"]: r for r in groups["val", "fixed", COURSE]}
    check(all(r["original_jaccard"] == r["converted_jaccard"] and
              all(D(r["original_" + k]) == D(prior[r["path_id"]]["P_" + k]) for k in ("CAGR", "MDD"))
              for r in converted), "Paired exclusions changed")
    a = D(formal["A"]["converted_MDD"])
    for metric in ("CAGR", "MDD_improvement"):
        def value(r):
            return D(r["converted_CAGR"]) if metric == "CAGR" else a - D(r["converted_MDD"])
        stats["WBD", "fixed", COURSE, metric] = distribution(
            "val", "fixed", COURSE, "WBD", metric, value(formal["B"]), [value(r) for r in converted],
            "paths_disck.csv", "Abstract / Table 20 / Fig. 7 / README")
    lines = []
    names = {"dev": "Development, course", "val": "Validation, course", "WBD": "Validation, WBD"}
    for key, label in names.items():
        if lines:
            lines.append(r"\midrule")
        for metric, short, title in [("CAGR", "Growth", r"CAGR (\%)"), ("MDD_improvement", "Risk", "MDD gain (pp)")]:
            z = stats[key, "fixed", COURSE, metric]
            define(("WBD" if key == "WBD" else key.title()) + short, fmt(z["rate_pct"], 1) + r"\%")
            lines.append(row(label if metric == "CAGR" else "", title, *lines_for(z, count=True)))
    table("exclusions", lines)
    write_csv("exclusions.csv", list(stats.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Assignment2_sx2434_jx2687/output")
    args = parser.parse_args()
    output = args.output
    bootstrap()
    nvda(output)
    weighted(output)
    records = read(ON / "paths_disck.csv")
    check(all(r["split"] == "val" and r["status"] == "ok" for r in records), "DISCK paths")
    formal = exchange(output, records)
    random_exclusions(records, formal)
    table("evidence_values", [r"\newcommand{\ev" + k + "}{" + v + "}" for k, v in DEFS.items()])
    write_csv("number_check.csv", AUDIT)
    print(f"Generated {len(AUDIT)} source-to-display entries.")


if __name__ == "__main__":
    main()
