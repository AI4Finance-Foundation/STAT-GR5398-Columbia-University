"""Match the new result rows against the final PDF and the saved table inputs."""
import argparse
from decimal import Decimal as D
import unicodedata

import pypdfium2 as pdfium

from generate_tables import METRICS, ON, REM, ROOT, TABLES, check, fmt, one, read, write_csv


def normalize(s):
    s = unicodedata.normalize("NFKC", s).replace("\ufffe", "").replace("’", "'")
    return "".join(s.replace("−", "-").replace("–", "--").split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf")
    args = parser.parse_args()
    doc = pdfium.PdfDocument(args.pdf)
    pages = {}
    for n, page in enumerate(doc, 1):
        text = page.get_textpage()
        pages[n] = normalize(text.get_text_range())
        text.close()
    doc.close()
    audit = read(TABLES / "number_check.csv")
    notes = (ROOT / "README.md").read_text()

    def page_of(heading):
        n, = [i for i, s in pages.items() if normalize(heading) in s]
        return n

    def expect(n, *terms):
        text = "".join(map(str, terms))
        check(normalize(text) in pages[n], f"Page {n} is missing {text!r}")

    def dwhere(loc, key, field):
        return one(audit, location=loc, case=key, quantity=field)["displayed"]

    intro = page_of("1 Abstract")
    boot = page_of("Paired circular block bootstrap")
    nv = page_of("7.4 Case study")
    orders = page_of("7.5 Execution and an untradable holding")
    random = page_of("7.6 Is it valuation?")
    appendix = page_of("Appendix B Random exclusions")
    targets = {"7.2": boot, "7.4": nv, "Table 17": orders, "Table 18": orders,
               "7.5": orders, "Table 19": orders, "7.6": random}
    for split, title in (("dev", "Dev."), ("val", "Val.")):
        line = [title]
        for measure, name in (("CAGR", "CAGR (pp)"), ("Sharpe", "Sharpe")):
            gap, low, high = [dwhere("7.2", split, measure + " " + k)
                              for k in ("course_delta", "lo95", "hi95")]
            line.extend([name, gap, "[", low, ",", high, "]"])
        expect(boot, *line)
    expect(boot, dwhere("7.2", "dev + val", "confidence") + "% interval")
    for k in ("block", "draws", "seed"):
        v = dwhere("7.2", "dev + val", k)
        expect(boot, v)
        check(v in notes, k)
    for k in ("NVStart", "NVEnd"):
        expect(nv, dwhere("7.4", "NVDA", k))
    for key in ("Exclude", "Allow for one week", "Allow throughout episode"):
        expect(nv, key, "$", dwhere("7.4", key, "ending NAV"), dwhere("7.4", key, "relative gap"), "%")
    expect(nv, "under 1%")
    for name in ("ANET", "Portfolio"):
        expect(orders, name, dwhere("Table 17", "course", name),
               dwhere("Table 17", "June6_ANET_first_buy", name))
    expect(orders, dwhere("Table 18", "weighted", "confidence") + "% interval")
    for key, label in (("course", "Course"), ("pro_rata_floor", "Floor"), (REM, "Remainders")):
        gap, lo, hi, initial, usd = [dwhere("Table 18", key, field)
                                     for field in ("gap_pp", "lo90_pp", "hi90_pp",
                                                   "initial_capital_gap_pp", "portfolio_delta_usd")]
        expect(orders, label, gap, "[", lo, ",", hi, "]", initial, usd)
    for r in audit:
        if r["location"] == "7.5":
            expect(orders, r["displayed"])
    for label in ("Course A", "Course B", "WBD A", "WBD B"):
        expect(orders, label, *(dwhere("Table 19", label, m)
                                 for m in ("CAGR", "MDD", "Sharpe", "cash_weeks")))
    spans = [dwhere("Table 19", k, "random buy width") for k in ("Course", "WBD")]
    expect(orders, spans[0], "→", spans[1])
    check(f"from {spans[0]} to {spans[1]}" in notes, "README order spread")
    expect(random, dwhere("7.6", "rank strata", "eligible ranks").replace("--", "–"))
    n = dwhere("7.6 / Appendix B", "all", "paths per cell")
    expect(random, n, "random paths")
    expect(appendix, n, "complete paths")

    stats = read(TABLES / "exclusions.csv")
    for split, table in (("dev", "Table B1."), ("val", "Table B2.")):
        segment = pages[appendix].split(normalize(table), 1)[1].split("TableB2.", 1)[0]
        for mode in ("fixed", "monthly"):
            line = [mode.title()]
            for key, (title, digits, _) in METRICS.items():
                line.append(title)
                for policy in ("course", REM):
                    r = one(stats, split=split, priority=mode, policy=policy, metric=key, exchange="original")
                    b, median, low, high = [fmt(r[k], digits) for k in ("B", "median", "q05", "q95")]
                    line.extend([b, median, "[", low, ",", high, "]", fmt(r["rate_pct"], 1), "%"])
                    if key == "Jaccard" and mode == "fixed" and policy == "course":
                        expect(random, b)
                        expect(random, median)
            check(normalize("".join(line)) in segment, (split, mode, "appendix values"))

    figure = read(TABLES / "figure_bins.csv")
    books = [r for r in read(ON / "paths_disck.csv") if r["policy"] == "course"]
    a = D(one(books, kind="formal", arm="A")["converted_MDD"])
    for split, event, label in [("dev", "original", "Development, course"),
                                ("val", "original", "Validation, course"), ("val", "WBD", "Validation, WBD")]:
        line = [label]
        md = ["| " + label]
        for metric, title in (("CAGR", "CAGR (%)"), ("MDD_improvement", "MDD gain (pp)")):
            r = one(stats, split=split, priority="fixed", policy="course", metric=metric, exchange=event)
            b, median, low, high = [fmt(r[k]) for k in ("B", "median", "q05", "q95")]
            rate = fmt(r["rate_pct"], 1) + "%"
            count = f"{r['at_least_B']}/{n} ({rate})"
            check(D(r["at_least_B"]) * 100 == D(r["rate_pct"]) * D(n), count)
            line.extend([title, b, median, "[", low, ",", high, "]", count])
            md.append(count)
            check(pages[random].count(rate) >= 2, "Missing rate in section text: " + rate)
            if event != "WBD":
                continue
            expect(intro, rate)
            expect(random, "B", b, "%" if metric == "CAGR" else "pp")
            samples = [D(x["converted_CAGR"]) if metric == "CAGR" else a - D(x["converted_MDD"])
                       for x in books if x["kind"] == "fixed"]
            bins = [z for z in figure if z["metric"] == metric]
            counted = hits = 0
            for z in bins:
                lo, hi = D(z["lower_inclusive"]), D(z["upper_exclusive"])
                amount = sum(lo <= v < hi for v in samples)
                check(amount == int(z["paths"]) and D(z["B"]) == D(b)
                      and int(z["at_least_B"]) == (lo >= D(b)), z)
                counted += amount
                hits += amount * int(z["at_least_B"])
            check(counted == int(n) and hits == int(r["at_least_B"]), metric)
        expect(random, *line)
        check(" | ".join(md) + " |" in notes, "README rates")

    # Do not mark intermediate counts as printed when Appendix B shows only the rate.
    for r in audit:
        loc = r["location"]
        result = "matched"
        if loc in targets:
            pages_used = [targets[loc]]
        elif loc == "7.6 / Appendix B":
            pages_used = [random, appendix]
        else:
            split, priority, policy, event = r["case"].split(" / ")
            metric, key = r["quantity"].split()
            x = one(stats, split=split, priority=priority, policy=policy, exchange=event, metric=metric)
            places = {"at_least_B": 0, "rate_pct": 1}.get(key, METRICS[metric][1])
            check(D(r["raw"]) == D(x[key]) and r["displayed"] == fmt(x[key], places), r)
            pages_used = []
            printed_count = priority == "fixed" and policy == "course" and metric in ("CAGR", "MDD_improvement")
            if event == "WBD" and key == "rate_pct":
                pages_used.append(intro)
            if printed_count or (metric == "Jaccard" and priority == "fixed" and policy == "course"
                                 and key in ("B", "median")):
                pages_used.append(random)
            if event == "original" and key != "at_least_B":
                pages_used.append(appendix)
            if not pages_used:
                check(D(r["raw"]) * 100 == D(x["rate_pct"]) * D(x["n"]), r)
                result = "numerator verified through printed rate"
                pages_used.append(appendix)
        r.update(pdf_page=", ".join(map(str, pages_used)), verification=result)
    write_csv("number_check.csv", audit)
    print(f"Verified {len(audit)} entries and {len(figure)} histogram bins.")


if __name__ == "__main__":
    main()
