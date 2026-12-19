"""Draw Figure 7 from saved path summaries. Prices and trading code are not used."""
import csv
import math
from collections import Counter
from decimal import Decimal as D, ROUND_FLOOR
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from generate_tables import ON, ROOT, TABLES, fmt, one, read, samples_ok

INK, BLUE, PALE, ORANGE = "#162c40", "#176188", "#99b9ce", "#b34016"
AXIS, GRID = "#354755", "#cfdae2"
STEP = D("0.5")


def histogram(books, stats, key):
    a = one(books, kind="formal", arm="A")
    b = one(books, kind="formal", arm="B")
    paths = [r for r in books if r["kind"] == "fixed" and r["arm"] == "P"]
    ref = one(stats, metric=key, exchange="WBD", policy="course", priority="fixed")
    samples_ok(paths, int(ref["n"]))

    def measure(r):
        if key == "CAGR":
            return D(r["converted_CAGR"])
        return D(a["converted_MDD"]) - D(r["converted_MDD"])

    cutoff = measure(b)
    # Place the boundary at B. A tie goes into the first dark bin.
    counts = Counter(int(((measure(r) - cutoff) / STEP).to_integral_value(rounding=ROUND_FLOOR))
                     for r in paths)
    high = sum(v for j, v in counts.items() if j >= 0)
    if cutoff != D(ref["B"]) or high != int(ref["at_least_B"]):
        raise ValueError("Figure and table disagree")
    return cutoff, [(cutoff + j * STEP, counts[j]) for j in range(min(counts), max(counts) + 1)]


def draw():
    fonts = Path(reportlab.__file__).parent / "fonts"
    for face, file in (("Regular", "Vera.ttf"), ("Bold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(face, str(fonts / file)))
    books = [r for r in read(ON / "paths_disck.csv") if r["policy"] == "course"]
    stats = read(TABLES / "exclusions.csv")
    panels = [(key, *histogram(books, stats, key)) for key in ("CAGR", "MDD_improvement")]
    ceiling = 20 * math.ceil(max(n for _, _, bins in panels for _, n in bins) / 20)
    canvas = Canvas(str(ROOT / "figures/exclusions.pdf"), pagesize=(504, 183), invariant=True)
    canvas.setTitle("Validation after the Discovery exchange")
    canvas.setAuthor("Patrick Xiong")

    def label(x, y, s, sz=8.5, color=AXIS, face="Regular", align="left"):
        canvas.setFont(face, sz)
        canvas.setFillColor(HexColor(color))
        {"left": canvas.drawString, "mid": canvas.drawCentredString,
         "right": canvas.drawRightString}[align](x, y, str(s))

    def line(x, y, u, v, color=GRID, w=0.5):
        canvas.setStrokeColor(HexColor(color))
        canvas.setLineWidth(w)
        canvas.line(x, y, u, v)

    def rect(x, y, w, h, color):
        canvas.setFillColor(HexColor(color))
        canvas.rect(x, y, w, h, fill=1, stroke=0)

    exported = []
    for col, (key, b, bins) in enumerate(panels):
        x0 = 22 + col * 256
        y0, height, width = 38, 103, 218
        left = math.floor(bins[0][0] / 2) * 2
        right = math.ceil((bins[-1][0] + STEP) / 2) * 2
        dx = width / (right - left)
        def pos(v):
            return x0 + (float(v) - left) * dx
        title, unit = (("a   Net CAGR (%)", "%") if not col else
                       ("b   Drawdown reduction (pp)", " pp"))
        label(x0 - 18, 171, title, 10.2, INK, "Bold")
        label(x0 - 18, 153, "Paths", 8)
        for y in range(0, ceiling + 1, 20):
            h = y0 + y * height / ceiling
            line(x0, h, x0 + width, h)
            label(x0-5, h-3, y, align="right")
        for edge, count in bins:
            color = BLUE if edge >= b else PALE
            rect(pos(edge) + 0.35, y0, dx * float(STEP) - 0.7, count * height / ceiling, color)
            exported.append(dict(metric=key, B=b, lower_inclusive=edge, upper_exclusive=edge+STEP,
                                 paths=count, at_least_B=int(edge >= b)))
        line(x0, y0, x0+width, y0, AXIS, 0.6)
        for mark in range(left, right + 1, 2):
            line(pos(mark), y0, pos(mark), y0-3, AXIS)
            label(pos(mark), y0-13, str(mark).replace("-", "−"), 8, align="mid")
        line(pos(b), y0, pos(b), y0 + height + 6, "#ffffff", 2.9)
        line(pos(b), y0, pos(b), y0 + height + 6, ORANGE, 1.55)
        label(pos(b), 151, "B  " + fmt(b) + unit, 9, ORANGE, "Bold", "mid")
    rect(117, 3, 11, 7, PALE)
    label(133, 3, "Below B")
    rect(193, 3, 11, 7, BLUE)
    label(209, 3, "At least B")
    line(286, 2, 286, 11, ORANGE, 1.7)
    label(293, 3, "Two-vote filter (B)")
    canvas.showPage()
    canvas.save()
    with (TABLES / "figure_bins.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=exported[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(exported)


if __name__ == "__main__":
    draw()
