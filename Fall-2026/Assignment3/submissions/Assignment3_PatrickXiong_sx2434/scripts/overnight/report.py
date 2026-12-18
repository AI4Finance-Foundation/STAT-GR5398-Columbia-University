"""Draw the two distribution figures. Use the plotting environment in requirements_plots.txt."""
import argparse
import io
import math
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from study_io import DIFFS, METRICS, OUT, SPLITS, activate, atomic, require

INK, MUTED, LINE = "#152E40", "#475E6F", "#D6E1E6"
RED, DEV, VAL = "#AD3C1D", "#28638D", "#16786D"
WIDTH, HEIGHT = 640, 854
NAMES = ["CAGR", "Max drawdown", "Sharpe", "Calmar", "Annual turnover", "Trades"]
DIGITS = [2, 2, 3, 3, 2, 0]


def label(c, x, y, text, size=9, color=INK, bold=False, align="left"):
    font = "DV-Bold" if bold else "DV"
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    method = dict(left=c.drawString, right=c.drawRightString, center=c.drawCentredString)
    method[align](x, y, text)


def line(c, left, bottom, right, top, color=LINE, width=.55, dotted=False):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.setDash([2, 2] if dotted else [])
    c.line(left, bottom, right, top)


def panel(c, x, y, values, ref, rank, title, digits, color):
    width, height = 271, 54
    label(c, x, y+65, title, 9.2, bold=True)
    if len(values) == 0:
        label(c, x, y+23, "No completed paths", 9, MUTED)
        return
    label(c, x+width, y+65, f"{ref:.{digits}f}   |   P{rank:.1f}", 9.2, RED, True, "right")
    values = np.array(values, dtype=float)
    if digits == 0 and np.ptp(values) < 32:
        edges = np.arange(values.min()-.5, values.max()+1.5)
    else:
        bins = 22 if np.ptp(values) else 1
        edges = np.histogram_bin_edges(values, bins=bins)
    counts = np.histogram(values, bins=edges)[0] * 100 / len(values)
    left, right = min(edges[0], ref), max(edges[-1], ref)
    margin = .04 * (right-left)
    left, right = left-margin, right+margin
    base = x+27
    sx = lambda z: base + (z-left) * (width-27) / (right-left)
    top = min(100, math.ceil(counts.max()/5)*5)
    for ratio in (.5, 1.):
        yi = y+ratio*height
        line(c, base, yi, x+width, yi)
        label(c, base-4, yi-2.4, f"{top*ratio:g}%", 7.1, MUTED, align="right")
    c.setFillColor(HexColor(color))
    for lo, hi, h in zip(edges[:-1], edges[1:], counts, strict=True):
        c.rect(sx(lo)+.25, y, max(.35, sx(hi)-sx(lo)-.5), height*h/top, stroke=0, fill=1)
    line(c, base, y, x+width, y, MUTED)
    median = sx(float(np.median(values)))
    line(c, median, y, median, y+height+2, INK, 1.25, True)
    line(c, sx(ref), y, sx(ref), y+height+2, RED, 1.7)
    # Use exact endpoints and interior ticks, with enough digits for narrow ranges.
    lo, hi = min(values.min(), ref), max(values.max(), ref)
    tick_count = min(5, int(hi-lo)+1) if digits == 0 else 5
    ticks = np.linspace(lo, hi, tick_count) if hi > lo else [lo]
    if digits == 0:
        ticks = np.unique(np.rint(ticks))
    for tick in ticks:
        label(c, sx(tick), y-11, f"{tick:.{digits}f}", 7.8, MUTED, align="center")


def plot(name, summary):
    placebo = name == "placebo"
    title = "Rank-matched exclusions" if placebo else "Random buy order"
    intro = ("Placebo portfolios under course execution. Each week preserves B’s exclusion count in each rank band."
             if placebo else "Paired gaps for the same buy priorities. Sells retain their course order and cash limits still apply.")
    ref_name = "Formal B" if placebo else "Default course gap"
    path = pd.read_csv(OUT / f"paths_{name}.csv", float_precision="round_trip")
    path = path[path.status == "ok"]
    buffer = io.BytesIO()
    c = Canvas(buffer, pagesize=(WIDTH, HEIGHT), invariant=1, pageCompression=1)
    c.setTitle(title)
    c.setAuthor("STAT GR5398")
    label(c, 34, 824, f"STAT GR5398     /     EXPERIMENT {3 if placebo else 2:02d}", 8.4, MUTED, True)
    label(c, 606, 824, "POST HOC EXPLORATORY", 8.4, MUTED, True, "right")
    label(c, 33, 793, title, 23, INK, True)
    label(c, 34, 774, intro, 9.5, MUTED)
    line(c, 34, 752, 50, 752, RED, 1.7)
    label(c, 56, 749, ref_name + " and its percentile (P)", 8.6, RED)
    line(c, 288, 752, 304, 752, INK, 1.25, True)
    label(c, 310, 749, "Path median", 8.6)
    label(c, 606, 749, "Bar height = share of paths in bin", 8.6, MUTED, align="right")
    for split, x, color, heading in zip(SPLITS, (34, 335), (DEV, VAL),
                                        ("Development   2017–21", "Validation   2022–23"), strict=True):
        data = path[path.split == split]
        label(c, x, 721, heading, 12, color, True)
        label(c, x+271, 721, f"n = {len(data)}", 9.2, color, True, "right")
        line(c, x, 713, x+271, 713, color, 1)
        rows = summary[(summary.experiment == name) & (summary.split == split)
                       & (summary.series == ("P" if placebo else "B-A"))]
        for i, (m, delta) in enumerate(zip(METRICS, DIFFS, strict=True)):
            key = m if placebo else delta
            row = rows[rows.metric == key].iloc[0]
            col = "P_"+m if placebo else delta
            units = [("%" if placebo else "pp")]*2 + ["", "", "×/yr", ""]
            caption = NAMES[i]
            if not placebo:
                caption = ("MDD improvement" if i == 1 else caption+" gap")
            if units[i]:
                caption += f" ({units[i]})"
            require(len(data) == row.n, "Count differs from the summary")
            panel(c, x, 630-101*i, data[col], row.reference, row.reference_percentile,
                  caption, DIGITS[i], color)
    line(c, 34, 89, 606, 89)
    note = ("Drawdowns are positive magnitudes. A lower drawdown means a smaller loss." if placebo else
            "Gaps are B minus A, except MDD improvement = MDD of A minus MDD of B. Positive means less drawdown.")
    label(c, 34, 71, note, 8.8, INK)
    label(c, 34, 55, "Percentiles give half weight to ties. Horizontal and vertical scales vary by panel.", 8.8, MUTED)
    label(c, 34, 39, "The spread describes the specified randomization only. It cannot quantify uncertainty in future returns.", 8.8, MUTED)
    c.showPage()
    c.save()
    atomic(OUT / f"{name}_distribution.pdf", buffer.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--only", choices=["order", "placebo"])
    args = parser.parse_args()
    activate(args.work, need_baseline=True)
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    for variant in ["", "-Bold"]:
        pdfmetrics.registerFont(TTFont("DV"+variant, str(fonts/f"DejaVuSans{variant}.ttf")))
    summary = pd.read_csv(OUT / "summary.csv", float_precision="round_trip")
    for name in ([args.only] if args.only else ["placebo", "order"]):
        plot(name, summary)
