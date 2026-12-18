"""Generate the DISCK comparison, item 5 and the exact chat excerpt from CSV records."""

import argparse
from collections import Counter
from decimal import Decimal as D, ROUND_HALF_UP

from disck import (
    C,
    R,
    CLOSE,
    EFFECTIVE,
    METRICS,
    N,
    ORDER,
    OUT,
    guard,
    original,
    read_checkpoint,
    same,
    units,
    validation,
)
from study_io import atomic, require

SIDES = ("original", "converted")
MEASURES = ("CAGR", "MDD", "Sharpe")
LABELS = {"CAGR": "CAGR", "MDD": "最大回撤", "Sharpe": "Sharpe", "Calmar": "Calmar"}
DIGITS = {"CAGR": 2, "MDD": 2, "Sharpe": 3, "Calmar": 3}
POLICIES = {C: "课程成交", R: "余数补股"}
LINK = "https://github.com/pattybepatient/STAT-GR5398-Columbia-University/blob/research-overnight/overnight/"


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
            f"|[验证期对照]({LINK}DISCK.md) · [逐路径 CSV]({LINK}paths_disck.csv)|未换股|换股后|",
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
                    return f"{fmt(a, d)}% / {fmt(b, d)}% / {fmt(gap, d, True)} 个百分点"

                add(
                    f"**{title}** · {LABELS[m]}（A / B / B−A）",
                    [show(s) for s in SIDES],
                )
            add(
                f"{title} · 现金不足周数 A / B",
                [" / ".join(t[s + "_cash_weeks"] for t in self.official[p]) for s in SIDES],
            )
            for m in (*MEASURES, "Calmar"):
                label = "回撤改善" if m == "MDD" else LABELS[m]
                add(
                    f"{title} · 随机剔除{'的' if m == 'MDD' else ' '}{label}（B 百分位 / ≥B 比例）",
                    [self.rank_text(p, s, m) for s in SIDES],
                )
            add(
                f"{title} · 随机剔除现金不足周数中位数 [P5, P95]",
                [interval([value(t, s, "cash_weeks") for t in self.random[p]]) for s in SIDES],
            )
        for m in MEASURES:
            unit = "" if m == "Sharpe" else "（百分点）"
            add(
                f"**随机买单** · {LABELS[m]} P5–P95 宽度{unit} A / B / B−A",
                [
                    " / ".join(fmt(self.width[s, m, k][2], DIGITS[m] + 2) for k in ("A", "B", "B-A"))
                    for s in SIDES
                ],
            )
        add(
            "随机买单 · 现金不足周数中位数 [P5, P95] A / B",
            [
                " / ".join(
                    interval([value(pair[i], s, "cash_weeks") for pair in self.buys]) for i in (0, 1)
                )
                for s in SIDES
            ],
        )
        return "\n".join(lines)

    def ownership(self):
        main = []
        extra = []
        for k, label in (("fixed", "固定优先级"), ("monthly_audit", "月度优先级")):
            rec = self.counts[k, "six"]
            total = sum(key[:2] == (k, C) for key in self.archive)
            main.append(
                f"{label}下有 {rec['total']}/{total} 条路径不变，其中 {rec['empty']} 条在两种规则下均未持有 DISCK"
            )
            if rec["exceptions"]:
                main[-1] += f"（课程有仓 {rec['course']} 条，补股有仓 {rec['rem']} 条）"
            cagr = self.counts[k, "CAGR"]
            if cagr["total"] != rec["total"]:
                extra.append(
                    f"若只看已舍入的 CAGR，{label}下有 {cagr['total']} 条同值，其中 "
                    f"{len(cagr['exceptions'])} 条持有 DISCK"
                )
        all_empty = all(not self.counts[k, "six"]["exceptions"] for k in ("fixed", "monthly_audit"))
        answer = "是" if all_empty else "否"
        out = (
            f"**第 5 条 · {CLOSE} 收盘持股核对**　**{answer}**。以未换股时切换成交规则后六项指标全部相同为准，"
            + "。".join(main)
            + "。"
        )
        if extra:
            out += "。".join(extra) + "。"
        return out

    def conclusions(self):
        # Read every empirical number from the CSV. Verify descriptive statements before emitting them.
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
        before, after = (first[0][s + "_cash_weeks"] for s in SIDES)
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
        growth = [fmt(self.formal(C, s, "CAGR")[2]) for s in SIDES]
        reduction = [fmt(-self.formal(C, s, "MDD")[2]) for s in SIDES]

        def rates(m):
            x = [pct(*self.ranks[p, "converted", m][1:3]) for p in POLICIES]
            return x[0] if x[0] == x[1] else f"课程成交 {x[0]}、余数补股 {x[1]}"

        return "\n".join(
            [
                f"- 换股后，正式 A、B 的现金不足周数均从 {before} 降至 {after}，同一策略在两种成交规则下的每日净值和成交完全一致，"
                f"{len(self.buys)} 对随机买单的三项指标也都与对应的正式策略一致。",
                f"- 课程成交下，B 相对 A 的 CAGR 优势从 {growth[0]} 降至 {growth[1]} 个百分点，"
                f"最大回撤改善从 {reduction[0]} 降至 {reduction[1]} 个百分点。",
                f"- 在这次验证期事后比较中，换股后固定优先级随机剔除路径在 CAGR 上达到或超过 B 的比例为 {rates('CAGR')}，"
                f"在回撤改善上为 {rates('MDD')}。",
            ]
        )

    def notes(self):
        lines = [
            "## 口径与核验",
            "",
            "这是查看实验 1–3 及后续结果后设计的 post hoc 敏感性检查。"
            "只用截至 2023-12-29 的隔离工作区，交易期 2022-01-03 至 2023-12-29。"
            "沿用正式 A（selection）与 B（two_of_three），不运行 test。"
            "参见[预先提交的方案](protocol_disck.json)。",
            "",
            "换股参考 Zeyu Gu 的 A2 [discovery.py](https://github.com/AI4Finance-Foundation/"
            "STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/"
            "Fall-2026/Assignment2/submissions/Assignment2_ZeyuGu_zg2556/bonus/path_efficiency/"
            "long_run/discovery.py#L12-L52)。"
            f"{EFFECTIVE} 开盘交易前按 1:1 将 DISCA 和 DISCK 并入已有 WBD，"
            "保留总成本基础与最早买入日，不产生现金流、费用、成交笔数或换手。"
            "当天起剔除旧代码，WBD 按正常目标与成本成交。",
            "",
        ]
        for t in self.official[C]:
            qty = int(t["WBD_open_trade"])
            action = f"净卖出 {abs(qty)} 股" if qty < 0 else f"净买入 {qty} 股"
            lines.append(
                f"- 课程成交下，{t['arm']} 在 {CLOSE} 收盘持有 DISCA {t['DISCA_0408']} 股、"
                f"DISCK {t['DISCK_0408']} 股、WBD {t['WBD_0408']} 股。"
                f"合并后持有 WBD {t['WBD_after_exchange']} 股，{EFFECTIVE} 开盘{action} WBD。"
            )
        lines += [
            "",
            "CAGR 与最大回撤按百分数列示，二者的差值及分位宽度按百分点列示。"
            "MDD 为正幅度，B−A 为负代表 B 回撤更小。回撤改善以 A 的 MDD 减比较组合的 MDD 计算。"
            "同一情形内 A 与 B 使用完全相同的成交政策。Sharpe 与 Calmar 为比率。",
            "",
            f"每条完整路径包含 {self.weeks} 个调仓周。现金不足按分配前、卖出并扣费后的可用现金"
            "不足以覆盖所有含费买单的周数计算。沿用整股、现金约束及单边 6 bp 费用。"
            "分位数使用线性插值，宽度等于 P95 减 P5，配对差值先逐条计算再取分位数。",
            "",
            f"买单顺序种子为 20261215，按交易日为 A、B 使用相同 SHA-256 优先级，"
            f"实际完成 {len(self.buys)}/{N} 对。固定优先级随机剔除使用种子 20262434 和时间键 all，"
            f"课程与余数补股分别完成 {len(self.random[C])}/{N}、{len(self.random[R])}/{N} 条。"
            "按 1–10、11–20、21+ 的原排名分组匹配每周合格剔除数。"
            "换股日起，合格候选池中本来已无旧代码，两种处理共用名单。"
            "B 百分位从低到高，同值占半。达到率（conditional placebo exceedance rate）包含全部同值，"
            "回撤改善达到率等价于随机路径的 MDD 不大于 B。"
            "这些是条件性描述量，不能据此推断未来表现或正式统计显著性。",
            "",
            "### 固定优先级随机剔除的现金约束",
            "",
        ]
        for p, title in POLICIES.items():

            def cash_counts(s):
                counts = Counter(int(t[s + "_cash_weeks"]) for t in self.random[p])
                return "、".join(f"{k} 周 {v} 条" for k, v in sorted(counts.items()))

            lines.append(
                f"- {title}（{p}）未换股时为 {cash_counts('original')}，换股后为 {cash_counts('converted')}。"
            )
        lines += [
            "",
            "### 买单顺序的分位点",
            "",
        ]
        for m in MEASURES:

            def ends(s):
                return " / ".join(
                    f"[{fmt(lo, DIGITS[m] + 2)}, {fmt(hi, DIGITS[m] + 2)}]"
                    for lo, hi, _ in [self.width[s, m, k] for k in ("A", "B", "B-A")]
                )

            lines.append(
                f"- {LABELS[m]} 的 [P5, P95] 按 A / B / B−A 排列。原结果 {ends('original')}，"
                f"换股后 {ends('converted')}。"
            )
        lines += [
            "",
            "### 持仓核查范围",
            "",
            "按同一优先级和 path_id 把原课程与原余数补股随机剔除配对，比较随机组合自身的 CAGR、"
            "MDD、Sharpe、Calmar、未额外舍入的年换手与成交笔数。先检查全部历史记录，随后只对"
            "月度优先级下至少 CAGR 相同的路径补取事件前的持仓，不新增月度换股实验。"
            "所有持仓均由有符号成交数量累计并同收盘仓位核对。"
            "两种优先级的 ID 空间分别统计。",
            "",
        ]
        for kind, label in (("fixed", "固定"), ("monthly_audit", "月度")):
            rec = self.counts[kind, "six"]
            r3 = self.counts[kind, "three"]
            r1 = self.counts[kind, "CAGR"]
            ex = "、".join(
                f"ID {i}（课程成交 {self.books[kind, C, i, 'P']['DISCK_0408']} 股，"
                f"余数补股 {self.books[kind, R, i, 'P']['DISCK_0408']} 股）"
                for i in r1["exceptions"]
            )
            detail = f"其中持有 DISCK 的有 {ex}" if ex else "均未持有 DISCK"
            lines.append(
                f"- {label}优先级下，六项同值 {rec['total']} 条，课程有仓 {rec['course']} 条，"
                f"余数补股有仓 {rec['rem']} 条，两规则股数不同 {rec['different']} 条。"
                f"只比较 CAGR、MDD、Sharpe 时同值 {r3['total']} 条，双侧空仓 {r3['empty']} 条。"
                f"只比较 CAGR 时同值 {r1['total']} 条，{detail}。"
            )
        full = [r for r in self.books.values() if r["kind"] != "monthly_audit"]
        worst = max(float(x["max_rebuilt_error_usd"]) for x in full)
        lines += [
            "",
            f"固定优先级组中，原两种规则的日净值与逐笔成交同时完全一致的有 {self.identical} 条，"
            f"截至 {CLOSE} 持股数不同的有 {self.different_owner} 条。",
            "",
            "### 复现",
            "",
            "未换股指标取自[正式组合](paths_execution.csv)、[买单顺序](paths_order.csv)、"
            "[原随机剔除](paths_placebo.csv)和[后续路径](paths_followup.csv)。"
            "原档未保存所有现金不足周数和历史持仓，按相同路径回放补取。所有完整回放的原指标逐项相等，"
            "正式组合日净值和成交与原记录一致。换股前各对应路径的目标、持仓、净值与成交一致。"
            f"逐笔净额、费用及单独换股分录重建净值，最大绝对误差 {worst:.3g} 美元。"
            f"共重试 {self.retries} 个单位、失败 {len(self.failed)} 个。",
            "",
            "路径文件每行代表单个账户，随机买单的 A、B 共用 ID。formal 使用 −1 作为标识。"
            "monthly_audit 只作持股核对，换股字段留空。"
            "运行 `python disck_report.py --print-only` 可从 CSV 打印对照表、持仓核对与三句结论。",
            "",
            "在原 Python 环境、已核验的截断工作区内使用以下命令。设置 OVERNIGHT_RERUN=1 可将独立复现输出写入 rerun。",
            "",
            "```bash",
            "export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1",
            "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1",
            'python -u disck.py "$work" --workers 3',
            "python disck_report.py",
            "```",
        ]
        return "\n".join(lines)

    def reply(self):
        return "\n\n".join((self.table(), self.ownership(), self.conclusions()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    comparison = Comparison()
    reply = comparison.reply()
    if not args.print_only:
        atomic(
            OUT / "DISCK.md", "# DISCK 换股敏感性检查\n\n" + reply + "\n\n" + comparison.notes() + "\n"
        )
    print(reply)


if __name__ == "__main__":
    main()
