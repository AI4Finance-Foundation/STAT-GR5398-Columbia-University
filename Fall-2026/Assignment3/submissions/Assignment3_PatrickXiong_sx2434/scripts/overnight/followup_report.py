"""Build the 2x2 table from saved values. Verify memberships only, with no portfolio replay."""

import argparse
import hashlib
import math
from decimal import Decimal, ROUND_HALF_UP
from itertools import pairwise
from pathlib import Path

from experiments import save_csv
from followup import (
    DESIGN,
    GROUPS,
    HERE,
    METRICS,
    N,
    OUT,
    SEED,
    SPLITS,
    Replay,
    check_frozen,
    check_quotas,
    check_workspace,
    checkpoint,
    controls,
    differences,
    digest,
    require,
    rows,
)
from study_io import atomic
from summarize import describe

EXISTING = DESIGN["existing"]["id"]
COURSE, REM = "course", "pro_rata_remainders"
CELLS = {EXISTING: ("monthly", COURSE), **GROUPS}
SPLIT_NAMES = {"dev": "开发", "val": "验证"}
NAMES = {
    "CAGR": "CAGR",
    "MDD_improvement": "回撤改善",
    "Sharpe": "Sharpe",
    "Calmar": "Calmar",
    "annual_turnover": "年换手",
    "Jaccard": "Jaccard",
}
UNITS = ["%", "pp", "ratio", "ratio", "times/year", "fraction"]
LABELS = {"monthly": "月度", "fixed": "固定", COURSE: "课程成交", REM: "余数补股"}


def read_paths(refs):
    data = checkpoint(refs)
    old = rows(HERE / "paths_placebo.csv")
    require(len(old) == N * len(SPLITS), "Experiment 3 count")
    for r in old:
        key = EXISTING, r["split"], int(r["path_id"])
        require(key not in data and r["status"] == "ok", "Experiment 3 needs completed paths")
        data[key] = r
    keys = {(g, s, i) for g in CELLS for s in SPLITS for i in range(N)}
    require(data.keys() == keys, "Checkpoints not complete")
    for (group, s, i), r in data.items():
        pol = CELLS[group][1]
        ref = refs[s, pol]
        for m in METRICS:
            require(float(r["A_" + m]) == ref["A_" + m], "Mismatched A")
        if r["status"] != "ok":
            require(r["error_1"] and r["error_2"], "No terminal error recorded")
            continue
        p = {m: float(r["P_" + m]) for m in METRICS}
        a = {m: ref["A_" + m] for m in METRICS}
        require(
            all(math.isfinite(v) for v in p.values())
            and p["MDD"] >= 0
            and p["trades"] > 0
            and 0 <= float(r["Jaccard"]) <= 1,
            "Invalid metric",
        )
        for m, v in differences(p, a).items():
            require(abs(float(r[m]) - v) < 1e-12, f"Wrong contrast for {group}/{s}/{i}/{m}")
    return data


def verify_masks(work, data):
    """Independently reconstruct selections using byte digests; no orders are generated."""
    ctx = Replay(work, worker=True)
    check_quotas(ctx)
    checks = 0
    for split in SPLITS:
        strata = ctx.groups(split)
        for mode in ("monthly", "fixed"):
            groups = [g for g, (cadence, _) in CELLS.items() if cadence == mode]
            for pid in range(N):
                scores = {}
                chosen = {}
                for day, bins in strata.items():
                    time_key = day.strftime("%Y-%m") if mode == "monthly" else "all"
                    key_scores = scores.setdefault(time_key, {})
                    drop = set()
                    for names, k in bins:
                        if not k:
                            continue
                        for sym in names:
                            if sym not in key_scores:
                                key = f"{SEED}:{pid}:{time_key}:{sym}".encode()
                                key_scores[sym] = hashlib.sha256(key).digest()
                        drop.update(sorted(names, key=key_scores.__getitem__)[:k])
                    require(len(drop) == sum(k for _, k in bins), "Invalid group size")
                    chosen[day] = drop
                signature = digest(chosen)
                adj = pairwise(chosen.values())
                j = math.fsum(len(a & b) / len(a | b) if a or b else 1.0 for a, b in adj) / (
                    len(chosen) - 1
                )
                for g in groups:
                    r = data[g, split, pid]
                    if r["status"] != "ok":
                        continue
                    require(j == float(r["Jaccard"]), f"{g} {split} {pid} overlap")
                    if g != EXISTING:
                        require(signature == r["exclusions_sha256"], f"{g} {split} {pid} exclusions")
                    checks += 1
    require(checks == sum(r["status"] == "ok" for r in data.values()), "Unverified exclusions")
    print(f"Verified weekly strata, {checks} Jaccards and every new membership checksum.")


def statistics(data, refs):
    table = {}
    archived = {
        (r["split"], r["metric"]): r
        for r in rows(HERE / "summary.csv")
        if r["experiment"] == "placebo" and (r["series"] == "P" or r["metric"] == "MDD_improvement")
    }
    for g, (cadence, pol) in CELLS.items():
        for s in SPLITS:
            ref = refs[s, pol]
            good = [data[g, s, i] for i in range(N) if data[g, s, i]["status"] == "ok"]
            for metric in NAMES:
                if metric == "MDD_improvement":
                    x = [float(r[metric]) for r in good]
                    a, b = 0, ref["B_MDD_improvement"]
                elif metric == "Jaccard":
                    x = [float(r[metric]) for r in good]
                    a, b = "", ref["B_Jaccard"]
                else:
                    x = [float(r["P_" + metric]) for r in good]
                    a, b = ref["A_" + metric], ref["B_" + metric]
                rec = dict(group=g, n=len(x), failed=N - len(x), A=a, B=b)
                require(x, "No successful paths in cell")
                desc = describe(x, b, placebo=True)
                for name in (
                    "median",
                    "q05",
                    "q95",
                    "reference_percentile",
                    "conditional_placebo_exceedance_rate",
                ):
                    rec[name] = float(desc[name])
                    if g == EXISTING:
                        require(
                            abs(float(archived[s, metric][name]) - rec[name]) < 1e-12,
                            f"Archive mismatch for {s}/{metric}/{name}",
                        )
                rec["at_least_B"] = sum(v >= b for v in x)
                rec["tied_B"] = sum(v == b for v in x)
                rec["abs_median_gap"] = abs(rec["median"] - b)
                rec["B_outside_P5_P95"] = int(not rec["q05"] <= b <= rec["q95"])
                require(
                    rec["conditional_placebo_exceedance_rate"] == rec["at_least_B"] / len(x),
                    "Exceedance denominator",
                )
                table[cadence, pol, s, metric] = rec
    return table


def export(table):
    wide = []
    for mode in ("monthly", "fixed"):
        for split in SPLITS:
            for metric, unit in zip(NAMES, UNITS, strict=True):
                row = dict(priority=mode, split=split, metric=metric, unit=unit)
                for pol in (COURSE, REM):
                    rec = table[mode, pol, split, metric]
                    row.update({pol + "_" + k: v for k, v in rec.items()})
                wide.append(row)
    save_csv(OUT / "table_followup.csv", wide)


def fmt(v, d=2):
    # Match the original display convention for floating-point midpoint cases.
    x = Decimal(format(v, ".12g")).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return str(x).replace("-", "−")


def cell(table, mode, pol):
    parts = []
    for split, period in SPLIT_NAMES.items():
        rec = table[mode, pol, split, "CAGR"]
        group = "实验 3" if rec["group"] == EXISTING else rec["group"] + " 组"
        parts.append(f"**{group} · {period} {rec['n']}/{N}**")
        for metric, d in zip(NAMES, [2, 3, 3, 3, 3, 4], strict=True):
            r = table[mode, pol, split, metric]
            b, med, lo, hi = (fmt(r[k], d) for k in ("B", "median", "q05", "q95"))
            pct = fmt(r["reference_percentile"], 1)
            rate = fmt(100 * r["conditional_placebo_exceedance_rate"], 1)
            parts.append(f"{NAMES[metric]}　{b} · {med} [{lo}, {hi}] · P{pct} · **{rate}%**")
        if split == "dev":
            parts.append("")
    return "<br>".join(parts)


def compare(table):
    lines = []
    for split, label in SPLIT_NAMES.items():
        for pol in (COURSE, REM):
            parts = []
            for m, d in [("annual_turnover", 3), ("Jaccard", 4)]:
                old, new = [table[mode, pol, split, m] for mode in ("monthly", "fixed")]
                left, right = old["abs_median_gap"], new["abs_median_gap"]
                change = "更近" if right < left else ("更远" if right > left else "不变")
                status = []
                for v in (old, new):
                    status.append(
                        "低于 P5"
                        if v["B"] < v["q05"]
                        else "高于 P95"
                        if v["B"] > v["q95"]
                        else "在 P5–P95 内"
                    )
                where = (
                    "B 均" + status[0]
                    if status[0] == status[1]
                    else f"B 原先{status[0]}，现{status[1]}"
                )
                parts.append(f"{NAMES[m]} {fmt(left, d)} → {fmt(right, d)}（{change}，{where}）")
            lines.append(f"- **{label}期 · {LABELS[pol]}**　" + "，".join(parts) + "。")
    return lines


def report(data, refs, table):
    def rate(mode, policy, split, metric):
        return (
            fmt(100 * table[mode, policy, split, metric]["conditional_placebo_exceedance_rate"], 1)
            + "%"
        )

    def span(split, metric):
        amounts = [
            r["conditional_placebo_exceedance_rate"]
            for (_, _, s, m), r in table.items()
            if s == split and m == metric
        ]
        return f"{fmt(100 * min(amounts), 1)}%–{fmt(100 * max(amounts), 1)}%"

    added = [r for (g, _, _), r in data.items() if g != EXISTING]
    retries = sum(bool(r["error_1"]) for r in added)
    failed = sum(r["status"] == "failed" for r in added)
    note = []
    if max(r["failed"] / N for r in table.values()) > 0.01:
        note = [f"**注意，至少一个组合的失败率超过 1%，共失败 {failed} 条。**", ""]
    lines = note + [
        "# 成交分配和剔除名单持续性如何影响随机剔除比较",
        "",
        "**Post hoc follow-up。** 看过实验 1–3 后才设计本次[后续方案](protocol_followup.json)。"
        f"原实验 3 的 {len(data) - len(added):,} 条路径直接读取。新增 {len(added):,} 条，"
        f"成功 {len(added) - failed:,} 条，重试 {retries} 条，失败 {failed} 条，缺失 0 条。",
        "",
        "## 2×2 对照",
        "",
        "每行依次为 **正式 B · 随机中位数 [P5, P95] · B 百分位 · 随机达到或超过 B 的比例**。"
        "CAGR 单位为 %，回撤改善为百分点，年换手为倍数。各格给出成功数 / 计划数。",
        "",
        "|优先级|课程成交（course）|按余数补股（pro_rata_remainders）|",
        "|---|---|---|",
    ]
    for mode in ("monthly", "fixed"):
        lines.append(
            "|**" + LABELS[mode] + "**|" + "|".join(cell(table, mode, p) for p in (COURSE, REM)) + "|"
        )
    lines += [
        "",
        "每行末尾的比例为 **conditional placebo exceedance rate**，包含同值。"
        "百分位从低到高，同值计半。分位数线性插值，先比较再显示舍入。"
        "回撤改善等于同组 A 的正回撤幅度减去比较组合的正回撤幅度，越大表示回撤越小。"
        "换手和 Jaccard 的达到率仅比较数值大小。",
        "",
        f"开发期四格的 CAGR 达到率为 {span('dev', 'CAGR')}，回撤改善达到率为 {span('dev', 'MDD_improvement')}。"
        "验证期从课程成交改为余数补股时，随机路径达到或超过 B 的 CAGR 的比例，"
        f"在月度优先级下为 {rate('monthly', COURSE, 'val', 'CAGR')} → {rate('monthly', REM, 'val', 'CAGR')}，"
        f"在固定优先级下为 {rate('fixed', COURSE, 'val', 'CAGR')} → {rate('fixed', REM, 'val', 'CAGR')}。"
        f"验证期四格的回撤改善达到率为 {span('val', 'MDD_improvement')}。",
        "",
        "## 固定优先级与正式 B 的距离",
        "",
        "从月度改为固定，分别比较随机中位数与同成交规则 B 的绝对差，越小越接近。",
        "",
        *compare(table),
        "",
        "两期、两种成交规则下，固定优先级都让年换手和 Jaccard 的中位数更接近正式 B。"
        "正式 B 的名单仍比绝大多数随机名单稳定，不能单独识别估值判断的作用。",
        "",
        "## 对照与复核",
        "",
    ]
    for s in SPLITS:
        pairs = []
        for pol in (COURSE, REM):
            ref = refs[s, pol]
            x = [f"{fmt(ref['A_' + m])}% / {fmt(ref['B_' + m])}%" for m in ("CAGR", "MDD")]
            pairs.append(f"{LABELS[pol]}的 A / B 年化收益率为 {x[0]}，最大回撤幅度为 {x[1]}")
        lines += [f"- **{SPLIT_NAMES[s]}期**　" + "。".join(pairs) + "。"]
    lines += [
        "",
        "正式 A 为 selection，B 为 two_of_three。均读取[实验 1](paths_execution.csv)同区间、同成交规则的对照。"
        "开发期为 2017-01-03 至 2021-12-31，验证期为 2022-01-03 至 2023-12-29。"
        "仅使用已核验的隔离工作区，未运行 test。整股、现金、每侧 6 bp 成本和原排名均保持不变。",
        "",
        "路径编号 0–499，种子 20262434。按实验 3 的排名组 1–10、11–20、21+ 匹配每周合格剔除数，"
        "各组取 SHA-256 最小的相应数量。月度时间键为 YYYY-MM，固定键为 all。"
        "固定的是同一股票的优先级，候选、分组和每周配额仍会变动。",
        "",
        "重合率是同一区间相邻两周合格剔除集合的交并比均值，跨月保留，两周都为空时取 1。"
        "已逐周核验[剔除配额](placebo_counts.csv)，用独立排序重建所有成功路径的名单，核对 Jaccard 和新路径的名单摘要。"
        "同一优先级下的两种成交规则使用相同名单。分布只反映本样本内的成交和剔除机制，不能用于推断未来收益区间或统计显著性。",
        "",
        "[2×2 数值表](table_followup.csv)按优先级分行、成交规则分列，保留未舍入值、同值数及达到数，比例为 0–1。"
        "回撤改善列以 A 自身改善为 0，A 没有剔除名单。"
        "[新增路径](paths_followup.csv)包含同组 A、B、随机组合和相对 A 的差值。"
        "原[实验 3 路径](paths_placebo.csv)与[原方案](protocol.json)保留。",
        "",
        "使用原环境与已核验的截断工作区，在本目录执行以下命令。已有路径按组、区间和编号续跑。"
        "设置 OVERNIGHT_RERUN=1 可在忽略目录中独立复现。",
        "",
        "```bash",
        "export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1",
        'python -u followup.py "$work" --workers 3',
        'python -u followup_report.py "$work"',
        "```",
    ]
    atomic(OUT / "FOLLOWUP.md", "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    check_frozen()
    work = check_workspace(args.workspace)
    refs = controls()
    data = read_paths(refs)
    table = statistics(data, refs)
    verify_masks(work, data)
    check_frozen()
    export(table)
    report(data, refs, table)
    print(f"Prepared {len(table)} metric comparisons using {len(data)} records.")


if __name__ == "__main__":
    main()
