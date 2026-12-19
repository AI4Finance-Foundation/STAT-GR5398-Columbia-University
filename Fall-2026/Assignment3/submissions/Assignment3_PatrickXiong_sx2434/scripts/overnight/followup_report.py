"""Build the 2x2 table from saved values. Verify memberships only, with no portfolio replay."""

import argparse
import hashlib
import math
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
from summarize import describe

EXISTING = DESIGN["existing"]["id"]
COURSE, REM = "course", "pro_rata_remainders"
CELLS = {EXISTING: ("monthly", COURSE), **GROUPS}
NAMES = ("CAGR", "MDD_improvement", "Sharpe", "Calmar", "annual_turnover", "Jaccard")
UNITS = ["%", "pp", "ratio", "ratio", "times/year", "fraction"]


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
    if max(r["failed"] / N for r in table.values()) > 0.01:
        print("Warning: more than 1% of paths failed in at least one cell.")
    failed = sum(r["status"] == "failed" for r in data.values())
    print(f"Prepared {len(table)} metric comparisons using {len(data)} records ({failed} failed).")


if __name__ == "__main__":
    main()
