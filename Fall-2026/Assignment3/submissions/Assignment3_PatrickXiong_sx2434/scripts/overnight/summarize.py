"""Summarize saved path records only. Percentile ties receive half weight."""
import json

import numpy as np
import pandas as pd

from study_io import DIFFS, METRICS, OUT, SPLITS, atomic, differences, require

UNITS = dict(CAGR="%", MDD="%", Sharpe="ratio", Calmar="ratio",
             annual_turnover="times/year", trades="count", Jaccard="fraction")


def describe(values, reference, *, difference=False, placebo=False):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return {}
    require(np.isfinite(x).all(), "Non-finite metric in successful paths")
    q025, q05, median, q95, q975 = np.quantile(x, [.025, .05, .50, .95, .975], method="linear")
    return dict(mean=x.mean(), median=median, q05=q05, q95=q95, q025=q025, q975=q975,
                fraction_gt_zero=(x > 0).mean() if difference else None,
                reference_percentile=100 * ((x < reference).sum() + .5 * (x == reference).sum()) / len(x),
                conditional_placebo_exceedance_rate=(x >= reference).mean() if placebo else None)


def summarize():
    rows, errors = [], []
    baseline = json.loads((OUT / "reproduction.json").read_text())["baseline"]
    for name in ("execution", "placebo", "order"):
        path = OUT / f"paths_{name}.csv"
        if not path.is_file():
            continue
        frame = pd.read_csv(path, float_precision="round_trip")
        require(not frame.duplicated(["split", "path_id"]).any(), "Duplicate path")
        for attempt in (1, 2):
            for r in frame[frame[f"error_{attempt}"].notna()].to_dict("records"):
                errors.append(dict(experiment=name, split=r["split"], path_id=r["path_id"],
                                   attempt=attempt, error=r[f"error_{attempt}"], final_status=r["status"]))
        for split in SPLITS:
            paths = frame[frame.split == split]
            if paths.empty:
                continue
            a, b = baseline[split]["A"], baseline[split]["B"]
            diff = differences(b, a)
            if name == "execution":
                for (policy, arm), block in paths.groupby(["policy", "arm"], sort=False):
                    require(len(block) == 1, "Repeated execution configuration")
                    record = block.iloc[0]
                    for m, key in zip(METRICS, DIFFS, strict=True):
                        for contrast in ([False, True] if arm == "B" else [False]):
                            value = record[key if contrast else m]
                            ok = int(pd.notna(value))
                            rows.append(dict(experiment=name, split=split, policy=policy,
                                             series="B-A" if contrast else arm,
                                             metric=key if contrast else m,
                                             unit="pp" if contrast and m in ("CAGR", "MDD") else UNITS[m],
                                             baseline_A=a[m], baseline_B=b[m], baseline_difference=diff[key],
                                             reference=diff[key] if contrast else baseline[split][arm][m],
                                             attempted=1, n=ok, failed=1-ok, value=value))
                continue
            valid = paths[paths.status == "ok"]
            placebo = name == "placebo"
            common = dict(experiment=name, split=split, policy="course" if placebo else "random_buys",
                          attempted=len(paths), n=len(valid), failed=len(paths)-len(valid))
            for m, key in zip(METRICS, DIFFS, strict=True):
                for series in (["P", "P-A"] if placebo else ["A", "B", "B-A"]):
                    contrast = "-" in series
                    ref = diff[key] if contrast else (a[m] if series == "A" else b[m])
                    field = key if contrast else f"{series}_{m}"
                    desc = describe(valid[field], ref, difference=contrast, placebo=placebo)
                    rows.append(dict(**common, series=series, metric=key if contrast else m,
                                     unit="pp" if contrast and m in ("CAGR", "MDD") else UNITS[m],
                                     baseline_A=a[m], baseline_B=b[m], baseline_difference=diff[key],
                                     reference=ref, **desc))
            if placebo:
                j = json.loads((OUT / "formal_exclusions.json").read_text())[split]["Jaccard"]
                rows.append(dict(**common, series="P", metric="Jaccard", unit=UNITS["Jaccard"],
                                 baseline_B=j, reference=j, **describe(valid.Jaccard, j, placebo=True)))
    atomic(OUT / "summary.csv", pd.DataFrame(rows).to_csv(index=False))
    columns = ["experiment", "split", "path_id", "attempt", "error", "final_status"]
    atomic(OUT / "errors.csv", pd.DataFrame(errors, columns=columns).to_csv(index=False))


if __name__ == "__main__":
    summarize()
