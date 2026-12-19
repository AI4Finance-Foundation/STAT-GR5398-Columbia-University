"""Parent-only checkpointing and the three ordered research stages."""
import argparse
import csv
import io
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from replay import Replay
from study_io import (ARMS, DIFFS, HERE, LEDGER, METRICS, OUT, PROTOCOL, SOURCE, SPLITS,
                      activate, atomic, compare_nav, differences, require, sha, verify_archive, write_json)

WORKER = None
BATCH = PROTOCOL["operations"]["checkpoint_every"]
POLICIES = PROTOCOL["experiments"]["1"]["policies"]
STATUS = ["status", "error_1", "error_2"]


def initialize(work):
    global WORKER
    WORKER = Replay(work, worker=True)


def one_path(experiment, split, path_id):
    return WORKER.path(experiment, split, path_id)


def save_csv(path, rows, columns=None):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, stream.getvalue())


def read_paths(name):
    path = OUT / f"paths_{name}.csv"
    if not path.exists():
        return {}
    records = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["split"], int(row["path_id"])
            require(key[0] in SPLITS and 0 <= key[1] < 500 and key not in records
                    and row["status"] in ("ok", "failed"), f"Invalid checkpoint {key}")
            records[key] = row
    return records


def check_default(work, split, arm, run):
    import pandas as pd
    name = f"{split}_{ARMS[arm]}"
    prior = work / SOURCE / "output" / name
    nav = pd.read_csv(prior / "equity.csv", index_col=0, parse_dates=True, float_precision="round_trip").equity
    error = compare_nav(run.equity, nav, run.trades, name)
    require(run.trades.to_csv(index=False) == (prior / "trades.csv").read_text(),
            f"{name} course trades differ, including order")
    return dict(sessions=len(nav), max_abs_nav_error_usd=error, identical_fills=True)


def execution(work, signature):
    import pandas as pd
    ctx = Replay(work)
    checks, rows, daily, fills = {}, [], [], []
    for i, policy in enumerate(POLICIES):
        if i:
            require(len(checks) == 4, "All four course checks must pass first")
        for split in SPLITS:
            a = None
            for j, arm in enumerate(ARMS):
                label = f"{split}_{arm}"
                row = dict(split=split, path_id=2*i+j, policy=policy, arm=arm, status="failed")
                removed = ctx.formal[split] if arm == "B" else None
                for attempt in (1, 2):
                    try:
                        run, values, constrained = ctx.run(split, removed, policy)
                        if policy == "course":
                            checks[label] = check_default(work, split, arm, run)
                            require(all(values[k] == ctx.baseline[split][arm][k] for k in METRICS),
                                    f"{label} course metrics differ")
                        if arm == "A":
                            a = values
                        row.update(status="ok", **values, constrained_weeks=constrained if i else "")
                        if a is not None:
                            row.update(differences(values, a))
                        keys = dict(split=split, policy=policy, arm=arm)
                        daily.append(run.equity.rename_axis("date").reset_index().assign(**keys))
                        fills.append(run.trades.assign(**keys, fill_id=range(len(run.trades))))
                        break
                    except Exception as exc:
                        row[f"error_{attempt}"] = f"{type(exc).__name__}: {exc}"
                        if attempt == 2 and policy == "course":
                            write_json(OUT / "course_failure.json", row)
                            raise
                rows.append(row)
        if policy == "course":
            print("Four course replays matched daily NAV and trade records. Proceeding to pro rata.")
    save_csv(OUT / "paths_execution.csv", rows,
             ["split", "path_id", "policy", "arm", *STATUS, *METRICS, *DIFFS, "constrained_weeks"])
    for part, frames in (("daily", daily), ("trades", fills)):
        atomic(OUT / f"{part}_execution.csv", pd.concat(frames, ignore_index=True).to_csv(index=False))
    write_json(OUT / "execution_checks.json", dict(signature=signature, checks=checks))
    print(f"Execution complete: {sum(r['status']=='ok' for r in rows)}/{len(rows)}")


def save_matches(work):
    ctx = Replay(work)
    rows, formal = [], {}
    for split in SPLITS:
        group_rows, formal[split] = ctx.removal_audit(split)
        rows.extend(group_rows)
    save_csv(OUT / "placebo_counts.csv", rows)
    write_json(OUT / "formal_exclusions.json", formal)


def simulation(work, experiment, until, workers, signature):
    prior = json.loads((OUT / "execution_checks.json").read_text())
    require(prior["signature"] == signature and len(prior["checks"]) == 4,
            "First complete execution under the same protocol and inputs")
    if experiment == "order":
        completed = read_paths("placebo")
        require(all((s, i) in completed for s in SPLITS for i in range(until)),
                "Finish the matching placebo stage first")
    else:
        save_matches(work)
    records = read_paths(experiment)
    other = "P" if experiment == "placebo" else "B"
    fields = ["split", "path_id", *STATUS, *(f"A_{m}" for m in METRICS),
              *(f"{other}_{m}" for m in METRICS), *DIFFS]
    if experiment == "placebo":
        fields.append("Jaccard")
    for row in records.values():
        require(list(row) == fields, "Schema mismatch in checkpoint")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=initialize, initargs=(work,)) as pool:
        for split in SPLITS:
            pending = [i for i in range(until) if (split, i) not in records]
            for offset in range(0, len(pending), BATCH):
                batch = pending[offset:offset+BATCH]
                jobs = {i: pool.submit(one_path, experiment, split, i) for i in batch}
                for i, job in jobs.items():
                    row = dict(split=split, path_id=i, status="failed")
                    for attempt in (1, 2):
                        try:
                            values = job.result()
                            require(set(values) == set(fields[5:]), "Incomplete path summary")
                            row.update(status="ok", **values)
                            break
                        except Exception as exc:
                            row[f"error_{attempt}"] = f"{type(exc).__name__}: {exc}"
                            if attempt == 1:
                                job = pool.submit(one_path, experiment, split, i)
                    records[split, i] = row
                ordered = [records[k] for k in sorted(records)]
                save_csv(OUT / f"paths_{experiment}.csv", ordered, fields)
                done = [r for r in ordered if r["split"] == split and int(r["path_id"]) < until]
                print(f"{experiment} {split} {len(done)}/{until} "
                      f"failed={sum(r['status']=='failed' for r in done)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("stage", choices=("execution", "placebo", "order"))
    parser.add_argument("--until", type=int, choices=(200, 500), default=500, help="exclusive path limit")
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    work = activate(args.work, need_baseline=True)
    verify_archive()
    require(sha(OUT / "reproduction.json") == sha(work / "baseline.json"), "Wrong baseline")
    signature = dict(protocol=sha(HERE / "protocol.json"), workspace=sha(work / "bounded.json"),
                     drops=sha(work / "formal_drops.json"))
    if args.stage == "execution":
        execution(work, signature)
    else:
        simulation(work, args.stage, args.until, args.workers, signature)
    info = json.loads((work / "bounded.json").read_text())
    require(sha(work / LEDGER) == info["sha256"][str(LEDGER)], "Ledger changed")
    from summarize import summarize
    summarize()


if __name__ == "__main__":
    main()
