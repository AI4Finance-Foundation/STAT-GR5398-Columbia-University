"""Run after reproduction/prepare.py. Inspect only bounded inputs and dev/val references."""
import argparse
import shutil
import sqlite3
import subprocess
from pathlib import Path

from study_io import (ARMS, CUTOFF, HERE, LEDGER, PROTOCOL, SOURCE, SPLITS,
                      environment, fingerprints, require, sha, write_json)


def audit_dates(work):
    import pandas as pd
    source = work / SOURCE
    maxima = {}
    for group in ("data", "student_data"):
        for path in sorted((source / group).rglob("*.parquet")):
            columns = ["month", "cutoff"] if path.name == "monthly_scores.parquet" else ["date"]
            frame = pd.read_parquet(path, columns=columns)
            for col in columns:
                dates = pd.to_datetime(frame[col])
                key = f"{path.relative_to(source)}.{col}"
                require(len(dates) and dates.notna().all() and dates.max().date() <= CUTOFF, key)
                maxima[key] = str(dates.max().date())
            if columns[0] == "month":
                require((pd.to_datetime(frame.cutoff) < pd.to_datetime(frame.month)).all(),
                        "Selection cutoff must precede scoring month")
    database = source / "data/fundamentals.db"
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as conn:
        for table, field in (("fundamental_data", "datadate"),
                             ("fundamental_data", "accepted_date"),
                             ("fundamental_data", "filing_date"),
                             ("universe_membership", "snapshot_date"),
                             ("symbol_changes", "change_date")):
            latest, = conn.execute(f"SELECT MAX({field}) FROM {table}").fetchone()
            require(latest and latest[:10] <= str(CUTOFF), f"{table}.{field}")
            maxima[f"{table}.{field}"] = latest
        label, = conn.execute("SELECT max(datadate) FROM fundamental_data "
                              "WHERE y_return IS NOT NULL").fetchone()
        require(label <= "2023-03-31", "Unmasked training labels")
        maxima["fundamental_data.last_label_quarter"] = label
    require(maxima["data/prices/daily_adjusted.parquet.date"] == str(CUTOFF),
            "Missing final session")
    return maxima


def record(course, work):
    environment()
    require(not work.is_relative_to(course) and not work.is_relative_to(HERE.parent),
            "Use a new scratch directory outside both repositories")
    require(not (work / "bounded.json").exists(), "This workspace has already been sealed")
    commit = subprocess.check_output(["git", "-C", course, "rev-parse", "HEAD"], text=True).strip()
    require(commit == PROTOCOL["course_commit"], "Use the pinned course commit")
    submission = course / PROTOCOL["submission"]
    require(sha(submission / "reproduction/prepare.py") ==
            "d0dc908497d1f50df55a3df2382f4a2ac3f1e46c14019cf3826a4ba69ce29ea0", "prepare.py changed")
    require(sha(submission / "reproduction/research/Jiao_delivery/bonus_handoff/prepare_bonus.py") ==
            "65659bc0910e45a1189656140bace9c045055f8d837e8837e97d0c21c33564b3", "prepare helper changed")
    require(sha(submission / "output/test_runs.jsonl") == sha(work / LEDGER), "Copied ledger changed")
    formal = work / "formal"
    formal.mkdir(exist_ok=True)
    for split in SPLITS:
        for suffix in ("rules", *(arm + "_equity" for arm in ARMS.values())):
            path = submission / "output/formal" / f"{split}_{suffix}.csv"
            shutil.copyfile(path, formal / path.name)
    hashes = fingerprints(work)
    dates = audit_dates(work)
    write_json(work / "bounded.json", dict(course_commit=commit, cutoff=str(CUTOFF),
                                           maxima=dates, sha256=hashes))
    print("Verified bounded workspace", dates, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("course", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    record(args.course.resolve(), args.work.resolve())
