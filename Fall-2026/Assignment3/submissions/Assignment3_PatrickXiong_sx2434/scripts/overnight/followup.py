"""Run only the three new cells in protocol_followup.json. Original outputs are read-only."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bound import audit_dates
from experiments import save_csv
from replay import PLACEBO_SEED, Replay, jaccard, ordered, priority
from study_io import (
    DIFFS,
    HERE,
    LEDGER,
    METRICS,
    OUT,
    PROTOCOL,
    SPLITS,
    activate,
    differences,
    environment,
    require,
    sha,
    verify_archive,
)

PROTOCOL_PATH = HERE / "protocol_followup.json"
PLAN = json.loads(PROTOCOL_PATH.read_text())
DESIGN = PLAN["design"]
GROUPS = {g["id"]: (g["priority"], g["policy"]) for g in DESIGN["new_groups"]}
N = DESIGN["paths_per_split_per_group"]
BATCH = PLAN["operations"]["checkpoint"]
SEED = DESIGN["seed"]
PATHS = OUT / "paths_followup.csv"
COLUMNS = [
    "group",
    "priority",
    "policy",
    "split",
    "path_id",
    "seed",
    "status",
    "error_1",
    "error_2",
    *[f"{arm}_{name}" for arm in ("A", "B", "P") for name in METRICS],
    *DIFFS,
    "B_MDD_improvement",
    "Jaccard",
    "B_Jaccard",
    "exclusions_sha256",
]
WORKER = None


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_frozen():
    environment()
    verify_archive()
    require(sha(HERE / "protocol.json") == PLAN["parent_protocol_sha256"], "Parent protocol changed")
    require(
        PLAN["data"]["splits"] == PROTOCOL["data"]["splits"]
        and SEED == PLACEBO_SEED == 20262434
        and DESIGN["path_id_inclusive"] == [0, N - 1]
        and N * len(GROUPS) * len(SPLITS) == DESIGN["total_new_paths"] == 3000,
        "Plan mismatch",
    )


def check_workspace(path):
    # Verify identity before importing any course code or opening a price file.
    work = path.resolve()
    require(
        sha(work / "bounded.json") == PLAN["data"]["workspace_sha256"]
        and sha(work / "formal_drops.json") == PLAN["data"]["formal_drops_sha256"],
        "Use the sealed workspace from experiments 1–3",
    )
    work = activate(work, need_baseline=True)
    baseline = json.loads((HERE / "reproduction.json").read_text())
    # Each new machine has different wall-clock times. Retain all economic,
    # data boundary, mask, NAV reconciliation and ledger checks.
    actual = json.loads((work / "baseline.json").read_text())
    for result in (actual, baseline):
        for split in result["baseline"].values():
            for arm in split.values():
                del arm["elapsed_sec"]
    require(
        actual == baseline and sha(work / "baseline.json") == sha(OUT / "reproduction.json")
        and audit_dates(work) == baseline["input_maxima"]
        and sha(work / LEDGER) == baseline["ledger_sha256"],
        "Boundary or ledger mismatch",
    )
    return work


def controls():
    source = rows(HERE / "paths_execution.csv")
    refs = {}
    formal = json.loads((HERE / "formal_exclusions.json").read_text())
    for split in SPLITS:
        for policy in ("course", "pro_rata_remainders"):
            ref = {"B_Jaccard": formal[split]["Jaccard"]}
            for arm in ("A", "B"):
                (row,) = [
                    r for r in source if (r["split"], r["policy"], r["arm"]) == (split, policy, arm)
                ]
                require(row["status"] == "ok", "Missing execution baseline")
                ref.update({arm + "_" + m: (int if m == "trades" else float)(row[m]) for m in METRICS})
                if arm == "B":
                    ref["B_MDD_improvement"] = float(row["MDD_improvement"])
            require(
                abs(ref["A_MDD"] - ref["B_MDD"] - ref["B_MDD_improvement"]) < 1e-12,
                "Drawdown reference mismatch",
            )
            refs[split, policy] = ref
    return refs


def fixed_masks(groups, path_id):
    """The only change to the experiment 3 stratified draw is time_key = 'all'."""
    cache = {}

    def score(symbol):
        if symbol not in cache:
            cache[symbol] = priority(SEED, path_id, DESIGN["time_key"]["fixed"], symbol)
        return cache[symbol]

    masks = {}
    for day, strata in groups.items():
        chosen = set()
        for names, k in strata:
            if k:
                chosen.update(ordered(names, score)[:k])
            require(len(chosen.intersection(names)) == k, f"Wrong stratum count on {day}")
        masks[day] = chosen
    return masks


def digest(masks):
    # Sorting is only for a canonical checksum of the membership lists.
    encoded = json.dumps(
        [(d.isoformat(), sorted(mask)) for d, mask in masks.items()], separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def check_quotas(ctx):
    counts = rows(HERE / "placebo_counts.csv")
    official = json.loads((HERE / "formal_exclusions.json").read_text())
    for split in SPLITS:
        actual, stats = ctx.removal_audit(split)
        archive = [r for r in counts if r["split"] == split]
        require(
            stats == official[split] and [{k: str(v) for k, v in r.items()} for r in actual] == archive,
            "Weekly counts differ from the experiment 3 cache",
        )


def start_worker(work):
    global WORKER
    WORKER = Replay(work, worker=True)
    check_quotas(WORKER)


def simulate(group, split, path_id):
    require(split in SPLITS and path_id in range(N), "Invalid follow-up path")
    cadence, policy = GROUPS[group]
    if cadence == "monthly":
        masks = WORKER.placebo(split, path_id)
    else:
        masks = fixed_masks(WORKER.groups(split), path_id)
    # Each call starts from cash. No new A, B or monthly/course runs.
    _, metrics, _ = WORKER.run(split, masks, policy)
    return {
        **{"P_" + m: metrics[m] for m in METRICS},
        "Jaccard": jaccard(list(masks.values())),
        "exclusions_sha256": digest(masks),
    }


def checkpoint(refs):
    records = {}
    if PATHS.exists():
        for r in rows(PATHS):
            g, s, i = r["group"], r["split"], int(r["path_id"])
            require(
                list(r) == COLUMNS
                and r["status"] in ("ok", "failed")
                and (g, s, i) not in records
                and i in range(N)
                and int(r["seed"]) == SEED
                and (r["priority"], r["policy"]) == GROUPS[g],
                "Invalid checkpoint",
            )
            require(
                all(float(r[k]) == v for k, v in refs[s, r["policy"]].items()),
                "Checkpoint references differ",
            )
            records[g, s, i] = r
    return records


def record(pool, job, key, refs):
    g, s, i = key
    cadence, policy = GROUPS[g]
    ref = refs[s, policy]
    r = dict(
        group=g,
        priority=cadence,
        policy=policy,
        split=s,
        path_id=i,
        seed=SEED,
        status="failed",
        error_1="",
        error_2="",
        **ref,
    )
    for attempt in (1, 2):
        try:
            output = job.result()
            values = {m: output["P_" + m] for m in METRICS}
            gap = differences(values, {m: ref["A_" + m] for m in METRICS})
            require(0 <= output["Jaccard"] <= 1 and values["MDD"] >= 0, "Invalid metric")
            r.update(status="ok", **output, **gap)
            break
        except Exception as exc:
            r[f"error_{attempt}"] = f"{type(exc).__name__}: {exc}"
            if attempt == 1:
                job = pool.submit(simulate, *key)
    return r


def run(work, workers):
    refs = controls()
    records = checkpoint(refs)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=start_worker,
        initargs=(work,),
    ) as pool:
        for g in PLAN["operations"]["execution_order"]:
            for split in SPLITS:
                pending = [(g, split, i) for i in range(N) if (g, split, i) not in records]
                for offset in range(0, len(pending), BATCH):
                    jobs = {
                        key: pool.submit(simulate, *key) for key in pending[offset : offset + BATCH]
                    }
                    for key, job in jobs.items():
                        records[key] = record(pool, job, key, refs)
                    save_csv(PATHS, [records[k] for k in sorted(records)], COLUMNS)
                    done = [r for (group, s, _), r in records.items() if (group, s) == (g, split)]
                    print(
                        f"{g} {split} {len(done)}/{N} failed={sum(r['status'] == 'failed' for r in done)} "
                        f"saved={len(records)}/{DESIGN['total_new_paths']}",
                        flush=True,
                    )
    require(len(records) == DESIGN["total_new_paths"], "Missing IDs")
    require(
        sha(work / LEDGER) == json.loads((HERE / "reproduction.json").read_text())["ledger_sha256"],
        "Ledger changed",
    )
    check_frozen()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument(
        "--workers", type=int, default=3, choices=range(1, PLAN["operations"]["max_workers"] + 1)
    )
    args = parser.parse_args()
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        require(os.environ.get(var) == "1", f"Set {var}=1 before launch")
    check_frozen()
    run(check_workspace(args.workspace), args.workers)
