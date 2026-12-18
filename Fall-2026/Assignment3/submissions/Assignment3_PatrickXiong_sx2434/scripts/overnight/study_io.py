"""File and environment guards shared by the parent and spawned workers."""
import ast
import hashlib
import json
import os
import sys
from datetime import date
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "rerun"  # Keep the archived results read-only.
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
SPLITS = {k: tuple(map(date.fromisoformat, bounds))
          for k, bounds in PROTOCOL["data"]["splits"].items()}
CUTOFF = date(2023, 12, 29)
ARMS = {"A": "A_selection", "B": "B_valuation"}
METRICS = tuple(PROTOCOL["metrics"]["fields"])
DIFFS = tuple("MDD_improvement" if k == "MDD" else "delta_" + k for k in METRICS)
SOURCE = Path("valuation_candidate/source_code")
COMMON = Path("Opus_handoff/strategy_research/common.py")
PLAN = Path("vote_bottleneck_review/frozen_1p983/anet_execution/pro_rata/replay_val.py")
LEDGER = SOURCE / "output/test_runs.jsonl"
PINNED = {
    SOURCE / "portfolio/backtester.py": "11e46d554fde566e1e5b0244586ed534cd52f2faaca04c6a863dc15d92e140e9",
    SOURCE / "portfolio/hooks.py": "96093980d57877fabbde5302e293d04ccc9e15bde437bf6ad971f9f883ae83e7",
    SOURCE / "valuation/student_valuation.py": "343a5cd28b30b8351d9fe159af8d4822faec243a5710dc8cd570dc46b95dda40",
    SOURCE / "selection/strategy.py": "51834b83c0a774d04eed2d6c230c51a7bdcafd959cc0543fd9e86a1746b3ef41",
    SOURCE / "selection/configs/growth.json": "559281b687879029fa1d5899a9721efb63ca36467d9902da32e869b7176cccd3",
    SOURCE / "run_portfolio.py": "031c8b3fd897578009003f4e385963c5a874ed1768a0e2f15be3d617d006495a",
    SOURCE / "shared/metrics.py": "bc48740cec6719ddc2bf86d3dc44a3c034232d666b07bb90e225b68b24eadde4",
    COMMON: "40c15cce39681287c4aced47a3aeaab4a0032bbb344d402578d7514715fd3034",
    PLAN: "9c81966a1523842199953d266f5644d82cd85b82e843f0a386b2f94b2078125a",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def environment():
    require(sys.version_info[:3] == (3, 12, 14), sys.version)
    require(os.environ.get("PYTHONHASHSEED") == "0" and sys.flags.hash_randomization == 0,
            "Set PYTHONHASHSEED=0 before starting Python")
    require(not sys.flags.optimize, "Run with assertions enabled")
    for spec in (HERE / "requirements_freeze.txt").read_text().splitlines():
        name, expected = spec.split("==")
        require(version(name) == expected, f"{name} must be {expected}")
    require(SPLITS == {"dev": (date(2017, 1, 3), date(2021, 12, 31)),
                       "val": (date(2022, 1, 3), CUTOFF)}, "Unexpected split")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_archive():
    """Check the distributed copy in place of the private branch's Git history."""
    for line in (HERE / "archive.sha256").read_text().splitlines():
        digest, filename = line.split("  ", 1)
        require(sha(HERE / filename) == digest, f"Changed archive file: {filename}")


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + ".tmp")
    with temp.open("wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def write_json(path, obj):
    atomic(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_function(path, name, **bindings):
    """Compile a single upstream definition without importing its driver."""
    block, = [n for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == name]
    exec(compile(ast.Module([block], type_ignores=[]), str(path), "exec"), bindings)
    return bindings[name]


def fingerprints(work):
    source = work / SOURCE
    paths = [work / LEDGER, work / PLAN, work / COMMON, source / "run_portfolio.py"]
    for group in ("data", "student_data", "shared", "portfolio", "selection", "valuation", "timing"):
        paths.extend(p for p in (source / group).rglob("*") if p.is_file()
                     and p.suffix in (".py", ".json", ".parquet", ".db"))
    paths.extend((work / "formal").glob("*.csv"))
    result = {}
    for path in sorted(paths):
        require(path.resolve() == path and path.is_file(), f"Need a local file at {path}")
        result[str(path.relative_to(work))] = sha(path)
    for relative, expected in PINNED.items():
        require(result.get(str(relative)) == expected, f"Unexpected course revision in {relative}")
    return result


def activate(work, *, need_baseline=False, worker=False):
    environment()
    work = Path(work).resolve()
    source = work / SOURCE
    manifest = json.loads((work / "bounded.json").read_text())
    require(manifest["cutoff"] == str(CUTOFF) and
            manifest["course_commit"] == PROTOCOL["course_commit"], "Unverified workspace")
    if not worker:
        require(fingerprints(work) == manifest["sha256"], "Prepared inputs or ledger changed")
    require((source / "data").resolve() == source / "data", "No link to a raw data directory")
    if need_baseline:
        baseline = json.loads((work / "baseline.json").read_text())
        require(baseline["passed"] and baseline["workspace_sha256"] == sha(work / "bounded.json")
                and baseline["drops_sha256"] == sha(work / "formal_drops.json"),
                "Reproduce the four formal portfolios first")
    os.chdir(source)
    sys.path.insert(0, str(source))
    from shared.periods import PERIODS
    from selection.config import DATA
    require(DATA == source / "data" and all(PERIODS[k] == v for k, v in SPLITS.items()),
            "Wrong source or period definition")
    return work


def differences(values, reference):
    from decimal import Decimal
    result = {}
    for metric, key in zip(METRICS, DIFFS, strict=True):
        gap = Decimal(str(values[metric])) - Decimal(str(reference[metric]))
        result[key] = int(gap) if metric == "trades" else float(-gap if metric == "MDD" else gap)
    return result


def metrics(run, turnover):
    from shared.metrics import performance
    import math
    stats = performance(run.equity)
    result = dict(CAGR=float(stats["cagr_pct"]), MDD=abs(float(stats["max_drawdown_pct"])),
                  Sharpe=float(stats["sharpe"]), Calmar=float(stats["calmar"]),
                  annual_turnover=turnover(run), trades=len(run.trades))
    require(all(math.isfinite(x) for x in result.values()), "Non-finite portfolio metric")
    return result


def compare_nav(actual, target, trades, label):
    import numpy as np
    require(actual.index.equals(target.index) and actual.index.is_unique,
            f"{label} calendar mismatch: {actual.index.symmetric_difference(target.index)[:1]}")
    errors = (actual - target).abs()
    bad = errors[~np.isfinite(errors) | (errors > 1e-6)]
    if len(bad):
        first = bad.index[0]
        latest = trades[trades.date.astype(str) <= str(first.date())]
        orders = [] if latest.empty else latest[latest.date == latest.date.iloc[-1]].to_dict("records")
        raise ValueError(f"{label} first NAV difference {first.date()}, {actual.loc[first]} vs "
                         f"{target.loc[first]}, latest fills in course order {orders}")
    return float(errors.max())
