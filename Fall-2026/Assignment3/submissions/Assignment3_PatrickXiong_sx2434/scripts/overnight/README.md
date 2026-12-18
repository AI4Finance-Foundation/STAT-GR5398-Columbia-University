# Overnight checks for the two-vote rule

These scripts reproduce the post hoc checks for the paper. The course code and data preparation are pinned to `dc0f29e5360769aa944fa0f48cecc37512e40bbc`. The original A2 experiments ran on a MacBook Air (Apple silicon, arm64). The overnight work ran on cloud Linux with CPython 3.12.14, hash seed 0, up to three workers and one numerical thread per worker.

**For the paper alone**, use the [build instructions](../../README.md#build-the-paper). The compiled paper, TeX, derived figures and inputs are included. The scripts here are only needed to reproduce the archived portfolio paths from the official data.

## What the files contain

| Design | Protocol | Saved results |
|---|---|---|
| Original fills, proportional fills, monthly-priority exclusions and paired buy order | [Parent protocol](protocol.json) | [Execution](paths_execution.csv), [rank counts](placebo_counts.csv), [monthly paths](paths_placebo.csv), [paired buys](paths_order.csv), [summary](summary.csv) |
| Priority by allocation, before conversion | [Follow-up](protocol_followup.json) | [Other three cells](paths_followup.csv) and [all four cells](table_followup.csv) |
| Validation share exchange | [DISCK](protocol_disck.json) | [Original and converted outcomes](paths_disck.csv) |

Each path CSV summarizes outcomes. No market data bundle, daily execution logs or order ledgers are distributed here. The two sides of a buy-order pair share a path ID. The `monthly_audit` rows in the exchange file record holdings only. They do not supply monthly-priority results after conversion.

## Reproducing the saved paths

These commands describe the original dev/val computation for a separate, clean environment. No simulation was repeated to typeset this revision. Obtain the official archive from [Assignment 2 setup](https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/README.md#2-setup). Set `ZIP` to its absolute path outside the repositories. Start in this directory with Git, Bash, unzip and CPython 3.12.14.

```bash
set -eu
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
scratch="$(mktemp -d)"
course="$scratch/course"
work="$scratch/bounded"
git clone --no-checkout https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University.git "$course"
git -C "$course" checkout --detach dc0f29e5360769aa944fa0f48cecc37512e40bbc
python3.12 -m venv "$scratch/venv"
export A2_PYTHON="$scratch/venv/bin/python"
"$A2_PYTHON" -m pip install -r requirements_freeze.txt
bash run.sh "$work" prepare "$course" "$ZIP"
bash run.sh "$work" reproduce
bash run.sh "$work" execution
bash run.sh "$work" placebo --workers 3
bash run.sh "$work" order --workers 3
bash run.sh "$work" verify
"$A2_PYTHON" -u followup.py "$work" --workers 3
"$A2_PYTHON" -u followup_report.py "$work"
"$A2_PYTHON" -u disck.py "$work" --workers 3
"$A2_PYTHON" disck_report.py
```

The A2 preparation step creates bounded extracts through the end of validation. The scripts compare baseline daily NAVs and trades, record the formal exclusions and check that the copied holdout ledger stays unchanged. The follow-up uses the archived first cell and controls. The exchange uses archived path summaries and rebuilt daily execution records. Compare the new summaries in `rerun/` with the adjacent archived CSVs. Reuse the workspace and checkpoints only when resuming the same computation.

## Portability

The protocols retain the study design, timing and analysis settings. The archived CSVs are unchanged. [The checksum manifest](archive.sha256) covers this distributed copy of the scripts and inputs. `study_io.py` writes to the ignored `rerun/` directory. `experiments.py`, `followup.py` and `disck.py` verify the scripts and inputs against the manifest. The follow-up compares the new baseline with the original after excluding elapsed wall time. It retains the original input, mask, ledger and portfolio checks. The exchange reads the two full execution logs from the local rerun. The portfolio logic, priorities, fees and sampling rules are unchanged.

`followup_report.py` writes `rerun/table_followup.csv`. `disck_report.py` checks the conversion records and prints the comparison. [Figure 7](../../figures/exclusions.pdf) uses [the paper plotting script](../plot_exclusions.py) and the archived fixed-priority validation paths.
