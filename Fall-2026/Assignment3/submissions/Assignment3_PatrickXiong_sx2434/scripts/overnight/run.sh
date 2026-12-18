#!/usr/bin/env bash
set -euo pipefail
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
base="$(cd "$(dirname "$0")" && pwd)"
python="${A2_PYTHON:-python3}"
work="${1:?Usage: run.sh WORK prepare|reproduce|execution|placebo|order|report|verify [args...]}"
stage="${2:?Supply a stage}"
shift 2
case "$stage" in
  prepare)
    course="${1:?Pass the absolute course checkout root}"
    archive="${2:?Pass the path to the official GR5398_A2_data.zip}"
    src="$course/Fall-2026/Assignment2/source_code"
    submission="$course/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687"
    [[ ! -e "$work" && ! -e "$src/data" && -f "$archive" ]] || {
      echo "Need a fresh workspace, a clean course source and the official archive" >&2
      exit 1
    }
    [[ "$(git -C "$course" rev-parse HEAD)" == "dc0f29e5360769aa944fa0f48cecc37512e40bbc" ]]
    unzip -n -q "$archive" 'data/*' -d "$src"
    "$python" "$submission/reproduction/prepare.py" "$src" "$work"
    "$python" "$base/bound.py" "$course" "$work"
    ;;
  reproduce|report|verify)
    exec "$python" -u "$base/$stage.py" "$work" "$@"
    ;;
  execution|placebo|order)
    exec "$python" -u "$base/experiments.py" "$work" "$stage" "$@"
    ;;
  *)
    echo "Unknown stage. No test or forward entry point." >&2
    exit 2
    ;;
esac
