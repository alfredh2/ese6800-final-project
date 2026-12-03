#!/usr/bin/env bash
# Run the frozen per-pair analysis for all 30 pairs (3 configs x seeds 100..109) into results/analysis/all_pairs.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
for c in A B C; do for s in 100 101 102 103 104 105 106 107 108 109; do
  [ -f results/analysis/all_pairs/${c}_${s}/summary.json ] && continue
  $PY scripts/analyze_pair.py $c $s results/analysis/all_pairs > /dev/null
  echo "done $c $s"
done; done
