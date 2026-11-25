#!/usr/bin/env bash
# Copy the small final-evaluation outputs (baseline ladder, systems accounting, mechanistic analysis) from the gitignored results/ into docs/final/.
# Regenerate first with: run_ladder.py, bench_ladder.py, analyze_ladder.py, run_ladder_dense.py [--all], analyze_fast_students.py [--all|--summarize].
set -e
mkdir -p docs/final
cp results/ladder/{ladder_summary.json,ladder_summary.md,ladder.png,bench_clean.json,mech_summary.json,mech_summary.md,mech.png} docs/final/
cp results/ladder_run.log docs/final/ladder_run.log
cp results/ladder_dense.log docs/final/ladder_dense_run.log
