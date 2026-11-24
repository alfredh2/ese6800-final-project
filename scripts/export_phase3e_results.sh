#!/usr/bin/env bash
# Copy small frequency-guided-KD pilot outputs from the gitignored results/ into docs/phase3e/.
set -e
mkdir -p docs/phase3e
cp results/phase3e/{pilot_summary.json,pilot_summary.md,pilot.png,prep.json,bench_clean.json,equivalence.json} docs/phase3e/
