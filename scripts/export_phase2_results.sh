#!/usr/bin/env bash
# Copy small Phase 2 analysis artifacts from gitignored results/analysis into tracked docs/phase2/.
# Per-checkpoint metric JSONs of the pair analyses are large and regenerable (scripts/analyze_pair.py); not copied.
set -e
for d in results/analysis/*/; do
  n=$(basename "$d"); [ "$n" = pairs ] && continue
  mkdir -p docs/phase2/$n; cp "$d"*.png "$d"*.json docs/phase2/$n/ 2>/dev/null || true
done
P=results/analysis/pairs; mkdir -p docs/phase2/pairs
cp $P/*.png $P/pairs_summary.md $P/pairs_summary.json docs/phase2/pairs/
for d in $P/*/; do
  n=$(basename "$d"); mkdir -p docs/phase2/pairs/$n; cp "$d"*.png "$d"summary.json docs/phase2/pairs/$n/
done
