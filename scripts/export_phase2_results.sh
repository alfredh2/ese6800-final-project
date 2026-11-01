#!/usr/bin/env bash
# Copy small Phase 2 analysis artifacts from gitignored results/analysis into tracked docs/phase2/.
set -e
for d in results/analysis/*/; do
  n=$(basename "$d"); mkdir -p docs/phase2/$n
  cp "$d"*.png "$d"*.json docs/phase2/$n/ 2>/dev/null || true
done
