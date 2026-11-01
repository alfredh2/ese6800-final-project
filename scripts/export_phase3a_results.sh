#!/usr/bin/env bash
# Copy small Phase 3A artifacts (analysis tables/plots, target diagnostics JSON) into tracked docs/phase3a/.
set -e
mkdir -p docs/phase3a/analysis docs/phase3a/targets
cp results/phase3a/analysis/*.md results/phase3a/analysis/*.png results/phase3a/analysis/*.json docs/phase3a/analysis/
for d in results/phase3a/targets/*/; do n=$(basename "$d"); cp "$d"diagnostics.json docs/phase3a/targets/$n.diagnostics.json; done
