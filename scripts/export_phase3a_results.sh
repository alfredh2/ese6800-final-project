#!/usr/bin/env bash
# Copy small Phase 3A artifacts (analysis tables/plots, target diagnostics, Step 2 study) into tracked docs/phase3a/.
set -e
mkdir -p docs/phase3a/analysis docs/phase3a/targets docs/phase3a/step2 docs/phase3a/audit
cp results/phase3a/analysis/*.md results/phase3a/analysis/*.png results/phase3a/analysis/*.json docs/phase3a/analysis/
for d in results/phase3a/targets/*/; do n=$(basename "$d"); cp "$d"diagnostics.json docs/phase3a/targets/$n.diagnostics.json; done
cp results/phase3a/step2/analysis/*.md results/phase3a/step2/analysis/*.png results/phase3a/step2/analysis/*.json docs/phase3a/step2/
cp results/phase3a/step2/conditions_*.json results/phase3a/step2/gradient_diagnostics.json results/phase3a/step2/bench_clean.json docs/phase3a/step2/
cp results/phase3a/audit/fast_checks.json docs/phase3a/audit/
