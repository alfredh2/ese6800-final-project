#!/usr/bin/env bash
# Copy small circuit-importance diagnostic outputs from the gitignored results/ into docs/phase3d/.
set -e
mkdir -p docs/phase3d
cp results/phase3d/{variation.png,variation.json,importance_teachers.json,predictive_summary.json,predictive_per_student.json,generic_ablations.json} docs/phase3d/
