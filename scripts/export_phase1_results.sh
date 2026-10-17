#!/usr/bin/env bash
# Copy small summary artifacts from the gitignored results/ into the tracked docs/phase1/ folder.
set -e
D=docs/phase1
mkdir -p $D/teachers $D/pilot
cp results/phase1_robustness/{summary.md,summary.json,all_pairs.md,all_pairs.csv,aggregate_curves_by_config.png,config_comparison.png,paired_steps_all.png} $D/
cp results/teacher/curves.png $D/teachers/teacher_A_curves.png
cp results/config_B/teacher/curves.png $D/teachers/teacher_B_curves.png
cp results/config_C/teacher/curves.png $D/teachers/teacher_C_curves.png
for c in A:results/teacher B:results/config_B/teacher C:results/config_C/teacher; do
  cp ${c#*:}/summary.json $D/teachers/teacher_${c%%:*}_summary.json
done
cp results/students_comparison.png $D/pilot/students_comparison_initseed1.png
cp results/supervised/summary.json $D/pilot/supervised_summary.json
cp results/kd/summary.json $D/pilot/kd_summary.json
cp results/seeds/{summary.md,summary.json,summary.csv,aggregate_curves.png,paired_steps.png} $D/pilot/ 2>/dev/null || true
