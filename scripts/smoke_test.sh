#!/usr/bin/env bash
# Quick end-to-end smoke test (about a minute on one GPU or CPU). Trains tiny versions of the modular-addition
# teacher / supervised student / KD student, and a tiny synthetic induction-head model, then checks that the
# run directories and summaries exist. Output goes to results/smoke/ (gitignored). Not a replication of any result.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
S=${SMOKE_DIR:-results/smoke}
rm -rf "$S"; mkdir -p "$S"
O="train.steps=200 train.eval_every=50"
echo "[1/4] modular addition: teacher (d_model 128), 300 steps"
$PY scripts/run_teacher.py configs/teacher.yaml train.steps=300 train.eval_every=50 train.run_dir=$S/teacher > $S/teacher.log
echo "[2/4] modular addition: supervised student, 200 steps"
$PY scripts/run_teacher.py configs/student_supervised.yaml $O train.run_dir=$S/sup train.init_path=$S/init.pt > $S/sup.log
echo "[3/4] modular addition: KD student (same init, cached-logit KD from the smoke teacher), 200 steps"
$PY scripts/run_teacher.py configs/student_kd.yaml $O train.run_dir=$S/kd train.init_path=$S/init.pt train.teacher_run_dir=$S/teacher > $S/kd.log
echo "[4/4] induction heads: synthetic repeated-sequence student, 60 steps"
$PY scripts/run_seq.py configs/seq_student.yaml train.steps=60 train.run_dir=$S/seq > $S/seq.log
for f in teacher sup kd seq; do test -s $S/$f/summary.json || { echo "missing $S/$f/summary.json"; exit 1; }; done
$PY - "$S" <<'PY'
import json, sys
s = sys.argv[1]
for r in ("teacher", "sup", "kd"):
    j = json.load(open(f"{s}/{r}/summary.json"))
    print(f"  {r:8s} steps={j['horizon_steps']} final val_acc={j['final']['val_acc']:.3f}")
print("  seq      ok")
PY
echo "smoke test passed (pipeline runs; 200-300 steps is far too short to reach 95% accuracy)"
