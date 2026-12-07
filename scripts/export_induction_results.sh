#!/usr/bin/env bash
# Copy the small files that the induction-head report figures need from a (gitignored) results/text/ directory into
# the tracked docs/induction/data/, so Figures 3, 5, 6 and 7 can be regenerated from a fresh clone (make figures).
# Run this wherever the induction-head runs live (the cloud machine that trained them); then commit docs/induction/data/.
# Usage: scripts/export_induction_results.sh [SRC=results/text] [DST=docs/induction/data]
# Skips checkpoints, token arrays and the 200k-window score arrays; keeps only the metrics, summaries and score
# summaries (a few MB). Missing source files are reported, not silently skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
SRC=${1:-results/text}; DST=${2:-docs/induction/data}
mkdir -p "$DST"; missing=0
cp_if() { if [ -f "$1" ]; then mkdir -p "$(dirname "$2")"; cp "$1" "$2"; else echo "MISSING: $1"; missing=1; fi; }
# student and teacher runs behind Figures 5 and 7 (names as in scripts/plot_students_report.py RUNS and docs/induction/facts.md)
for r in stu_ce stu_ce_s1 stu_ce_s2 stu_bsched stu_bsched_s1 stu_bsched_s2 stu_kd stu_kd_s1 stu_kdbsched stu_kdbsched_s1; do
  for f in metrics.jsonl summary.json run_info.json; do cp_if "$SRC/$r/$f" "$DST/$r/$f"; done
done
# the teacher was stopped at step 22,500 of its 100k-step budget, so it never wrote a summary.json
for f in metrics.jsonl run_info.json; do cp_if "$SRC/mix_32k_d512/$f" "$DST/mix_32k_d512/$f"; done
# Figure 3 (formation vs usage importance) and the per-token importance used for the cheaper-scoring estimate (Figure 7)
# The full per-token file is ~28 MB; keep what the figures read: per-passage means of the formation scores A and of B_all
# (Fig. 3, computed exactly as plot_attribution_windows.py does) and the per-token B_l1 and end-of-text mask (Fig. 7 span estimate).
cp_if "$SRC/attribution_mix.json" "$DST/attribution_mix.json"
python - "$SRC/attribution_mix.npz" "$DST/attribution_mix.npz" <<'PY' || missing=1
import sys
import numpy as np
try:
    z = dict(np.load(sys.argv[1]))
except FileNotFoundError:
    print("MISSING:", sys.argv[1]); sys.exit(1)
ok = ~z["target_eot"]
win = lambda x: np.array([x[i][ok[i]].mean() for i in range(len(x))])
out = {k: z[k] for k in ("corpus", "target_eot", "B_l1")}
out.update({k: win(v) for k, v in z.items() if k == "B_all" or k.startswith("A_")})
np.savez_compressed(sys.argv[2], **out)
print("wrote", sys.argv[2], "(per-passage A and B_all, per-token B_l1)")
PY
# Figure 6 (held-out domains)
cp_if "$SRC/transfer_eval.jsonl" "$DST/transfer_eval.jsonl"
cp_if "$SRC/transfer/info.json" "$DST/transfer/info.json"
# the 200,000-window scoring run: keep the cost (8.2e15 FLOPs) and settings, not the arrays
python - "$SRC/priority_B_l1.npz" "$DST/priority_B_l1_summary.json" <<'PY' || missing=1
import json, sys
import numpy as np
try:
    z = np.load(sys.argv[1], allow_pickle=True)
except FileNotFoundError:
    print("MISSING:", sys.argv[1]); sys.exit(1)
out = {k: (z[k].item() if z[k].ndim == 0 else z[k].tolist()) for k in z.files if z[k].size <= 16}
out["n_windows"] = int(len(z["B"]))
out["B_mean"], out["B_top10pct_mean"] = float(z["B"].mean()), float(np.sort(z["B"])[-len(z["B"]) // 10:].mean())
json.dump(out, open(sys.argv[2], "w"), indent=1, default=str)
print("wrote", sys.argv[2], {k: out[k] for k in ("n_windows", "flops", "seconds") if k in out})
PY
du -sh "$DST"
[ $missing -eq 0 ] && echo "exported to $DST" || { echo "some inputs were missing (see above); the figures need all of them"; exit 1; }
