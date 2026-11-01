"""Outcome-based, pre-registered selection of one representative pair from a configuration.
Rule (fixed before any circuit analysis of config C): among pairs where BOTH students reached sustained 95% val
accuracy, compute d = supervised_step - kd_step; choose the pair whose d is closest to the median of d across
those pairs (ties broken by lowest seed). Uses Phase 1 convergence steps only; no circuit information.
Usage: python scripts/select_pair.py C"""
import csv, json, sys
import numpy as np

cfg = sys.argv[1]
rows = [r for r in csv.DictReader(open("results/phase1_robustness/all_pairs.csv")) if r["config"] == cfg]
ok = [r for r in rows if r["supervised_step"] and r["kd_step"]]
d = {int(r["seed"]): int(r["supervised_step"]) - int(r["kd_step"]) for r in ok}
med = float(np.median(list(d.values())))
ranked = sorted(d, key=lambda s: (abs(d[s] - med), s))
out = dict(config=cfg, n_both_converged=len(ok), diffs=d, median_diff=med, chosen_seed=ranked[0],
           ranking=[(s, abs(d[s] - med)) for s in ranked])
json.dump(out, open(f"docs/phase2/pair_selection_{cfg}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
