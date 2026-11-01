"""Step-4 analysis of one paired supervised/KD student comparison.
For each student: candidate key frequencies are selected independently from ITS OWN final checkpoint
(reference MLP-activation rule) and tracked through all checkpoints ('own'); the same measures are also computed
with the configuration's TEACHER key frequencies ('teacher-referenced'). Labels, ablations and milestones are
saved to results/analysis/pairs/<cfg>_<seed>/.
Usage: python scripts/analyze_pair.py A 100 [OUT_ROOT]"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.analysis.circuits import (FourierGrid, ablation_report, causal_metrics, circuit_status, grid_forward, make_controls,
                                   milestones, neuron_frequency_stats, progress_metrics, select_key_frequencies)
from src.analysis.fourier import embedding_spectrum
from src.analysis.protocol import protocol_hash
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model

cfg, seed = sys.argv[1], int(sys.argv[2])
OUT_ROOT = sys.argv[3] if len(sys.argv) > 3 else "results/analysis/pairs"
dev = "cuda"
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}[cfg]
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}[cfg]
out = f"{OUT_ROOT}/{cfg}_{seed}"
os.makedirs(out, exist_ok=True)


def key_set(run_dir, step):
    d = load_grid_data(run_dir, dev)
    m = load_model(run_dir, step, dev)
    L, acts = grid_forward(m, d["tokens"], want_acts=True)
    best, frac = neuron_frequency_stats(acts, FourierGrid(d["p"], dev))
    return select_key_frequencies(best), {int(f): int((best == f).sum()) for f in best.unique()}, frac


tkey, tcounts, _ = key_set(TEACHER, checkpoint_steps(TEACHER)[-1])
print(f"[{cfg}] teacher key freqs", tkey, tcounts)
def sweep(run, sets):
    data = load_grid_data(run, dev); grid = FourierGrid(data["p"], dev)
    steps = checkpoint_steps(run)
    rnd = {n: make_controls([1.0] * 56, ks, 5, 123)[0] for n, ks in sets.items()}
    rows = []
    for s in steps:
        m = load_model(run, s, dev)
        pre = grid_forward(m, data["tokens"], want_acts=True)
        r = {"step": s}
        for n, ks in sets.items():
            pm = progress_metrics(m, data, grid, ks, precomputed=pre)
            pm.update(causal_metrics(m, data, grid, ks, rnd[n])); pm["key_freqs"] = ks
            r[n] = pm
        rows.append(r)
    ms = {n: milestones([dict(x[n], step=x["step"]) for x in rows], n_key=len(ks)) for n, ks in sets.items()}
    return data, grid, steps, rows, ms


# reference teacher under the same thresholds (own = teacher key set)
_, _, _, trows, tms = sweep(TEACHER, {"own": tkey})
json.dump(dict(rows=trows, milestones=tms["own"], key_freqs=tkey), open(f"{out}/teacher.json", "w"))
print("  teacher milestones", tms["own"])
summary = {"protocol_hash": protocol_hash(), "config": cfg, "seed": seed, "teacher_run": TEACHER, "teacher_key_freqs": tkey, "teacher_neuron_counts": tcounts}
for cond in ("supervised", "kd"):
    run = f"{ROOT}/seed_{seed}/{cond}"
    final = checkpoint_steps(run)[-1]
    okey, ocounts, ofrac = key_set(run, final)
    sets = {"own": okey, "teacher": tkey}
    data, grid, steps, rows, ms = sweep(run, sets)
    fm = load_model(run, final, dev)
    spec_frac = (ofrac >= 0.85).double().mean().item()
    extra = [[int(k) + 1] for k in embedding_spectrum(fm.W_E.data[:data["p"]].double(), grid.basis)["frac"].argsort(descending=True).tolist() if int(k) + 1 not in okey][:2]
    reports = {n: ablation_report(fm, data, grid, ks, extra_sets=extra, n_random=100, seed=0) for n, ks in sets.items()}
    final_val = rows[-1]["own"]["full_val_acc"]
    status, reasons = circuit_status(final_val, len(okey), spec_frac, reports["own"])
    t_status = None
    gen = ms["own"]["generalize"]
    summary[cond] = dict(run=run, own_key_freqs=okey, own_neuron_counts=ocounts, n_own_key=len(okey), frac_neurons_specialized_final=spec_frac,
                         final_val_acc=final_val, converged=gen is not None, generalize_step=gen, status_own=status, status_reasons=reasons,
                         milestones_own=ms["own"], milestones_teacher_ref=ms["teacher"], jaccard_own_vs_teacher=len(set(okey) & set(tkey)) / max(len(set(okey) | set(tkey)), 1))
    json.dump(dict(info=summary[cond], rows=rows, ablation=reports), open(f"{out}/{cond}.json", "w"))
    print(f"  {cond}: own key {okey} (n={len(okey)}), final val acc {final_val:.3f}, status={status} {reasons}")
    print(f"    milestones own {ms['own']}\n    milestones teacher-ref {ms['teacher']}")
json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
