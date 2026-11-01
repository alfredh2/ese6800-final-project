"""Causal frequency ablation for one run at one checkpoint (default: final).
Usage: python scripts/frequency_ablation.py results/teacher --out results/analysis/teacher_A [--step N] [--key-from RUN:STEP]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.analysis.circuits import FourierGrid, ablation_report, grid_forward, neuron_frequency_stats, select_key_frequencies
from src.analysis.fourier import embedding_spectrum
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model

ap = argparse.ArgumentParser()
ap.add_argument("run_dir"); ap.add_argument("--out", required=True)
ap.add_argument("--step", type=int, default=None)
ap.add_argument("--key-from", default=None)
ap.add_argument("--min-neurons", type=int, default=1)
ap.add_argument("--n-random", type=int, default=100)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
data = load_grid_data(a.run_dir, a.device); grid = FourierGrid(data["p"], a.device)
step = a.step or checkpoint_steps(a.run_dir)[-1]
model = load_model(a.run_dir, step, a.device)
src_dir, src_step = (a.key_from.split(":") + [None])[:2] if a.key_from else (a.run_dir, None)
src_step = int(src_step) if src_step else (step if src_dir == a.run_dir else checkpoint_steps(src_dir)[-1])
_, acts = grid_forward(load_model(src_dir, src_step, a.device), load_grid_data(src_dir, a.device)["tokens"], want_acts=True)
best, _ = neuron_frequency_stats(acts, grid)
key = select_key_frequencies(best, a.min_neurons)
# extra: the embedding's dominant non-key frequencies (candidates the neuron-based rule may have missed)
spec = embedding_spectrum(model.W_E.data[:data["p"]].double(), grid.basis)["frac"]
extra = [[int(k) + 1] for k in spec.argsort(descending=True).tolist() if int(k) + 1 not in key][:2]
rep = ablation_report(model, data, grid, key, extra_sets=extra, n_random=a.n_random)
rep.update(run_dir=a.run_dir, step=step, key_source=f"{src_dir}@{src_step}")
json.dump(rep, open(os.path.join(a.out, f"ablation_step{step}.json"), "w"), indent=1)
f = lambda d: f"loss {d['val_loss']:.3g} acc {d['val_acc']:.3f} margin {d['val_margin_mean']:.2f}"
print("key", key, "baseline", f(rep["baseline"]))
for sp in ("logit", "embed"):
    r = rep[sp]
    print(f"[{sp}] key_all  ", f(r["key_all"]))
    print(f"[{sp}] random   loss mean {r['random_nonkey']['val_loss']['mean']:.3g} acc mean {r['random_nonkey']['val_acc']['mean']:.3f} (min {r['random_nonkey']['val_acc']['min']:.3f})")
    print(f"[{sp}] matched  ", r['energy_matched_nonkey']['freqs'], f(r['energy_matched_nonkey']['result']), "energy ratio", round(r['energy_matched_nonkey']['mean_energy_ratio_to_key'], 4))
    for k, v in r["key_single"].items(): print(f"[{sp}] only {k:>3}  ", f(v))
    for k, v in r["extra"].items(): print(f"[{sp}] extra {k:>3}  ", f(v))
print("[embed] keep-only-key+DC", f(rep["embed"]["keep_only_key_plus_dc"]))
print("[embed] remove all non-DC", f(rep["embed"]["remove_all_nondc"]))
