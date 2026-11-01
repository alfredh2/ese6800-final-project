"""Compute Fourier/circuit progress measures over all checkpoints of one run.
Key frequencies are chosen once from the run's FINAL checkpoint (or from --key-from RUN[:STEP] as an explicitly
labelled reference) and held fixed, so restricted/excluded measures are comparable across training.
Usage: python scripts/analyze_checkpoints.py results/teacher --out results/analysis/teacher_A"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.analysis.circuits import FourierGrid, grid_forward, neuron_frequency_stats, progress_metrics, select_key_frequencies
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model, run_config

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--out", required=True)
ap.add_argument("--key-from", default=None, help="RUN_DIR[:STEP] reference model supplying key frequencies")
ap.add_argument("--min-neurons", type=int, default=1)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
data = load_grid_data(a.run_dir, a.device)
grid = FourierGrid(data["p"], a.device)
steps = checkpoint_steps(a.run_dir)
src_dir, src_step = (a.key_from.split(":") + [None])[:2] if a.key_from else (a.run_dir, None)
src_step = int(src_step) if src_step else checkpoint_steps(src_dir)[-1]
sm = load_model(src_dir, src_step, a.device)
_, acts = grid_forward(sm, load_grid_data(src_dir, a.device)["tokens"], want_acts=True)
best, frac = neuron_frequency_stats(acts, grid)
key = select_key_frequencies(best, a.min_neurons)
info = dict(run_dir=a.run_dir, key_source=f"{src_dir}@{src_step}", key_freqs=key, min_neurons=a.min_neurons,
            neuron_counts={int(f): int((best == f).sum()) for f in best.unique()})
print("key freqs", key, info["neuron_counts"])
rows = []
for s in steps:
    m = load_model(a.run_dir, s, a.device)
    r = progress_metrics(m, data, grid, key)
    r["step"] = s
    rows.append(r)
json.dump(dict(info=info, rows=rows), open(os.path.join(a.out, "circuit_metrics.json"), "w"))
print("wrote", len(rows), "checkpoints ->", a.out)
