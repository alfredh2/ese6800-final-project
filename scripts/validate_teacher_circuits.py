"""Step-3 validation of the circuit-analysis pipeline on a converged teacher and its checkpoints.
Usage: python scripts/validate_teacher_circuits.py results/teacher results/analysis/teacher_A"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from src.analysis.circuits import (FourierGrid, ablate_embedding, excluded_logits, grid_forward, milestones,
                                   restricted_logits, subset_metrics)
from src.analysis.fourier import fft1d, ifft1d, make_fourier_basis
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model

run, out = sys.argv[1:3]
dev = "cuda"
info = json.load(open(f"{out}/circuit_metrics.json"))
key, rows = info["info"]["key_freqs"], info["rows"]
data = load_grid_data(run, dev); grid = FourierGrid(data["p"], dev); p = data["p"]
m = load_model(run, checkpoint_steps(run)[-1], dev)
L = grid_forward(m, data["tokens"])
res = {}
E = m.W_E.data[:p].double()
res["roundtrip_max_err_W_E"] = (ifft1d(fft1d(E.T, grid.basis), grid.basis).T - E).abs().max().item()
res["noablation_logit_max_diff"] = (excluded_logits(L, grid, []) - L).abs().max().item()
res["noablation_embed_max_diff"] = (grid_forward(ablate_embedding(m, [], grid), data["tokens"]) - L).abs().max().item()
a = ablate_embedding(m, range(1, p // 2 + 1), grid)
La = grid_forward(a, data["tokens"])
res["ablate_all_nondc_logit_spread"] = (La - La[0:1]).abs().max().item()
res["ablate_all_nondc_val_acc"] = subset_metrics(La, data["labels"], data["val"])["acc"]
res["real_valued_finite"] = bool(torch.isfinite(a.W_E).all() and a.W_E.dtype == m.W_E.dtype)
P_key = grid.project(L, key)
res["key_plus_excluded_equals_logits_max_err"] = (P_key + excluded_logits(L, grid, key) - L).abs().max().item()
# structure of the key frequencies in the embedding (energy share only; rank-2 is true by construction)
spec = {k: (grid.basis[[2 * k - 1, 2 * k]] @ E).pow(2).sum().item() / (E - E.mean(0)).pow(2).sum().item() for k in key}
res["key_freq_share_of_nondc_embedding_energy"] = spec
res["all_key_freqs_embedding_share"] = sum(spec.values())
acts_info = json.load(open(f"{out}/circuit_metrics.json"))["info"]["neuron_counts"]
res["neurons_per_key_freq"] = acts_info
last = rows[-1]
res["final_frac_neurons_specialized_85pct"] = last["frac_neurons_specialized"]
res["milestones"] = milestones(rows)
res["order_of_milestones_consistent"] = None
ms = res["milestones"]
if all(v is not None for v in ms.values()):
    res["order_of_milestones_consistent"] = ms["detect"] <= ms["dependence"] <= ms["sufficient"] <= ms["generalize"]
json.dump(res, open(f"{out}/validation.json", "w"), indent=1)
print(json.dumps(res, indent=1))
