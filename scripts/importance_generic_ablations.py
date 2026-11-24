"""Diagnostic step 5: the same importance procedure with non-Fourier interventions (attention head, MLP-neuron groups).
Compares each score with the Fourier-based scores on TRAIN rows. Teacher-only. Writes results/phase3d/generic_ablations.json."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from scipy import stats
from src.analysis.circuits import FourierGrid, grid_forward, neuron_frequency_stats
from src.analysis.importance import ablation_logits, head_ablated, importance_from_logits, neurons_ablated
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model

TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
dev, out = "cuda", {}
for c, run in TEACHER.items():
    d = load_grid_data(run, dev); grid = FourierGrid(d["p"], dev)
    m = load_model(run, checkpoint_steps(run)[-1], dev)
    L, acts = grid_forward(m, d["tokens"], want_acts=True)
    best, _ = neuron_frequency_stats(acts, grid)
    tr = d["train"].cpu().numpy(); ref = np.load(f"results/phase3d/importance_{c}.npz")
    r = {}
    t0 = time.perf_counter()
    for h in range(m.blocks[0].n_heads):
        imp = importance_from_logits(L, ablation_logits(m, d["tokens"], lambda mm, h=h: head_ablated(mm, h)), d["labels"])
        x = imp["margin_drop"].cpu().numpy()
        r[f"head{h}"] = dict(mean_drop=float(x[tr].mean()), cv=float(x[tr].std() / max(abs(x[tr].mean()), 1e-9)),
                              flip_rate=float(imp["flip"].cpu().numpy()[tr].mean()),
                              spearman_logit_fourier=float(stats.spearmanr(x[tr], ref["logit_margin_drop"][tr])[0]),
                              spearman_emb_fourier=float(stats.spearmanr(x[tr], ref["emb_margin_drop"][tr])[0]))
    for f in sorted(int(k) for k in best.unique()):                       # neurons whose best frequency is f
        idx = torch.where(best == f)[0].tolist()
        imp = importance_from_logits(L, ablation_logits(m, d["tokens"], lambda mm, idx=idx: neurons_ablated(mm, idx)), d["labels"])
        x = imp["margin_drop"].cpu().numpy()
        r[f"neurons_freq{f}"] = dict(n_neurons=len(idx), mean_drop=float(x[tr].mean()), cv=float(x[tr].std() / max(abs(x[tr].mean()), 1e-9)),
                                      flip_rate=float(imp["flip"].cpu().numpy()[tr].mean()),
                                      spearman_logit_fourier=float(stats.spearmanr(x[tr], ref["logit_margin_drop"][tr])[0]))
    r["_seconds"] = time.perf_counter() - t0
    out[c] = r
    print(c, {k: (round(v["mean_drop"], 2), round(v["cv"], 2), round(v["spearman_logit_fourier"], 2)) for k, v in r.items() if k != "_seconds"}, f"{r['_seconds']:.2f}s")
json.dump(out, open("results/phase3d/generic_ablations.json", "w"), indent=1)
