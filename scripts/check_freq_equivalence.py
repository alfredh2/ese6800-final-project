"""Numerical check of the mathematical interpretation of the frequency loss on the REAL teachers/students (full grid, evaluation only; no training).
For each configuration and its pilot-pair KD student (final checkpoint of the Phase 1 KD student): compare
 (a) E_norm * L_freq (training rows) vs the full-grid key-subspace logit-matching error ||P_S (s_c - t_c)||^2 (relative to the full-grid teacher key energy),
 (b) full-grid identity ||s_c - P t_c||^2 = ||P (s_c - t_c)||^2 + ||(I-P) s_c||^2 (filtered-target matching vs frequency loss),
 (c) how much of the teacher's centered logit energy lies in the key subspace (so key-only targets lose little information).
Writes results/phase3e/equivalence.json. Usage: python scripts/check_freq_equivalence.py"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.analysis.circuits import FourierGrid, grid_forward
from src.analysis.loading import load_grid_data, load_model, checkpoint_steps
from src.config import load_config
from src.data import build_dataset
from src.freq_loss import build_aux, center, frequency_loss

TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
KEY = {"A": [5, 8, 44, 50], "B": [11, 16, 26], "C": [5, 10, 14, 53]}
SEED = {"A": 100, "B": 102, "C": 105}
SPLIT = {"A": 0, "B": 1, "C": 2}
dev, out = "cuda", {}
grid = FourierGrid(113, dev)
for c in "ABC":
    gd = load_grid_data(TEACHER[c], dev)
    t = center(grid_forward(load_model(TEACHER[c], checkpoint_steps(TEACHER[c])[-1], dev), gd["tokens"]))
    cfg0 = load_config("configs/student_kd.yaml", [f"data.split_seed={SPLIT[c]}"]); data, _ = build_dataset(cfg0.data, dev); xtr = data["train"][0]
    rows = []
    for cond in ("kd", "supervised"):
        run = f"{ROOT[c]}/seed_{SEED[c]}/{cond}"
        s = center(grid_forward(load_model(run, checkpoint_steps(run)[-1], dev), gd["tokens"]))
        Pt, Ps = grid.project(t, KEY[c]), grid.project(s, KEY[c])
        e_key_full = Pt.pow(2).sum()
        full_freq = (Ps - Pt).pow(2).sum() / e_key_full                                   # full-grid normalized key-subspace error
        filt = (s - Pt).pow(2).sum() / e_key_full                                          # filtered-target L2 matching, same normalization
        nonkey_s = (s - Ps).pow(2).sum() / e_key_full
        aux = build_aux(grid, KEY[c], xtr, (t[gd["train"]]))                               # training rows only
        # note: s on training rows
        tr_loss = frequency_loss(s[gd["train"]], aux).item()
        rows.append(dict(student=cond, full_grid_key_error=float(full_freq), filtered_target_error=float(filt), student_nonkey_energy_rel=float(nonkey_s),
                         identity_residual=float((filt - full_freq - nonkey_s).abs()), train_row_frequency_loss=tr_loss))
    out[c] = dict(teacher_key_energy_fraction_full_grid=float(grid.project(t, KEY[c]).pow(2).sum() / t.pow(2).sum()), students=rows)
    print(c, json.dumps(out[c]))
json.dump(out, open("results/phase3e/equivalence.json", "w"), indent=1)
