"""Markdown summary of target diagnostics plus checks on the real teacher logits (reconstruction, preserved components, gradients)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn.functional as F
from src.analysis.circuits import FourierGrid, grid_forward
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model
from src.analysis.targets import build_variants, decompose
from src.losses import kd_loss

TEACHER = {"A": ("results/teacher", 100), "B": ("results/config_B/teacher", 102), "C": ("results/config_C/teacher", 105)}
L_ = ["# Phase 3A target diagnostics (frozen teacher-logit variants; training rows unless stated)", "",
      "T = 2 for entropies/probabilities marked T2. `KL(full‖v)` is at T = 2. Validation rows are shown only to judge whether a variant is a functioning predictor; they are never used for training.", ""]
checks = ["", "# Verification on the real teacher logits (full 113×113 grid)", "",
          "| teacher | key set | max |key_only + key_removed − B − L| | max |proj_key(key_only) − proj_key(L)| | max |proj_key(key_removed)| | max |proj_other(key_removed) − proj_other(L)| | max column-mean change (all filtered) | grad check (max abs err vs analytic) |", "|---|---|---|---|---|---|---|---|"]
for c, (run, seed) in TEACHER.items():
    d = json.load(open(f"results/phase3a/targets/{c}_{seed}/diagnostics.json"))
    L_ += [f"## Teacher {c}: key set {d['key_freqs']}, random control set (pair {c}/{seed}) {d['rand_freqs']}", "",
           "| variant | rows | argmax acc | p(correct) T1 | p(correct) T2 | entropy T1 | entropy T2 | mean margin | logit row-std | KL(full‖v) T2 | scale c |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, v in d["diagnostics"].items():
        for sp in ("train", "val"):
            x = v[sp]
            L_.append(f"| {n} | {sp} | {x['acc']:.3f} | {x['p_correct_T1']:.3f} | {x['p_correct_T2']:.3f} | {x['entropy_T1']:.3f} | {x['entropy_T2']:.3f} | {x['margin_mean']:.2f} | {x['logit_row_std']:.2f} | {x['kl_full_to_this_T2']:.3f} | {d['scales'].get(n, '') if sp == 'train' else ''} |" if sp == "train" or True else "")
    L_.append("")
    data = load_grid_data(run, "cuda"); grid = FourierGrid(data["p"], "cuda")
    L = grid_forward(load_model(run, checkpoint_steps(run)[-1], "cuda"), data["tokens"])
    key, rand = d["key_freqs"], d["rand_freqs"]
    v, _ = build_variants(L, grid, key, rand, data["train"], 2.0, labels=data["labels"])
    B, K, R = decompose(L, grid, key)
    other = [k for k in range(1, data["p"] // 2 + 1) if k not in key][:10]
    colmean = max((v[n].mean(0) - L.mean(0)).abs().max().item() for n in ("key_only", "key_removed", "rand_removed", "rand_only"))
    idx = data["train"][:256]; s = torch.randn(256, data["p"], dtype=torch.float64, device="cuda", requires_grad=True)
    tgt = v["key_only"][idx]; y = data["labels"][idx]
    tot, _, _ = kd_loss(s, tgt, y, 0.5, 2.0); tot.backward()
    ana = 0.5 * 2.0 * (F.softmax(s.detach() / 2, -1) - F.softmax(tgt / 2, -1)) / 256 + 0.5 * (F.softmax(s.detach(), -1) - F.one_hot(y, data["p"])) / 256
    checks.append(f"| {c} | {key} | {(v['key_only'] + v['key_removed'] - B - L).abs().max().item():.1e} | {(grid.project(v['key_only'], key) - grid.project(L, key)).abs().max().item():.1e} | "
                  f"{grid.project(v['key_removed'], key).abs().max().item():.1e} | {(grid.project(v['key_removed'], other) - grid.project(L, other)).abs().max().item():.1e} | {colmean:.1e} | {(s.grad - ana).abs().max().item():.1e} |")
open("docs/phase3a/target_diagnostics.md", "w").write("\n".join(L_ + checks) + "\n")
print("\n".join(checks))
