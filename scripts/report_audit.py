"""Assemble the KD-pipeline audit report (docs/phase3a/audit/kd_pipeline_audit.md) from fast_checks.json and the reproducibility runs."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.analysis.plots import load_rows
from src.metrics import first_sustained_by_window

ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
fc = json.load(open("results/phase3a/audit/fast_checks.json"))
os.makedirs("docs/phase3a/audit", exist_ok=True)


def conv(d):
    rows = load_rows(d)
    return first_sustained_by_window([r["step"] for r in rows], [r["val_acc"] for r in rows], 0.95), rows


L = ["# KD pipeline equivalence audit (Phase 3A, Step 1)", "",
     "Question: the original cached-logit KD pipeline (teacher forward over the 3,830 training rows) and the full-grid target pipeline (teacher forward over all 12,769 inputs in 16,384-row chunks, then the training rows) gave convergence steps differing by up to 2,400 under nominally identical settings. Is that a bug, numerical instability, or legitimate sensitivity of grokking dynamics? "
     f"Detailed checks below are for pair {fc['pair']}; the reproducibility runs cover four pairs.", "", "## 1. Teacher logits, elementwise (training rows, float32)", "",
     "| comparison | max abs diff | rms diff | max relative diff | fraction bitwise equal | argmax equal |", "|---|---|---|---|---|---|"]
for k, lab in (("orig_vs_saved_full_pt", "original path vs `full.pt` consumed by the full_grid runs"), ("orig_vs_recomputed_grid", "original path vs grid path recomputed now"),
               ("saved_vs_recomputed_grid", "`full.pt` vs grid path recomputed now"), ("orig_vs_orig_batched_500", "original path vs the SAME rows evaluated in batches of 500 (same code path)"),
               ("orig_eval_vs_train_mode", "eval mode vs train mode")):
    x = fc["logits"][k]
    L.append(f"| {lab} | {x['max_abs']:.2e} | {x['rms']:.2e} | {x['max_rel']:.2e} | {x['frac_bitwise_equal']:.3f} | {x['argmax_equal']} |")
L += ["", f"Largest logit magnitude {fc['logits']['logit_abs_max']:.1f}; float32 epsilon {fc['logits']['float32_eps']:.1e} (a relative 1e-7 error on a logit of 59 is 7e-6). TF32 for matmuls is off. "
      "The two pipelines differ at the float32 rounding level, and so do two evaluations of the *same* rows in different batch shapes: CUDA matmul kernels reduce in a batch-shape dependent order. No dropout, normalization or other stochastic layer exists, so eval/train mode is irrelevant (confirmed bitwise).", "",
      "## 2. Ordering, labels, checkpoint", "", f"- training rows sorted ascending, `tokens[idx]` equal to the training tokens, labels equal, grid row = a·113 + b: **{all(fc['ordering'].values())}** ({fc['ordering']})",
      f"- teacher weights loaded by the two pipelines are bitwise equal: **{fc['checkpoint']['weights_bitwise_equal']}** (final checkpoint step {fc['checkpoint']['same_checkpoint_step']}, float32, eval mode, gradients off, no dropout/norm layers).", "",
      "## 3. Objective, loss, gradient and one optimizer step (identical initialization)", "",
      f"Both pipelines call the same `kd_loss`: {fc['objective']['weighting']} with α = {fc['objective']['alpha']}, T = {fc['objective']['T']} (T² = {fc['objective']['effective_T2_factor']}). The code path differs only in where the cached teacher-logit tensor comes from, so the objective and effective loss scaling are identical.", "",
      f"| quantity | original | full-grid file | difference |", "|---|---|---|---|",
      f"| total loss (step 1) | {fc['step1']['loss_orig'][0]:.10f} | {fc['step1']['loss_saved'][0]:.10f} | {fc['step1']['abs_loss_diff']:.1e} |",
      f"| gradient (l2 norm {fc['step1']['grad_norm']:.4f}) | | | max abs {fc['step1']['grad_max_abs_diff']:.1e}, relative l2 {fc['step1']['grad_rel_l2_diff']:.1e} |",
      f"| parameters after one AdamW step | | | max abs {fc['step1']['param_max_abs_diff_after_one_adamw_step']:.1e} |", ""]
tr = fc["trajectory"]
L += ["## 4. Divergence of two otherwise identical trainings (parameter max-abs difference)", "", "| step | original vs original repeat | original vs full-grid file | val acc original | val acc full-grid |", "|---|---|---|---|---|"]
for d in tr:
    if d["step"] in (100, 500, 1000, 2000, 3000, 6000):
        L.append(f"| {d['step']} | {d['orig_vs_orig_repeat']:.1e} | {d['orig_vs_saved']:.2e} | {d['val_acc_orig']:.3f} | {d['val_acc_saved']:.3f} |")
L += ["", "Two runs of the original pipeline are bitwise identical at every step (training is deterministic), while a 1e-7-relative difference in the targets grows by ~6 orders of magnitude within 100 steps (Adam's per-parameter normalization turns tiny gradient differences into O(lr) parameter differences, which the grokking dynamics then amplify).", ""]
# reproducibility runs
L += ["## 5. Reproducibility runs (steps to sustained 95% validation accuracy, window metric; same init/split/optimizer, T = 2, α = 0.5)", "",
      "| pair | stored KD run | full_grid pilot run | original pipeline re-run | batch-shape variants (500 / 1000) | + noise at the measured discrepancy (σ = 3e-6), 4 draws | spread (max−min) of all |", "|---|---|---|---|---|---|---|"]
for spec in ("A:104", "A:103", "C:105", "A:100"):
    c, s = spec.split(":")
    base = f"results/phase3a/audit/runs/{c}_{s}"
    if not os.path.exists(f"{base}/noise3/summary.json"):
        continue
    vals = {}
    vals["kd"], _ = conv(f"{ROOT[c]}/seed_{s}/kd"); vals["grid"], _ = conv(f"results/phase3a/runs/{c}_{s}/full_grid")
    for n in ["orig_rerun", "chunk500", "chunk1000", "noise0", "noise1", "noise2", "noise3"]:
        vals[n], _ = conv(f"{base}/{n}")
    f = lambda v: "NC" if v is None else str(v)
    allv = [v for v in vals.values() if v is not None]
    spread = (max(allv) - min(allv)) if allv else None
    nc = sum(v is None for v in vals.values())
    L.append(f"| {spec} | {f(vals['kd'])} | {f(vals['grid'])} | {f(vals['orig_rerun'])} | {f(vals['chunk500'])} / {f(vals['chunk1000'])} | {', '.join(f(vals[f'noise{k}']) for k in range(4))} | {spread}{f' ({nc} NC)' if nc else ''} |")
open("docs/phase3a/audit/kd_pipeline_audit.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
