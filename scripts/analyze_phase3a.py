"""Phase 3A pilot analysis: convergence, compute accounting, teacher-frequency recall for each condition.
Writes results/phase3a/analysis/{pilot_summary.md,pilot_results.json,*.png}. Validation data only; no test data."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.analysis.aggregate import overlap_stats
from src.analysis.circuits import FourierGrid, grid_forward, neuron_frequency_stats, select_key_frequencies
from src.analysis.fourier import embedding_spectrum
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model
from src.analysis.plots import load_rows
from src.metrics import first_sustained_step

OUT = "results/phase3a/analysis"; os.makedirs(OUT, exist_ok=True)
PAIRS = [("A", 100), ("A", 104), ("A", 103), ("B", 102), ("C", 105)]
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
CONDS = ["supervised", "kd_existing", "full_grid", "key_only", "key_removed", "rand_removed", "rand_only", "scaled_to_key_removed", "onehot_matched_full"]
POSTHOC = ["onehot_matched_key_removed", "key_only_matched_key_removed"]   # post-hoc controls (protocol amendment 2)
if all(os.path.exists(f"results/phase3a/runs/{c}_{s}/{v}/summary.json") for c, s in PAIRS for v in POSTHOC):
    CONDS = CONDS + POSTHOC
NEW = CONDS[2:]
CAP = 30000
T_TRAIN_FLOPS = json.load(open("results/teacher/summary.json"))["final"]["train_flops"]
T_TRAIN_S = json.load(open("results/teacher/summary.json"))["final"]["elapsed_s"]


def run_dir(c, s, cond):
    if cond == "supervised":
        return f"{ROOT[c]}/seed_{s}/supervised"
    if cond == "kd_existing":
        return f"{ROOT[c]}/seed_{s}/kd"
    return f"results/phase3a/runs/{c}_{s}/{cond}"


R = {}
for c, s in PAIRS:
    teacher_key = json.load(open(f"results/analysis/all_pairs/{c}_{s}/summary.json"))["teacher_key_freqs"]
    for cond in CONDS:
        d = run_dir(c, s, cond)
        if not os.path.exists(f"{d}/summary.json"):
            continue
        sm = json.load(open(f"{d}/summary.json")); rows = load_rows(d)
        st = sm["first_sustained_step"]
        trunc = st if st is not None else CAP
        row = next(r for r in rows if r["step"] == trunc)
        cost = sm.get("cost", {})
        build_flops = cost.get("teacher_inference_flops") or 0
        build_s = cost.get("teacher_inference_s") or 0
        is_kd = cond != "supervised"
        st90 = first_sustained_step([r["step"] for r in rows], [r["val_acc"] for r in rows], 0.90, 5)
        rec = dict(step90=st90, max_val_acc=max(r["val_acc"] for r in rows), config=c, seed=s, cond=cond, converged=st is not None, step=st, trunc=trunc, final_val_acc=sm["final"]["val_acc"],
                   time_s=row["elapsed_s"], student_flops=row["train_flops"], build_flops=build_flops if is_kd else 0, build_s=build_s if is_kd else 0,
                   teacher_train_flops=T_TRAIN_FLOPS if is_kd else 0, teacher_train_s=T_TRAIN_S if is_kd else 0, rows=rows, teacher_key=teacher_key)
        # final-model teacher-frequency measurements (own key set from the final checkpoint, reference rule)
        data = load_grid_data(d, "cuda"); grid = FourierGrid(data["p"], "cuda")
        m = load_model(d, checkpoint_steps(d)[-1], "cuda")
        L, acts = grid_forward(m, data["tokens"], want_acts=True)
        best, frac = neuron_frequency_stats(acts, grid)
        own = select_key_frequencies(best)
        ov = overlap_stats(own, teacher_key)
        spec = embedding_spectrum(m.W_E.data[:data["p"]].double(), grid.basis)
        rec.update(own_freqs=own, n_key=len(own), recall=ov["recall"], excess_recall=ov["excess_recall"], overlap=ov["overlap"], eff_n=spec["eff_n"].item(),
                   W_E_sq=m.W_E.data.pow(2).sum().item(), spec_frac=(frac >= 0.85).double().mean().item())
        R[(c, s, cond)] = rec

pairs_avail = [(c, s) for c, s in PAIRS if all((c, s, k) in R for k in CONDS)]
fm = lambda v, f=".0f": "-" if v is None else format(v, f)
L = ["# Phase 3A pilot results (auto-generated)", "", f"Pairs: {', '.join(f'{c}/{s}' for c, s in pairs_avail)} (of {len(PAIRS)}). alpha = 0.5, T = 2, 30,000 steps, same initialization/split/optimizer as the reused supervised and standard-KD runs. "
     "Validation data only. Non-converged runs are charged the 30,000-step cap in truncated statistics and flagged.", "",
     "## Per-pair outcomes (steps to sustained 95% validation accuracy; NC = not converged in 30,000 steps; final validation accuracy)", "",
     "| pair | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
for c, s in pairs_avail:
    L.append(f"| {c}/{s} | " + " | ".join((f"{R[(c, s, k)]['step']}" if R[(c, s, k)]["converged"] else "NC") + f" ({R[(c, s, k)]['final_val_acc']:.2f})" for k in CONDS) + " |")
# aggregate
agg = {}
for k in CONDS:
    T = np.array([R[(c, s, k)]["trunc"] for c, s in pairs_avail], float)
    agg[k] = dict(rmst=float(T.mean()), n_conv=int(sum(R[(c, s, k)]["converged"] for c, s in pairs_avail)), T=T,
                  final_val=float(np.mean([R[(c, s, k)]["final_val_acc"] for c, s in pairs_avail])))
Ts, Tf = agg["supervised"]["T"], agg["full_grid"]["T"]
B = float((Ts - Tf).mean())
L += ["", "## Aggregate over the pilot pairs", "",
      "| condition | converged / pairs | RMST (mean truncated step) | mean final val acc | paired T_sup − T_v: mean [min, max] | pairs faster than supervised | pairs faster than full_grid | retained fraction R = mean(T_sup − T_v) / mean(T_sup − T_full_grid) |",
      "|---|---|---|---|---|---|---|---|"]
for k in CONDS:
    T = agg[k]["T"]; d = Ts - T
    R_v = float(d.mean() / B) if B != 0 else float("nan")
    agg[k].update(diff_mean=float(d.mean()), R=R_v, faster_than_sup=int((T < Ts).sum()), faster_than_full=int((T < Tf).sum()))
    L.append(f"| {k} | {agg[k]['n_conv']}/{len(pairs_avail)} | {agg[k]['rmst']:.0f} | {agg[k]['final_val']:.3f} | {d.mean():.0f} [{d.min():.0f}, {d.max():.0f}] | {int((T < Ts).sum())}/{len(T)} | {int((T < Tf).sum())}/{len(T)} | {R_v:.2f} |")
nf = np.abs(agg["kd_existing"]["T"] - agg["full_grid"]["T"])
L += ["", f"Numerical noise floor: |T(standard KD, existing run) − T(full_grid)| per pair = {', '.join(f'{x:.0f}' for x in nf)} steps (same targets; differences arise only from floating-point differences in how the targets were computed).",
      f"Benefit of standard KD in this pilot B = mean(T_sup − T_full_grid) = {B:.0f} steps. Retained-fraction reading rules are in `docs/phase3a/pilot_protocol.md` (descriptive; 5 pairs)."]

# POST-HOC secondary metric (not in the pre-stated protocol): steps to sustained 90% validation accuracy
L += ["", "## Post-hoc secondary view: steps to sustained 90% validation accuracy and best validation accuracy (NOT pre-stated; added after seeing that several variants plateau just below 95%)", "",
      "| pair | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
for c, s in pairs_avail:
    L.append(f"| {c}/{s} | " + " | ".join((f"{R[(c, s, k)]['step90']}" if R[(c, s, k)]["step90"] is not None else "NC") + f" ({R[(c, s, k)]['max_val_acc']:.2f})" for k in CONDS) + " |")
L += ["", "Values are steps to sustained 90% (best validation accuracy in parentheses).", ""]

# compute accounting
L += ["", "## Compute and wall-clock (mean over pilot pairs; non-converged runs charged the full 30,000 steps)", "",
      "| condition | student FLOPs to convergence | target construction FLOPs | teacher training FLOPs | fully accounted FLOPs (single student) | student train time (s) | target build time (s) | teacher train time (s) |", "|---|---|---|---|---|---|---|---|"]
for k in CONDS:
    rs = [R[(c, s, k)] for c, s in pairs_avail]
    sf = np.mean([r["student_flops"] for r in rs]); bf = np.mean([r["build_flops"] for r in rs]); tf = np.mean([r["teacher_train_flops"] for r in rs])
    L.append(f"| {k} | {sf:.3e} | {bf:.2e} | {tf:.2e} | {sf + bf + tf:.3e} | {np.mean([r['time_s'] for r in rs]):.1f} | {np.mean([r['build_s'] for r in rs]):.3f} | {np.mean([r['teacher_train_s'] for r in rs]):.1f} |")
L += ["", "The marginal student cost per step is identical across conditions (analytic matmul FLOPs); target construction is a one-off (teacher forward over the 12,769-input grid plus the projection), negligible next to teacher training, which is the dominant fully accounted cost for any single student (Phase 1).", ""]

# break-even vs supervised (smallest N such that teacher + N*(student_v + build) < N*student_sup), student FLOPs charged to convergence or the cap
sup_f = np.mean([R[(c, s, "supervised")]["student_flops"] for c, s in pairs_avail])
tconv = {"A": 1.034e14, "B": 8.226e13, "C": 6.832e13}   # teacher FLOPs at its own sustained-95% step (Phase 1/2 teacher analysis)
L += ["## Teacher-amortization break-even vs supervised students (analytic FLOPs; supervised charged to convergence or the 30,000-step cap, so this is a conservative lower bound on its cost)", "",
      "| condition | saving per student (FLOPs) | students needed to repay the 30k-step teacher | students needed if the teacher is stopped at its own convergence |", "|---|---|---|---|"]
for k in CONDS[1:]:
    kf = np.mean([R[(c, s, k)]["student_flops"] + R[(c, s, k)]["build_flops"] for c, s in pairs_avail]); sv = sup_f - kf
    t_full = T_TRAIN_FLOPS; t_conv = float(np.mean([tconv[c] for c, s in pairs_avail]))
    f = lambda t: "never (no saving)" if sv <= 0 else str(int(np.floor(t / sv)) + 1)
    L.append(f"| {k} | {sv:.2e} | {f(t_full)} | {f(t_conv)} |")
L += [""]

# frequency recall
L += ["## Teacher-frequency adoption at the final checkpoint (own key set from the student's final model; candidate sets for non-converged models)", "",
      "| pair | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
for c, s in pairs_avail:
    L.append(f"| {c}/{s} (teacher {R[(c, s, 'supervised')]['teacher_key']}) | " + " | ".join(
        f"{R[(c, s, k)]['overlap']}/{len(R[(c, s, k)]['teacher_key'])} (n={R[(c, s, k)]['n_key']}{'' if R[(c, s, k)]['converged'] else ', cand.'})" for k in CONDS) + " |")
L += ["", "| condition | mean recall of teacher set | mean excess recall (vs random set of the student's size) | mean effective # embedding frequencies | mean ‖W_E‖² | mean key-set size (converged students) |", "|---|---|---|---|---|---|"]
for k in CONDS:
    rs = [R[(c, s, k)] for c, s in pairs_avail]; cv = [r for r in rs if r["converged"]]
    L.append(f"| {k} | {np.mean([r['recall'] for r in rs]):.2f} | {np.mean([r['excess_recall'] for r in rs]):.2f} | {np.mean([r['eff_n'] for r in rs]):.1f} | {np.mean([r['W_E_sq'] for r in rs]):.0f} | {fm(np.mean([r['n_key'] for r in cv]) if cv else None, '.1f')} |")
open(f"{OUT}/pilot_summary.md", "w").write("\n".join(L) + "\n")
json.dump({"aggregate": {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in agg.items()}, "B": B,
           "per_run": {f"{c}_{s}_{k}": {kk: vv for kk, vv in r.items() if kk != "rows"} for (c, s, k), r in R.items()}}, open(f"{OUT}/pilot_results.json", "w"), indent=1, default=float)

# plots
colors = dict(zip(CONDS, ["tab:blue", "tab:red", "tab:pink", "tab:green", "black", "tab:gray", "tab:olive", "tab:orange", "tab:purple", "tab:brown", "tab:cyan"]))
fig, ax = plt.subplots(2, len(pairs_avail), figsize=(4.2 * len(pairs_avail), 8), squeeze=False)
for j, (c, s) in enumerate(pairs_avail):
    for k in CONDS:
        r = R[(c, s, k)]; st = [x["step"] for x in r["rows"]]; va = [x["val_acc"] for x in r["rows"]]
        ax[0, j].plot(st, va, color=colors[k], lw=1.3, ls="--" if k == "kd_existing" else "-", label=k)
        x = np.array([x_["train_flops"] for x_ in r["rows"]], float) + (r["build_flops"] + r["teacher_train_flops"])
        ax[1, j].plot(x, va, color=colors[k], lw=1.3, ls="--" if k == "kd_existing" else "-")
    ax[0, j].set_title(f"{c}/{s}"); ax[0, j].set_xscale("symlog", linthresh=100); ax[0, j].set_xlim(left=0); ax[0, j].set_xlabel("optimization step")
    ax[1, j].set_xscale("log"); ax[1, j].set_xlabel("student + target + teacher-training FLOPs (fully accounted)")
    ax[0, j].set_ylabel("validation accuracy"); ax[1, j].set_ylabel("validation accuracy")
ax[0, 0].legend(fontsize=6)
fig.suptitle("Phase 3A pilot: validation accuracy per pair (top: vs step; bottom: vs fully accounted FLOPs for KD variants, student-only for supervised)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/curves.png", dpi=120); plt.close(fig)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
w = 0.8 / len(CONDS)
for i, k in enumerate(CONDS):
    ax[0].bar(np.arange(len(pairs_avail)) + i * w, [R[(c, s, k)]["trunc"] for c, s in pairs_avail], w, color=colors[k], label=k)
    ax[1].bar(i, agg[k]["R"], color=colors[k])
    ax[2].bar(i, np.mean([R[(c, s, k)]["recall"] for c, s in pairs_avail]), color=colors[k])
ax[0].set_xticks(np.arange(len(pairs_avail)) + 0.4, [f"{c}/{s}" for c, s in pairs_avail]); ax[0].set_ylabel("steps to sustained 95% (capped at 30,000)"); ax[0].legend(fontsize=6)
ax[1].axhline(0.5, color="gray", ls=":"); ax[1].axhline(0.75, color="gray", ls="--"); ax[1].set_ylabel("retained fraction R of standard-KD benefit")
ax[2].set_ylabel("mean teacher-key-set recall (final models)")
for a in ax[1:]:
    a.set_xticks(range(len(CONDS)), CONDS, rotation=60, ha="right", fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/summary_bars.png", dpi=120); plt.close(fig)
print("\n".join(L))
