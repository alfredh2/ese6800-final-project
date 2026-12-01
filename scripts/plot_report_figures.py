"""Report-ready PNG figures for the modular-addition results, drawn only from tracked files under docs/ (no results/ needed).
Outputs docs/final/figures/fig{1..5}_*.png. Usage: python scripts/plot_report_figures.py"""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "docs/final/figures"; os.makedirs(OUT, exist_ok=True)
C = {"sup": "#7f7f7f", "kd2": "#e08a1e", "T8": "#1b9e77", "tonly": "#7570b3", "key": "#d62728", "rand": "#bbbbbb"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
save = lambda fig, n: (fig.tight_layout(), fig.savefig(f"{OUT}/{n}.png", dpi=200), plt.close(fig))
L = json.load(open("docs/final/ladder_summary.json")); M = json.load(open("docs/final/mech_summary.json")); P = json.load(open("docs/phase3e/pilot_summary.json"))

# ---------------------------------------------------------------- Fig 1: Fourier identification + causal validation (teacher A)
ci = json.load(open("docs/phase2/teacher_A/circuit_metrics.json")); ab = json.load(open("docs/phase2/teacher_A/ablation_step30000.json"))
spec = np.array(ci["rows"][-1]["emb_spectrum"]); key = ab["key_freqs"]; ks = np.arange(1, len(spec) + 1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
ax[0].bar(ks, spec, color=["#d62728" if k in key else "#9ecae1" for k in ks])
for k in key: ax[0].annotate(str(k), (k, spec[k - 1]), ha="center", va="bottom", fontsize=9, color="#d62728")
ax[0].set_xlabel("Fourier frequency k"); ax[0].set_ylabel("share of embedding energy (DC excluded)"); ax[0].set_title("Teacher A embedding spectrum (step 30,000)")
labels = ["intact", "remove key\n{5,8,44,50}", "remove random\nnon-key (mean\nof 100 sets)", "keep only\nkey (+DC)"]
e = ab["embed"]; vals = [ab["baseline"]["val_acc"], e["key_all"]["val_acc"], e["random_nonkey"]["val_acc"]["mean"], e["keep_only_key_plus_dc"]["val_acc"]]
cols = ["#7f7f7f", "#d62728", "#9ecae1", "#1b9e77"]
ax[1].bar(range(4), vals, color=cols)
for i, v in enumerate(vals): ax[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labels, fontsize=8); ax[1].set_ylim(0, 1.15); ax[1].set_ylabel("validation accuracy"); ax[1].set_title("Causal check: embedding-space ablation")
save(fig, "fig1_fourier_identification")

# ---------------------------------------------------------------- Fig 2: teacher-frequency transfer
rows = list(csv.DictReader(open("docs/phase2/aggregate/master_table.csv")))
pairs = {}
for r in rows: pairs.setdefault((r["config"], r["seed"]), {})[r["cond"]] = r
cfgc = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.35]})
for j, (col, ttl) in enumerate((("recall", "recall of teacher key set"), ("excess_recall", "excess recall (recall - |S|/56)"))):
    d = []
    for (c, s), v in pairs.items():
        a, b = float(v["supervised"][col]), float(v["kd"][col]); d.append(b - a)
        ax[j].plot([0, 1], [a, b], "-o", color=cfgc[c], alpha=.55, ms=4)
    ax[j].set_xticks([0, 1]); ax[j].set_xticklabels(["supervised", "KD (T=2)"]); ax[j].set_title(f"{ttl}\nmean paired gain {np.mean(d):+.2f} (30 pairs)", fontsize=9.5); ax[j].set_xlim(-.3, 1.3)
ax[0].plot([], [], color=cfgc["A"], label="config A"); ax[0].plot([], [], color=cfgc["B"], label="config B"); ax[0].plot([], [], color=cfgc["C"], label="config C"); ax[0].legend(fontsize=8, loc="upper left")
names = [("supervised", "supervised", "sup"), ("kd_T2", "KD T=2", "kd2"), ("kd_T8", "KD T=8", "T8"), ("tonly_T16", "teacher-only", "tonly")]
rng = np.random.default_rng(0)
for i, (k, lab, ck) in enumerate(names):
    v = np.array([m["teacher_key_recovered"] for m in M["breadth_models"][k].values()])
    ax[2].scatter(i + rng.uniform(-.15, .15, len(v)), v, s=18, color=C[ck], alpha=.7); ax[2].hlines(np.median(v), i - .3, i + .3, color="k", lw=2)
ax[2].set_xticks(range(4)); ax[2].set_xticklabels([n[1] for n in names]); ax[2].set_ylabel("fraction of teacher key set recovered"); ax[2].set_title("25 out-of-pilot pairs (bar = median)", fontsize=9.5)
fig.suptitle("Students that learn from a teacher recover its key Fourier frequencies (frequency alignment, not full circuit transfer)", fontsize=10.5)
save(fig, "fig2_circuit_transfer")

# ---------------------------------------------------------------- Fig 3: baseline ladder (steps and FLOPs)
cond = L["out_of_pilot"]["conditions"]; order = [("sup", "supervised"), ("kd2", "KD T=2"), ("std_T8", "KD T=8"), ("tonly", "teacher-only\nsoftened KD")]; cc = [C["sup"], C["kd2"], C["T8"], C["tonly"]]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, (m, scale, ttl, fmt) in zip(ax, (("steps", 1, "Steps to sustained 95% validation accuracy", "{:,.0f}"), ("flops", 1e12, "Student training FLOPs to convergence (x1e12)", "{:.1f}"))):
    v = np.array([cond[k][f"pooled_{m}"] for k, _ in order]) / scale; lo = np.array([cond[k][f"pooled_{m}_ci"][0] for k, _ in order]) / scale; hi = np.array([cond[k][f"pooled_{m}_ci"][1] for k, _ in order]) / scale
    a.bar(range(4), v, color=cc, yerr=[v - lo, hi - v], capsize=4)
    for i, x in enumerate(v): a.text(i, hi[i] + 0.015 * hi.max(), fmt.format(x), ha="center", fontsize=9)
    a.set_xticks(range(4)); a.set_xticklabels([n for _, n in order], fontsize=9); a.set_title(ttl, fontsize=10)
ax[0].set_ylabel("mean steps (non-converged charged 30,000)"); ax[1].set_ylabel("FLOPs (x1e12)")
fig.suptitle("Baseline ladder, 25 out-of-pilot pairs, 3 teacher/split configs (bars: mean, whiskers: stratified paired bootstrap 95% CI; supervised converged 20/25, others 25/25)", fontsize=9.5)
save(fig, "fig3_training_efficiency")

# ---------------------------------------------------------------- Fig 4: frequency-guided pilot
R = P["rows"]; pr = ["A:100", "A:104", "A:103", "B:102", "C:105"]
items = [("std_T8", "KD T=8\n(tuned KD)", C["T8"]), ("key_l100", "T=8 + key-frequency\nalignment (lambda=100)", C["key"]), ("rand_l100", "T=8 + random-frequency\nalignment (control)", C["rand"]), ("tonly_T16", "teacher-only\nsoftened KD", C["tonly"])]
fig, ax = plt.subplots(figsize=(8.2, 4.4))
v = [R[k]["mean_flops"] / 1e12 for k, _, _ in items]
ax.bar(range(len(items)), v, color=[c for *_, c in items])
for i in range(len(items)):
    ax.text(i, v[i] + .05, f"{v[i]:.2f}", ha="center")
ax.set_xticks(range(len(items))); ax.set_xticklabels([n for _, n, _ in items], fontsize=8.5); ax.set_ylabel("mean student FLOPs to convergence (x1e12)")
fl = R["key_l100"]["mean_flops"] / R["std_T8"]["mean_flops"] - 1; wc = R["key_l100"]["mean_wallclock_s"] / R["std_T8"]["mean_wallclock_s"] - 1
ax.set_ylim(0, 4.6)
ax.text(0.5, 0.94, f"Key-frequency alignment vs tuned KD:  {fl:+.0%} student FLOPs, {wc:+.0%} wall-clock", transform=ax.transAxes, ha="center", fontsize=10, bbox=dict(boxstyle="round", fc="#fff3cd", ec="#d62728"))
ax.set_title("Frequency-guided KD pilot (5 outcome-selected pairs, exploratory; not confirmed on the 25 unused pairs)", fontsize=9.5)
save(fig, "fig4_frequency_guided_pilot")

# ---------------------------------------------------------------- Fig 5: circuit-development timing
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
tau = {}
for i, (k, lab, ck) in enumerate(names):
    d = [m for m in M["breadth_models"][k].values() if m["generalize"] and m["milestones"]["dominate"]]
    t = np.array([m["milestones"]["dominate"] / m["generalize"] for m in d]); tau[k] = d
    ax[0].scatter(i + rng.uniform(-.15, .15, len(t)), t, s=18, color=C[ck], alpha=.7); ax[0].hlines(np.median(t), i - .3, i + .3, color="k", lw=2)
ax[0].axhline(1, color="k", lw=.6, ls="--"); ax[0].set_xticks(range(4)); ax[0].set_xticklabels([f"{n[1]}\n(n={len(tau[n[0]])})" for n in names], fontsize=8.5)
ax[0].set_ylabel("step of Fourier dominance / step of generalization"); ax[0].set_title("Fourier dominance (key logit-energy share >= 0.9)\nrelative to sustained 95% val accuracy; dashed = coincident", fontsize=9.5)
ms = ("detect", "dependence", "dominate", "sufficient"); w = .2
for i, (k, lab, ck) in enumerate(names):
    d = [m for m in M["breadth_models"][k].values() if m["generalize"] and all(m["milestones"][x] for x in ms)]
    med = [np.median([m["milestones"][x] / m["generalize"] for m in d]) for x in ms]
    ax[1].bar(np.arange(4) + (i - 1.5) * w, med, w, color=C[ck], label=lab)
ax[1].axhline(1, color="k", lw=.6, ls="--"); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["detect\n(key energy share)", "causal dependence", "dominate", "sufficient\n(key-only val acc)"], fontsize=8.5)
ax[1].set_ylabel("median milestone step / generalization step"); ax[1].set_title("Milestone timing relative to generalization", fontsize=9.5); ax[1].legend(fontsize=8)
save(fig, "fig5_circuit_timing")
print("wrote", sorted(os.listdir(OUT)))
