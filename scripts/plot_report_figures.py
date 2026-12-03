"""Report-ready PNG figures for the modular-addition results, drawn only from tracked files under docs/ (no results/ needed).
Outputs fig{1..5}_*.png (default docs/final/figures; pass another directory as the first argument to leave the committed
files untouched). Usage: python scripts/plot_report_figures.py [OUT_DIR]
Numbering: fig1 and fig4 are the final report's Figures 1 and 4 (fig4 here also has a standard-CE bar); fig2, fig3, fig5 are
extra slides/report-ready figures of the modular-addition results and are not numbered figures of the paper."""
import csv, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/final/figures"; os.makedirs(OUT, exist_ok=True)
C = {"sup": "#7f7f7f", "kd2": "#e08a1e", "T8": "#1b9e77", "tonly": "#7570b3", "key": "#d62728", "rand": "#bbbbbb"}
plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.titlesize": 17, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
save = lambda fig, n: (fig.tight_layout(), fig.savefig(f"{OUT}/{n}.png", dpi=200), plt.close(fig))
L = json.load(open("docs/final/ladder_summary.json")); M = json.load(open("docs/final/mech_summary.json")); P = json.load(open("docs/phase3e/pilot_summary.json"))

# ---------------------------------------------------------------- Fig 1: Fourier identification + causal validation (teacher A)
ci = json.load(open("docs/phase2/teacher_A/circuit_metrics.json")); ab = json.load(open("docs/phase2/teacher_A/ablation_step30000.json"))
spec = np.array(ci["rows"][-1]["emb_spectrum"]); key = ab["key_freqs"]; ks = np.arange(1, len(spec) + 1)
fig, ax = plt.subplots(1, 2, figsize=(11, 5.4), gridspec_kw={"width_ratios": [1.3, 1]})
ax[0].bar(ks, spec, color=["#d62728" if k in key else "#9ecae1" for k in ks])
for k in key: ax[0].annotate(str(k), (k, spec[k - 1]), ha="center", va="bottom", fontsize=14, color="#d62728")
ax[0].set_xlabel("Fourier frequency k"); ax[0].set_ylabel("embedding energy share"); ax[0].set_title("Teacher frequencies")
labels = ["intact", "remove\nkey", "remove\nrandom", "keep\nonly key"]
e = ab["embed"]; vals = [ab["baseline"]["val_acc"], e["key_all"]["val_acc"], e["random_nonkey"]["val_acc"]["mean"], e["keep_only_key_plus_dc"]["val_acc"]]
cols = ["#7f7f7f", "#d62728", "#9ecae1", "#1b9e77"]
ax[1].bar(range(4), vals, color=cols)
for i, v in enumerate(vals): ax[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=14)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labels, fontsize=13); ax[1].set_ylim(0, 1.15); ax[1].set_ylabel("validation accuracy"); ax[1].set_title("Ablation")
save(fig, "fig1_fourier_identification")

# ---------------------------------------------------------------- Fig 2: teacher-frequency transfer
rows = list(csv.DictReader(open("docs/phase2/aggregate/master_table.csv")))
pairs = {}
for r in rows: pairs.setdefault((r["config"], r["seed"]), {})[r["cond"]] = r
cfgc = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}
fig, ax = plt.subplots(1, 3, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.35]})
for j, (col, ttl) in enumerate((("recall", "Recall"), ("excess_recall", "Excess recall"))):
    d = []
    for (c, s), v in pairs.items():
        a, b = float(v["supervised"][col]), float(v["kd"][col]); d.append(b - a)
        ax[j].plot([0, 1], [a, b], "-o", color=cfgc[c], alpha=.55, ms=4)
    ax[j].set_xticks([0, 1]); ax[j].set_xticklabels(["supervised", "KD (T=2)"]); ax[j].set_title(f"{ttl} (gain {np.mean(d):+.2f})", fontsize=15); ax[j].set_xlim(-.3, 1.3)
ax[0].plot([], [], color=cfgc["A"], label="config A"); ax[0].plot([], [], color=cfgc["B"], label="config B"); ax[0].plot([], [], color=cfgc["C"], label="config C"); ax[0].legend(fontsize=13, loc="upper left")
names = [("supervised", "supervised", "sup"), ("kd_T2", "KD T=2", "kd2"), ("kd_T8", "KD T=8", "T8"), ("tonly_T16", "teacher-\nonly", "tonly")]
rng = np.random.default_rng(0)
for i, (k, lab, ck) in enumerate(names):
    v = np.array([m["teacher_key_recovered"] for m in M["breadth_models"][k].values()])
    ax[2].scatter(i + rng.uniform(-.15, .15, len(v)), v, s=18, color=C[ck], alpha=.7); ax[2].hlines(np.median(v), i - .3, i + .3, color="k", lw=2)
ax[2].set_xticks(range(4)); ax[2].set_xticklabels([n[1] for n in names]); ax[2].set_ylabel("teacher key set recovered"); ax[2].set_title("Recall, 25 unseen pairs", fontsize=15)
fig.suptitle("Teacher frequency transfer", fontsize=17)
save(fig, "fig2_circuit_transfer")

# ---------------------------------------------------------------- Fig 3: baseline ladder (steps and FLOPs)
cond = L["out_of_pilot"]["conditions"]; order = [("sup", "supervised"), ("kd2", "KD T=2"), ("std_T8", "KD T=8"), ("tonly", "teacher-\nonly")]; cc = [C["sup"], C["kd2"], C["T8"], C["tonly"]]
fig, ax = plt.subplots(1, 2, figsize=(11, 5.4))
for a, (m, scale, ttl, fmt) in zip(ax, (("steps", 1, "Steps to 95% accuracy", "{:,.0f}"), ("flops", 1e12, "Student FLOPs", "{:.1f}"))):
    v = np.array([cond[k][f"pooled_{m}"] for k, _ in order]) / scale; lo = np.array([cond[k][f"pooled_{m}_ci"][0] for k, _ in order]) / scale; hi = np.array([cond[k][f"pooled_{m}_ci"][1] for k, _ in order]) / scale
    a.bar(range(4), v, color=cc, yerr=[v - lo, hi - v], capsize=4)
    for i, x in enumerate(v): a.text(i, hi[i] + 0.015 * hi.max(), fmt.format(x), ha="center", fontsize=14)
    a.set_xticks(range(4)); a.set_xticklabels([n for _, n in order], fontsize=14); a.set_title(ttl, fontsize=15)
ax[0].set_ylabel("mean steps"); ax[1].set_ylabel("FLOPs (x1e12)")
fig.suptitle("Training efficiency", fontsize=17)
save(fig, "fig3_training_efficiency")

# ---------------------------------------------------------------- Fig 4: frequency-guided pilot
R = P["rows"]; pr = ["A:100", "A:104", "A:103", "B:102", "C:105"]
from matplotlib.patches import Patch
items = [("supervised", "Standard\nCE", C["sup"], "Standard cross-entropy: train on labels only, no teacher (baseline)"),
         ("std_T8", "KD\nT=8", C["T8"], "Tuned knowledge distillation: match the teacher's softened outputs (T=8) (baseline)"),
         ("tonly_T16", "Teacher-only\nsoftening", C["tonly"], "Distillation with only the teacher softened (T=16) (baseline)"),
         ("rand_l100", "KD + random\nfrequencies", C["rand"], "Tuned KD + extra loss on random frequencies (control)"),
         ("key_l100", "KD + key\nfrequencies", C["key"], "OUR INTERVENTION: tuned KD + extra loss emphasizing the teacher's key Fourier frequencies")]
fig, ax = plt.subplots(figsize=(11, 8))
v = [R[k]["mean_flops"] / 1e12 for k, *_ in items]
bars = ax.bar(range(len(items)), v, color=[c for _, _, c, _ in items], edgecolor=["k" if k == "key_l100" else "none" for k, *_ in items], linewidth=2.5)
ax.set_yscale("log"); ax.set_ylim(0.8, 400)
for i in range(len(items)):
    ax.text(i, v[i] * 1.12, f"{v[i]:.2f}", ha="center", fontsize=14, fontweight="bold" if items[i][0] == "key_l100" else None)
ax.annotate("our intervention", xy=(4, v[4] * 1.6), xytext=(4, 28), ha="center", fontsize=14, color=C["key"], fontweight="bold", arrowprops=dict(arrowstyle="->", color=C["key"], lw=2))
ax.set_xticks(range(len(items))); ax.set_xticklabels([n for _, n, _, _ in items], fontsize=13.5); ax.set_ylabel("student FLOPs to 95% accuracy (x1e12, log scale)")
ax.legend([Patch(fc=c, ec="k" if k == "key_l100" else "none", lw=2) for k, _, c, _ in items], [d for *_, d in items], loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=12, frameon=False)
ax.set_title("Frequency-guided KD", fontsize=16)
save(fig, "fig4_frequency_guided_pilot")

# ---------------------------------------------------------------- Fig 5: circuit-development timing
fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1.2]})
tau = {}
for i, (k, lab, ck) in enumerate(names):
    d = [m for m in M["breadth_models"][k].values() if m["generalize"] and m["milestones"]["dominate"]]
    t = np.array([m["milestones"]["dominate"] / m["generalize"] for m in d]); tau[k] = d
    ax[0].scatter(i + rng.uniform(-.15, .15, len(t)), t, s=18, color=C[ck], alpha=.7); ax[0].hlines(np.median(t), i - .3, i + .3, color="k", lw=2)
ax[0].axhline(1, color="k", lw=.6, ls="--"); ax[0].set_xticks(range(4)); ax[0].set_xticklabels([f"{n[1].replace('-'+chr(10), '-')}\n(n={len(tau[n[0]])})" for n in names], fontsize=13.5)
ax[0].set_ylabel("dominance step / generalization step"); ax[0].set_title("Fourier dominance timing", fontsize=16)
ms = ("detect", "dependence", "dominate", "sufficient"); w = .2
for i, (k, lab, ck) in enumerate(names):
    d = [m for m in M["breadth_models"][k].values() if m["generalize"] and all(m["milestones"][x] for x in ms)]
    med = [np.median([m["milestones"][x] / m["generalize"] for m in d]) for x in ms]
    ax[1].bar(np.arange(4) + (i - 1.5) * w, med, w, color=C[ck], label=lab)
ax[1].axhline(1, color="k", lw=.6, ls="--"); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["detect", "causal\ndependence", "dominate", "sufficient"], fontsize=13.5)
ax[1].set_ylabel("milestone step / generalization step"); ax[1].set_title("Milestone timing", fontsize=16); ax[1].legend(fontsize=13)
save(fig, "fig5_circuit_timing")
print("wrote", sorted(os.listdir(OUT)))
