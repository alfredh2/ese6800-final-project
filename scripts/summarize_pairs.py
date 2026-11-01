"""Summarize Step-4 pair analyses: milestone tables, overlap statistics, and paired plots.
Usage: python scripts/summarize_pairs.py   (reads results/analysis/pairs/*)"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.analysis.pairs import lag, overlap_pvalue, relative_steps

PAIRS = [("A", 100), ("A", 104), ("A", 103), ("B", 102), ("C", 105)]
ROOT = "results/analysis/pairs"
COL = {"supervised": "tab:blue", "kd": "tab:red"}
MS = ["detect", "sufficient", "dependence", "dependence_emb", "dominate", "generalize"]
data = {}
for c, s in PAIRS:
    d = f"{ROOT}/{c}_{s}"
    data[(c, s)] = dict(summary=json.load(open(f"{d}/summary.json")), teacher=json.load(open(f"{d}/teacher.json")),
                        **{k: json.load(open(f"{d}/{k}.json")) for k in COL})


def g(rows, which, key):
    return np.array([r[which][key] for r in rows])


def steps(rows):
    return np.array([r["step"] for r in rows])


# ---------------- tables
L = ["# Step 4: representative pair milestones (auto-generated)", "",
     "Own = key frequencies selected from that model's own final checkpoint (reference MLP-activation rule). Teacher-ref = the configuration's teacher key set. "
     "`candidate` = not an established circuit (see label rules in docs/phase2/step4_representative_pairs.md). `-` = never reached. All steps are absolute training steps.", "",
     "## Frequency sets", "", "| pair | model | status | final val acc | own key frequencies | n | teacher key freqs | overlap | P(overlap ≥ obs) under random sets | specialized neurons (≥85%) |", "|---|---|---|---|---|---|---|---|---|---|"]
for (c, s), d in data.items():
    sm = d["summary"]
    for cond in COL:
        i = sm[cond]; ov = len(set(i["own_key_freqs"]) & set(sm["teacher_key_freqs"]))
        p = overlap_pvalue(len(sm["teacher_key_freqs"]), i["n_own_key"], ov)
        L.append(f"| {c}/{s} | {cond} | {i['status_own']} | {i['final_val_acc']:.3f} | {i['own_key_freqs']} | {i['n_own_key']} | {sm['teacher_key_freqs']} | {ov} | {p:.3f} | {i['frac_neurons_specialized_final']:.2f} |")
        i["overlap"], i["overlap_p"] = ov, p
f = lambda v: "-" if v is None else str(v)
for title, key in (("Own-frequency milestones", "milestones_own"), ("Teacher-referenced milestones (teacher's key frequencies tracked in the student)", "milestones_teacher_ref")):
    L += ["", f"## {title}", "", "| pair | model | " + " | ".join(MS) + " | gen − sufficient | gen − dependence |", "|---|---|" + "---|" * (len(MS) + 2)]
    for (c, s), d in data.items():
        for cond in COL:
            ms = d["summary"][cond][key]
            L.append(f"| {c}/{s} | {cond} | " + " | ".join(f(ms.get(m)) for m in MS) + f" | {f(lag(ms, 'generalize', 'sufficient'))} | {f(lag(ms, 'generalize', 'dependence'))} |")
    L.append("")
L += ["## Reference teachers (same thresholds, own key set)", "", "| config | " + " | ".join(MS) + " |", "|---|" + "---|" * len(MS)]
for c in "ABC":
    t = next(d["teacher"] for (cc, s), d in data.items() if cc == c)["milestones"]
    L.append(f"| {c} | " + " | ".join(f(t.get(m)) for m in MS) + " |")
L += ["", "## Paired differences (supervised − KD; positive = KD earlier), own-frequency milestones, pairs where both reached the milestone", "",
      "| pair | " + " | ".join(MS) + " |", "|---|" + "---|" * len(MS)]
for (c, s), d in data.items():
    a, b = d["summary"]["supervised"]["milestones_own"], d["summary"]["kd"]["milestones_own"]
    L.append(f"| {c}/{s} | " + " | ".join("-" if a.get(m) is None or b.get(m) is None else str(a[m] - b[m]) for m in MS) + " |")

# final-checkpoint ablations (validation rows only)
L += ["", "## Final-checkpoint ablations (validation rows; logit = post-hoc projection of final logits, embed = frequencies projected out of W_E and network re-run)", "",
      "| pair | model | key set | n | base val acc | logit: key removed acc / loss | logit: random non-key acc (mean) | logit: matched acc (energy ratio) | embed: key removed acc / loss | embed: random acc (mean, min) | embed: matched acc (energy ratio) | embed: keep-only-key acc | key-freq logit energy |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for (c, s), d in data.items():
    for cond in COL:
        for setname, label in (("own", "own"), ("teacher", "teacher-ref")):
            r = json.load(open(f"{ROOT}/{c}_{s}/{cond}.json"))
            rep = r["ablation"][setname]; lg, em = rep["logit"], rep["embed"]
            last = r["rows"][-1][setname]
            L.append(f"| {c}/{s} | {cond} | {label} | {len(rep['key_freqs'])} | {rep['baseline']['val_acc']:.3f} | {lg['key_all']['val_acc']:.3f} / {lg['key_all']['val_loss']:.3g} | "
                     f"{lg['random_nonkey']['val_acc']['mean']:.3f} | {lg['energy_matched_nonkey']['result']['val_acc']:.3f} ({lg['energy_matched_nonkey']['mean_energy_ratio_to_key']:.2g}) | "
                     f"{em['key_all']['val_acc']:.3f} / {em['key_all']['val_loss']:.3g} | {em['random_nonkey']['val_acc']['mean']:.3f}, {em['random_nonkey']['val_acc']['min']:.3f} | "
                     f"{em['energy_matched_nonkey']['result']['val_acc']:.3f} ({em['energy_matched_nonkey']['mean_energy_ratio_to_key']:.2g}) | {em['keep_only_key_plus_dc']['val_acc']:.3f} | {last['key_logit_energy_frac']:.3f} |")
open(f"{ROOT}/pairs_summary.md", "w").write("\n".join(L) + "\n")
json.dump({f"{c}_{s}": d["summary"] for (c, s), d in data.items()}, open(f"{ROOT}/pairs_summary.json", "w"), indent=1)


# ---------------- plots
def panels(ax, rel):
    for cond in COL:
        pass


def draw(c, s, d, relative):
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    for cond, col in COL.items():
        rows = d[cond]["rows"]; info = d["summary"][cond]
        gen = info["generalize_step"]
        if relative and gen is None:
            continue
        x = np.array(relative_steps(steps(rows), gen)) if relative else steps(rows)
        lab = f"{cond}" + ("" if gen is not None else " (not generalized)")
        ax[0, 0].plot(x, g(rows, "own", "full_train_acc"), "--", color=col, alpha=.6); ax[0, 0].plot(x, g(rows, "own", "full_val_acc"), color=col, label=lab + " val")
        ax[0, 1].plot(x, g(rows, "own", "full_val_loss"), color=col, label=lab + " val loss")
        ax[0, 1].plot(x, g(rows, "own", "restricted_val_loss"), "--", color=col, label="restricted val loss (own)")
        ax[0, 1].plot(x, g(rows, "own", "excluded_train_loss"), ":", color=col, label="excluded train loss (own)")
        ax[0, 2].plot(x, g(rows, "own", "key_logit_energy_frac"), color=col, label=f"{lab}: own set (n={info['n_own_key']})")
        ax[0, 2].plot(x, g(rows, "teacher", "key_logit_energy_frac"), "--", color=col, alpha=.7, label="teacher-ref set")
        ax[1, 0].plot(x, g(rows, "own", "restricted_val_acc"), color=col, label=f"{lab} restricted val acc (own)")
        ax[1, 0].plot(x, g(rows, "own", "restricted_rand_val_acc"), ":", color=col, label="random non-key control")
        ax[1, 0].plot(x, g(rows, "teacher", "restricted_val_acc"), "--", color=col, alpha=.7, label="teacher-ref")
        ax[1, 1].plot(x, g(rows, "own", "embabl_key_train_acc"), color=col, label=f"{lab}: train acc, own key freqs removed from W_E")
        ax[1, 1].plot(x, g(rows, "own", "embabl_rand_train_acc"), ":", color=col, label="random non-key removed")
        ax[1, 1].plot(x, g(rows, "teacher", "embabl_key_train_acc"), "--", color=col, alpha=.7, label="teacher-ref freqs removed")
        ax[1, 2].plot(x, g(rows, "own", "emb_top5"), color=col, label=f"{lab} embedding top-5 share")
        ax[1, 2].plot(x, g(rows, "own", "frac_neurons_specialized"), ":", color=col, label="neurons ≥85% one-freq")
        if not relative and gen is not None:
            for a in ax.flat: a.axvline(gen, color=col, lw=0.8, ls="--", alpha=.5)
    titles = ["accuracy (dashed = train)", "loss", "logit energy in key (a+b) components", "restricted validation accuracy", "causal: embedding-space ablation", "structure: embedding concentration / neuron specialization"]
    for a, t in zip(ax.flat, titles):
        a.set_title(t, fontsize=9); a.legend(fontsize=6.5)
        if relative:
            gens = [d["summary"][k]["generalize_step"] for k in COL if d["summary"][k]["generalize_step"] is not None]
            a.set_xlim(-min(max(gens), 12000), 8000); a.set_xlabel("steps relative to own sustained-95% generalization (linear; x<-12000 clipped)")
            a.axvline(0, color="k", lw=0.8)
        else:
            a.set_xscale("symlog", linthresh=100); a.set_xlim(left=0); a.set_xlabel("optimization step")
    ax[0, 1].set_yscale("log")
    sm = d["summary"]
    fig.suptitle(f"{c}/{s}: supervised vs KD  ({'relative to generalization' if relative else 'absolute steps'}; own = student's own candidate key frequencies, teacher key {sm['teacher_key_freqs']}; vertical line = generalization)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{ROOT}/{c}_{s}/{'relative' if relative else 'absolute'}.png", dpi=130); plt.close(fig)


for (c, s), d in data.items():
    draw(c, s, d, False)
    if any(d["summary"][k]["generalize_step"] is not None for k in COL):
        draw(c, s, d, True)

# overview of milestones
fig, ax = plt.subplots(1, len(PAIRS), figsize=(4 * len(PAIRS), 4.2), sharey=True)
marks = {"detect": "o", "sufficient": "s", "dependence": "^", "generalize": "*"}
for a, ((c, s), d) in zip(ax, data.items()):
    for yi, cond in enumerate(("supervised", "kd")):
        ms = d["summary"][cond]["milestones_own"]
        for m, mk in marks.items():
            if ms.get(m) is not None:
                a.scatter(ms[m], yi, marker=mk, s=90, color=COL[cond], zorder=3)
        a.hlines(yi, 0, 30000, color="lightgray", lw=.5)
    a.set_yticks([0, 1], ["supervised", "KD"]); a.set_title(f"{c}/{s}"); a.set_xlabel("step"); a.set_xlim(0, 30000)
from matplotlib.lines import Line2D
ax[0].legend(handles=[Line2D([], [], marker=mk, ls="", color="gray", label=m) for m, mk in marks.items()], fontsize=7, loc="center left")
fig.suptitle("Milestones (own key frequencies; shape = milestone, colour = model; missing = never reached)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{ROOT}/milestone_overview.png", dpi=130)
print("\n".join(L))
