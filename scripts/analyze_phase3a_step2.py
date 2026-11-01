"""Analysis of the Step 2 screening (temperature / softness / gradient scale). Exploratory: five pilot pairs, one deterministic run per cell.
Writes results/phase3a/step2/analysis/{step2_summary.md,step2_results.json,*.png}. Validation data only."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.analysis.plots import load_rows
from src.metrics import first_sustained_by_window

OUT = "results/phase3a/step2/analysis"; os.makedirs(OUT, exist_ok=True)
PAIRS = [("A", 100), ("A", 104), ("A", 103), ("B", 102), ("C", 105)]
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
FAMILY_ORDER = (["supervised", "std_T1", "std_T2", "std_T4", "std_T8", "std_T16", "std_T32", "std_T64", "tonly_T4", "tonly_T8", "tonly_T16", "tonly_T32", "tonly_T64", "pilot_equiv",
                 "gc_std2_matchsoft", "gc_std2_x10", "gc_tonly16_matchstd", "gc_tonly16_x0p1", "gc_tonly16_x10", "ls_matched_tonly16"] +
                ["pilot_scaled_full", "pilot_key_only_soft", "pilot_onehot_soft"])
REF = {"supervised": lambda c, s: f"{ROOT[c]}/seed_{s}/supervised", "std_T2": lambda c, s: f"results/phase3a/runs/{c}_{s}/full_grid",
       "pilot_scaled_full": lambda c, s: f"results/phase3a/runs/{c}_{s}/scaled_to_key_removed", "pilot_key_only_soft": lambda c, s: f"results/phase3a/runs/{c}_{s}/key_only_matched_key_removed",
       "pilot_onehot_soft": lambda c, s: f"results/phase3a/runs/{c}_{s}/onehot_matched_key_removed"}
CAP = 30000
conds = {c: json.load(open(f"results/phase3a/step2/conditions_{c}.json")) for c in "ABC"}
gd = json.load(open("results/phase3a/step2/gradient_diagnostics.json"))


def path(name, c, s):
    return REF[name](c, s) if name in REF else f"results/phase3a/step2/runs/{c}_{s}/{name}"


R = {}
for name in FAMILY_ORDER:
    for c, s in PAIRS:
        d = path(name, c, s)
        if not os.path.exists(f"{d}/summary.json"):
            continue
        rows = load_rows(d); sm = json.load(open(f"{d}/summary.json"))
        steps = [r["step"] for r in rows]; va = [r["val_acc"] for r in rows]
        conv = first_sustained_by_window(steps, va, 0.95)
        horizon = rows[-1]["step"]
        use = conv if conv is not None else horizon
        row_at = next(r for r in rows if r["step"] == use)
        at = lambda st: next((r["val_acc"] for r in rows if r["step"] >= st), None)
        reg = bool(conv is not None and min(a for st_, a in zip(steps, va) if st_ >= conv) < 0.95)
        R[(name, c, s)] = dict(regressed=reg, conv=conv, horizon=horizon, converged=conv is not None, final_val=rows[-1]["val_acc"], max_val=max(va), flops=row_at["train_flops"], time_s=row_at["elapsed_s"],
                               acc200=at(200), acc500=at(500), acc1000=at(1000), acc3000=at(3000), steps=steps, va=va, ce=[r["ce_loss"] for r in rows], kd=[r["kd_loss"] for r in rows],
                               trunc=conv if conv is not None else CAP)
names = [n for n in FAMILY_ORDER if any((n, c, s) in R for c, s in PAIRS)]
f = lambda v, fmt=".0f": "-" if v is None else format(v, fmt)
L = ["# Phase 3A Step 2: temperature, softness and gradient-scale screening (auto-generated)", "",
     "**Exploratory screening, five pilot pairs (A/100, A/104, A/103, B/102, C/105), one deterministic run per cell.** α = 0.5; the student KD temperature is T_s, the teacher's is T_t; loss = (1−α) CE + α·λ·T_s²·KL(softmax(t/T_t) ‖ softmax(s/T_s)). "
     "Teacher logits are the teacher's outputs on the training rows only. Steps are 'sustained 95% validation accuracy' (all evals ≥ 0.95 over ≥ 400 steps; evaluated every 25 steps up to step 1,000, then every 100). "
     "NC = not converged within the horizon (30,000 steps unless a run was stopped 3,000 steps after reaching the target; stopped runs are converged runs, so no NC run was stopped early). "
     "Numerical noise floor from the Step-1 audit: nominally identical runs differ by up to ~1,000–2,400 steps in slow regimes, so differences of that size between slow conditions are not interpretable.", ""]
# --- T1: definitions
L += ["## Condition definitions, target properties and initial gradients", "",
      "T_t^eff = effective teacher temperature. Target entropy and p(correct) are means over training rows for config A / B / C. Gradient columns: mean over the five pairs at the saved student initialization "
      "(parameter space, full training batch): ‖g_total‖ relative to the supervised-CE gradient norm, and cosine with the supervised-CE gradient.", "",
      "| condition | family | T_s | T_t (eff.) | λ (A / B / C) | target entropy (nats) A / B / C | p(correct) A / B / C | ‖g_tot‖/‖g_CE‖ | cos(g_tot, g_CE) | cos(g_KD-term, g_CE) |", "|---|---|---|---|---|---|---|---|---|---|"]
for n in names:
    if n.startswith("pilot_") and n != "pilot_equiv" or n == "supervised":
        continue
    cd = [conds[c][n] for c in "ABC"]
    g = [gd[f"{c}:{s}"]["conditions"][n] for c, s in [(p[0], str(p[1])) for p in PAIRS]]
    L.append(f"| {n} | {cd[0]['family']} | {cd[0]['kd_temperature']:g} | {cd[0]['T_t_effective']:.1f} / {cd[1]['T_t_effective']:.1f} / {cd[2]['T_t_effective']:.1f} | "
             f"{cd[0]['kd_weight']:.3g} / {cd[1]['kd_weight']:.3g} / {cd[2]['kd_weight']:.3g} | {cd[0]['entropy']:.3f} / {cd[1]['entropy']:.3f} / {cd[2]['entropy']:.3f} | "
             f"{cd[0]['p_correct']:.3f} / {cd[1]['p_correct']:.3f} / {cd[2]['p_correct']:.3f} | {np.mean([x['total_over_supervised_norm'] for x in g]):.2f} | {np.mean([x['cos_total_vs_supervised_ce'] for x in g]):.2f} | {np.mean([x['cos_kd_term_vs_supervised_ce'] for x in g]):.2f} |")
# --- T2: convergence
L += ["", "## Steps to sustained 95% validation accuracy (final validation accuracy in parentheses)", "", "| condition | " + " | ".join(f"{c}/{s}" for c, s in PAIRS) + " | converged | median steps (converged) | RMST (NC = 30,000) | mean final val acc | regressed below 95% after first reaching it |", "|---|" + "---|" * (len(PAIRS) + 5)]
agg = {}
for n in names:
    rs = [R.get((n, c, s)) for c, s in PAIRS]
    cells = ["n/a" if r is None else (f"{r['conv']}" if r["converged"] else "NC") + ("" if r is None else f" ({r['final_val']:.2f})") for r in rs]
    ok = [r for r in rs if r is not None]
    if len(ok) < len(PAIRS):
        L.append(f"| {n} | " + " | ".join(cells) + " | (incomplete) | | | | |"); continue
    conv = [r["conv"] for r in ok if r["converged"]]
    agg[n] = dict(n_conv=len(conv), median=float(np.median(conv)) if conv else None, rmst=float(np.mean([r["trunc"] for r in ok])), final=float(np.mean([r["final_val"] for r in ok])))
    L.append(f"| {n} | " + " | ".join(cells) + f" | {len(conv)}/{len(ok)} | {f(agg[n]['median'])} | {agg[n]['rmst']:.0f} | {agg[n]['final']:.3f} | {sum(r['regressed'] for r in ok)}/{len(ok)} |")
# --- T3: compute
L += ["", "## Student compute and wall-clock to convergence (mean over pairs; non-converged runs charged the full horizon)", "",
      "FLOPs are analytic matmul counts, identical per step for every condition (1.07e14 per 30,000 steps). The logged wall-clock was measured while other jobs shared the GPU for part of this study, so the clean estimate uses a separate benchmark with the GPU otherwise idle "
      f"({json.load(open('results/phase3a/step2/bench_clean.json'))['ms_per_step']:.2f} ms per KD training step, evaluation excluded): clean wall-clock = steps to convergence (or horizon) × that.", "",
      "| condition | student FLOPs | logged wall-clock (s, contended) | clean wall-clock estimate (s) | teacher training FLOPs (one-off) | fully accounted FLOPs (single student) |", "|---|---|---|---|---|---|"]
T_FLOPS = json.load(open("results/teacher/summary.json"))["final"]["train_flops"]
for n in names:
    rs = [R.get((n, c, s)) for c, s in PAIRS]
    if any(r is None for r in rs):
        continue
    sf = np.mean([r["flops"] for r in rs]); st = np.mean([r["time_s"] for r in rs])
    clean = np.mean([r["conv"] if r["converged"] else r["horizon"] for r in rs]) * json.load(open("results/phase3a/step2/bench_clean.json"))["ms_per_step"] / 1000
    L.append(f"| {n} | {sf:.2e} | {st:.1f} | {clean:.1f} | {0 if n == 'supervised' else T_FLOPS:.2e} | {sf + (0 if n == 'supervised' else T_FLOPS):.3e} |")
# --- early learning
L += ["", "## Early learning: mean validation accuracy at steps 200 / 500 / 1,000 / 3,000", "", "| condition | 200 | 500 | 1,000 | 3,000 |", "|---|---|---|---|---|"]
for n in names:
    rs = [R.get((n, c, s)) for c, s in PAIRS]
    if any(r is None for r in rs):
        continue
    L.append(f"| {n} | " + " | ".join(f"{np.mean([r[k] for r in rs if r[k] is not None]):.2f}" for k in ("acc200", "acc500", "acc1000", "acc3000")) + " |")
open(f"{OUT}/step2_summary.md", "w").write("\n".join(L) + "\n")
json.dump({"aggregate": agg, "per_run": {f"{c}_{s}_{n}": {k: v for k, v in r.items() if k not in ("steps", "va", "ce", "kd")} for (n, c, s), r in R.items()}}, open(f"{OUT}/step2_results.json", "w"), indent=1, default=float)

# --- plots
col = {"supervised": "tab:blue", "std_T2": "tab:red", "std_T16": "salmon", "std_T64": "darkred", "tonly_T16": "tab:green", "tonly_T64": "olive", "pilot_equiv": "tab:orange",
       "gc_std2_matchsoft": "tab:pink", "gc_tonly16_matchstd": "tab:purple", "ls_matched_tonly16": "tab:gray", "pilot_scaled_full": "gold"}
fig, ax = plt.subplots(1, len(PAIRS), figsize=(4.2 * len(PAIRS), 4.4), squeeze=False)
for j, (c, s) in enumerate(PAIRS):
    for n, cl in col.items():
        r = R.get((n, c, s))
        if r is not None:
            ax[0, j].plot(r["steps"], r["va"], color=cl, lw=1.3, ls="--" if n in ("pilot_scaled_full",) else "-", label=n)
    ax[0, j].set_xscale("symlog", linthresh=100); ax[0, j].set_xlim(0, 30000); ax[0, j].set_title(f"{c}/{s}"); ax[0, j].set_xlabel("step"); ax[0, j].set_ylabel("validation accuracy")
ax[0, 0].legend(fontsize=6)
fig.suptitle("Validation accuracy vs step for the most informative conditions", fontsize=9); fig.tight_layout(); fig.savefig(f"{OUT}/curves_key_conditions.png", dpi=120); plt.close(fig)
# entropy vs steps
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for a, fam, T_list, ttl in ((ax[0], "std", [1, 2, 4, 8, 16, 32, 64], "standard KD (T_s = T_t = T)"), (ax[1], "tonly", [2, 4, 8, 16, 32, 64], "teacher-only temperature (T_s = 2, T_t varied)")):
    for c, s in PAIRS:
        xs, ys, nc = [], [], []
        for T in T_list:
            n = f"std_T{T}" if (fam == "std" or T == 2) else f"tonly_T{T}"
            r = R.get((n, c, s))
            if r is None:
                continue
            ent = conds[c]["std_T2" if T == 2 else n]["entropy"] if True else 0
            xs.append(ent); ys.append(r["trunc"]); nc.append(not r["converged"])
        a.plot(xs, ys, "-", lw=0.8, alpha=0.6, label=f"{c}/{s}")
        a.scatter([x for x, n_ in zip(xs, nc) if not n_], [y for y, n_ in zip(ys, nc) if not n_], s=22)
        a.scatter([x for x, n_ in zip(xs, nc) if n_], [y for y, n_ in zip(ys, nc) if n_], s=30, facecolors="none", edgecolors="k")
    a.set_yscale("log"); a.set_xlabel("mean target entropy at T_t (nats; ln 113 = 4.73)"); a.set_ylabel("steps to sustained 95% (hollow = not converged by 30,000)"); a.set_title(ttl, fontsize=9)
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/steps_vs_target_entropy.png", dpi=120); plt.close(fig)
# gradient-scale controls
gcn = [("gc_std2_matchsoft", "std T=2\nλ matched\nto soft"), ("std_T2", "std T=2\nλ=1"), ("gc_std2_x10", "std T=2\nλ=10"), ("gc_tonly16_x0p1", "soft T_t=16\nλ=0.1"),
       ("tonly_T16", "soft T_t=16\nλ=1"), ("gc_tonly16_matchstd", "soft T_t=16\nλ matched\nto std"), ("gc_tonly16_x10", "soft T_t=16\nλ=10")]
fig, a = plt.subplots(figsize=(11, 4.6)); w = 0.8 / len(PAIRS)
for j, (c, s) in enumerate(PAIRS):
    a.bar(np.arange(len(gcn)) + j * w, [R[(n, c, s)]["trunc"] if (n, c, s) in R else np.nan for n, _ in gcn], w, label=f"{c}/{s}")
a.set_yscale("log"); a.set_xticks(np.arange(len(gcn)) + 0.4, [g for _, g in gcn], fontsize=7); a.set_ylabel("steps to sustained 95% (30,000 = not converged)"); a.legend(fontsize=7)
a.set_title("Gradient-scale controls: target softness vs KD-term weight", fontsize=9); fig.tight_layout(); fig.savefig(f"{OUT}/gradient_scale_controls.png", dpi=120); plt.close(fig)
print("\n".join(L))
