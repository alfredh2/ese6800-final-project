"""Baseline-ladder confirmation analysis (supervised, T=2 KD, T=8 KD, teacher-only softened KD) on the 25 out-of-pilot pairs, with the five
pilot pairs reported separately (never pooled). Also the end-to-end accounting including the frequency-guided pilot condition (five pairs only).
Steps = first step starting >= 400 steps of validation accuracy >= 0.95 (window metric; non-converged runs are charged the 30,000-step budget in
restricted means). FLOPs = steps x measured per-step FLOPs; wall-clock = steps x clean per-step time (results/ladder/bench_clean.json).
Uncertainty: the unit is the student pair; the three teachers/splits are fixed strata (n = 3 teachers cannot estimate teacher-to-teacher variance), so
we report per-configuration estimates, the equal-weight pooled estimate with a stratified paired bootstrap over pairs, and how many configurations agree.
Usage: python scripts/analyze_ladder.py  -> results/ladder/ladder_summary.{json,md}, ladder.png"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.metrics import first_sustained_by_window

CAP, B = 30000, 20000
CONFIGS = "ABC"
PILOT = ["A:100", "A:104", "A:103", "B:102", "C:105"]
OUT = [f"{c}:{s}" for c in CONFIGS for s in range(100, 110) if f"{c}:{s}" not in PILOT]
assert len(OUT) == 25
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
NOISE_FLOOR = 450      # largest |difference| between the T=8 baseline and 3e-6-logit-noise replicates over the five pilot pairs (Phase 3E)
bench = json.load(open("results/ladder/bench_clean.json"))["ms_per_step_median"]
pilot = json.load(open("results/phase3e/pilot_summary.json"))
prep = json.load(open("results/phase3e/prep.json"))
rng = np.random.default_rng(0)
NAMES = {"sup": "supervised", "kd2": "KD T=2 (original)", "std_T8": "KD T=8", "tonly": "teacher-only softened KD (T_t=16, T_s=2)"}


def run_dir(cond, spec):
    c, s = spec.split(":")
    if cond == "sup": return f"{ROOT[c]}/seed_{s}/supervised"
    if cond == "kd2": return f"{ROOT[c]}/seed_{s}/kd"
    name = {"std_T8": "std_T8", "tonly": "tonly_T16"}[cond]
    return (f"results/phase3a/step2/runs/{c}_{s}/{name}" if spec in PILOT else f"results/ladder/runs/{c}_{s}/{name}")


def load(run):
    rows = [json.loads(l) for l in open(f"{run}/metrics.jsonl")]
    steps, acc = [r["step"] for r in rows], [r["val_acc"] for r in rows]
    st = first_sustained_by_window(steps, acc, 0.95)
    reg = st is not None and any(a < 0.95 for s_, a in zip(steps, acc) if s_ > st)
    return dict(steps=st, regressed=reg, final_val=rows[-1]["val_acc"], flops_step=rows[-1]["train_flops"] / max(rows[-1]["step"], 1),
                cache=json.load(open(f"{run}/summary.json"))["cost"].get("teacher_inference_flops", 0))


def ms_step(cond): return bench["supervised_student"] if cond == "sup" else bench["kd_student"]
R = {k: {sp: load(run_dir(k, sp)) for sp in PILOT + OUT} for k in NAMES}
cfg_of = lambda sp: sp[0]
trunc = lambda k, sp: R[k][sp]["steps"] if R[k][sp]["steps"] is not None else CAP
flops = lambda k, sp: trunc(k, sp) * R[k][sp]["flops_step"]
wall = lambda k, sp: trunc(k, sp) * ms_step(k) / 1000
METRIC = {"steps": trunc, "flops": flops, "wallclock_s": wall}


def pooled(vals, pairs):
    """25 out-of-pilot pairs: equal-weight mean over configurations of the within-configuration mean. Five pilot pairs (A 3, B 1, C 1): plain pair mean."""
    if set(pairs) <= set(PILOT):
        return float(np.mean([vals[sp] for sp in pairs]))
    return float(np.mean([np.mean([vals[sp] for sp in pairs if cfg_of(sp) == c]) for c in CONFIGS]))


def boot(fn, pairs):
    """Stratified (by configuration) bootstrap over pairs; fn(resampled pair list) -> float."""
    strata = [[sp for sp in pairs if cfg_of(sp) == c] for c in CONFIGS]
    out = np.empty(B)
    for b in range(B):
        out[b] = fn([s[i] for s in strata for i in rng.integers(0, len(s), len(s))])
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def rm_of(k, m, pairs): return pooled({sp: METRIC[m](k, sp) for sp in pairs}, pairs)
def cond_table(pairs):
    t = {}
    for k in NAMES:
        per_cfg = {c: dict(n=sum(cfg_of(sp) == c for sp in pairs), converged=sum(R[k][sp]["steps"] is not None for sp in pairs if cfg_of(sp) == c),
                           **{m: float(np.mean([METRIC[m](k, sp) for sp in pairs if cfg_of(sp) == c])) for m in METRIC}) for c in CONFIGS}
        st = [R[k][sp]["steps"] for sp in pairs if R[k][sp]["steps"] is not None]
        t[k] = dict(converged=sum(R[k][sp]["steps"] is not None for sp in pairs), n=len(pairs), median_steps_converged=float(np.median(st)) if st else None,
                    regressed=sum(R[k][sp]["regressed"] for sp in pairs), mean_final_val=float(np.mean([R[k][sp]["final_val"] for sp in pairs])),
                    **{f"pooled_{m}": rm_of(k, m, pairs) for m in METRIC}, per_config=per_cfg)
        for m in METRIC:
            t[k][f"pooled_{m}_ci"] = boot(lambda ps, k=k, m=m: rm_of(k, m, ps), pairs) if len(pairs) > 5 else None
    return t


def contrast(a, b, pairs):
    """b relative to a (a = reference): pooled relative reduction 1 - b/a for steps/flops/wallclock, with stratified paired bootstrap, per-config values, and pair counts."""
    out = {}
    for m in METRIC:
        f = lambda ps, m=m: 1 - rm_of(b, m, ps) / rm_of(a, m, ps)
        per = {c: 1 - np.mean([METRIC[m](b, sp) for sp in pairs if cfg_of(sp) == c]) / np.mean([METRIC[m](a, sp) for sp in pairs if cfg_of(sp) == c]) for c in CONFIGS}
        out[m] = dict(rel_reduction=float(f(pairs)), ci=boot(f, pairs) if len(pairs) > 5 else None, per_config={c: float(v) for c, v in per.items()},
                      configs_with_reduction=int(sum(v > 0 for v in per.values())))
    d = {sp: trunc(b, sp) - trunc(a, sp) for sp in pairs}
    out["pairs_b_faster_by_gt_floor"] = sum(v < -NOISE_FLOOR for v in d.values()); out["pairs_b_slower_by_gt_floor"] = sum(v > NOISE_FLOOR for v in d.values())
    out["pairs_b_faster"] = sum(v < 0 for v in d.values()); out["n_pairs"] = len(pairs)
    both = [sp for sp in pairs if R[a][sp]["steps"] and R[b][sp]["steps"]]
    out["median_step_ratio_both_converged"] = float(np.median([R[b][sp]["steps"] / R[a][sp]["steps"] for sp in both])) if both else None
    out["n_both_converged"] = len(both)
    return out


CONTRASTS = [("sup", "kd2"), ("sup", "std_T8"), ("sup", "tonly"), ("kd2", "std_T8"), ("std_T8", "tonly")]
S = dict(noise_floor_steps=NOISE_FLOOR, out_of_pilot=dict(pairs=OUT, conditions=cond_table(OUT), contrasts={f"{b}_vs_{a}": contrast(a, b, OUT) for a, b in CONTRASTS}),
         pilot=dict(pairs=PILOT, conditions=cond_table(PILOT), contrasts={f"{b}_vs_{a}": contrast(a, b, PILOT) for a, b in CONTRASTS}))
S["per_pair_steps"] = {sp: {k: R[k][sp]["steps"] for k in NAMES} for sp in PILOT + OUT}

# ---------------- end-to-end accounting
teach = {}
for c in CONFIGS:
    ts = json.load(open(f"{TEACHER[c]}/summary.json")); rows = [json.loads(l) for l in open(f"{TEACHER[c]}/metrics.jsonl")]
    conv = ts["first_sustained_step"]; fl_step = rows[-1]["train_flops"] / rows[-1]["step"]
    teach[c] = dict(conv_step=conv, full_budget_flops=ts["final"]["train_flops"], to_convergence_flops=conv * fl_step,
                    full_budget_s=30000 * bench["teacher"] / 1000, to_convergence_s=conv * bench["teacher"] / 1000,
                    cache_flops=R["kd2"][OUT[0]]["cache"], identification_flops=prep["per_config"][c]["identification_flops"],
                    aux_setup_flops=prep["per_config"][c]["setup_flops"])
S["teacher"] = teach
acct = {}
for scope, pairs in (("out_of_pilot", OUT), ("pilot", PILOT)):
    a = {}
    for k in NAMES:
        a[k] = dict(student_flops=rm_of(k, "flops", pairs), student_s=rm_of(k, "wallclock_s", pairs), per_config={c: float(np.mean([flops(k, sp) for sp in pairs if cfg_of(sp) == c])) for c in CONFIGS})
    acct[scope] = a
# frequency-guided pilot (five pairs; key alignment lambda=100): FLOPs per pair from the pilot analysis (includes aux per-step FLOPs); identification once per teacher
freq = {"student_flops": pilot["rows"]["key_l100"]["mean_flops"], "student_s": pilot["rows"]["key_l100"]["mean_wallclock_s"], "converged": pilot["rows"]["key_l100"]["converged"],
        "rmst": pilot["rows"]["key_l100"]["rmst"], "per_pair_steps": pilot["rows"]["key_l100"]["steps"]}
acct["pilot"]["freq_key_l100"] = freq
S["accounting"] = acct
# amortisation: students needed so that the KD pipeline (teacher + cache + per-student) beats N supervised students; per configuration and pooled
am = {}
for scope in ("out_of_pilot",):
    am[scope] = {}
    for basis in ("full_budget", "to_convergence"):
        for k in ("kd2", "std_T8", "tonly"):
            per = {}
            for c in CONFIGS:
                pairs = [sp for sp in OUT if cfg_of(sp) == c]
                sup = np.mean([flops("sup", sp) for sp in pairs]); kd = np.mean([flops(k, sp) for sp in pairs]); tcost = teach[c][f"{basis}_flops"] + teach[c]["cache_flops"]
                per[c] = dict(marginal_saving_flops=float(sup - kd), teacher_cost_flops=float(tcost), break_even_students=float(tcost / (sup - kd)) if sup > kd else None,
                              cost_ratio_kd_over_sup_at_N={str(n): float((tcost + n * kd) / (n * sup)) for n in (1, 10, 25, 100)})
            am[scope][f"{k}/{basis}"] = per
S["amortisation"] = am
# five-pair pilot accounting (pair means; one teacher of 30,000-step budget + cache + identification charged per teacher; break-even vs supervised students)
tc = float(np.mean([t["full_budget_flops"] + t["cache_flops"] for t in teach.values()])); ident = float(np.mean([t["identification_flops"] for t in teach.values()]))
sup5 = rm_of("sup", "flops", PILOT)
S["pilot_end_to_end"] = {k: dict(student_flops=rm_of(k, "flops", PILOT), break_even=tc / (sup5 - rm_of(k, "flops", PILOT)), teacher_cost=tc) for k in ("kd2", "std_T8", "tonly")}
S["pilot_end_to_end"]["freq_key_l100"] = dict(student_flops=freq["student_flops"], break_even=(tc + ident) / (sup5 - freq["student_flops"]), teacher_cost=tc + ident, identification_flops=ident)
json.dump(S, open("results/ladder/ladder_summary.json", "w"), indent=1)

# ---------------- markdown
f = lambda x: f"{x:.2e}"; pct = lambda x: f"{100 * x:.0f}%"
L = ["# Baseline ladder (auto-generated)", "",
     f"Out-of-pilot = 25 pairs (A 7, B 9, C 9; never used in Phase 3A/3E); pilot = 5 outcome-selected pairs, reported separately. Steps: sustained 95% validation accuracy; NC charged {CAP}. Pooled = equal-weight mean of the three configuration means; CI = stratified paired bootstrap over pairs, conditional on the three teachers.", ""]
for scope in ("out_of_pilot", "pilot"):
    d = S[scope]; L += [f"## {scope} ({len(d['pairs'])} pairs)", "", "| condition | converged | regressed <95% | median steps (conv.) | pooled RMST [CI] | student FLOPs [CI] | clean wall-clock s [CI] | per-config RMST A / B / C |", "|---|---|---|---|---|---|---|---|"]
    for k, v in d["conditions"].items():
        ci = lambda m, fm: (f" [{fm(v[f'pooled_{m}_ci'][0])}, {fm(v[f'pooled_{m}_ci'][1])}]" if v[f"pooled_{m}_ci"] else "")
        L.append(f"| {NAMES[k]} | {v['converged']}/{v['n']} | {v['regressed']} | {v['median_steps_converged']:.0f} | {v['pooled_steps']:.0f}{ci('steps', lambda x: f'{x:.0f}')} | {f(v['pooled_flops'])}{ci('flops', f)} | "
                 f"{v['pooled_wallclock_s']:.2f}{ci('wallclock_s', lambda x: f'{x:.2f}')} | " + " / ".join(f"{v['per_config'][c]['steps']:.0f} ({v['per_config'][c]['converged']}/{v['per_config'][c]['n']})" for c in CONFIGS) + " |")
    L += ["", "Relative reduction of the second condition versus the first (pooled, [CI]; per-config A/B/C; configurations with a reduction):", ""]
    for k, v in d["contrasts"].items():
        b, a = k.split("_vs_") if "std_T8_vs" not in k else ("std_T8", k.split("_vs_")[1])
        L.append(f"- **{k}**: steps {pct(v['steps']['rel_reduction'])}" + (f" [{pct(v['steps']['ci'][0])}, {pct(v['steps']['ci'][1])}]" if v["steps"]["ci"] else "") + f" (A/B/C {'/'.join(pct(v['steps']['per_config'][c]) for c in CONFIGS)}, {v['steps']['configs_with_reduction']}/3 configs); "
                 f"FLOPs {pct(v['flops']['rel_reduction'])}; wall-clock {pct(v['wallclock_s']['rel_reduction'])}; faster in {v['pairs_b_faster']}/{v['n_pairs']} pairs ({v['pairs_b_faster_by_gt_floor']} beyond the {NOISE_FLOOR}-step noise floor, {v['pairs_b_slower_by_gt_floor']} slower beyond it); median step ratio {v['median_step_ratio_both_converged']:.2f} over {v['n_both_converged']} both-converged pairs")
    L.append("")
L += ["## Teacher cost and amortisation", "", "| config | teacher converged at | teacher FLOPs (30k budget / to convergence) | teacher clean s (budget / conv.) | cached-logit inference | key-frequency identification | alignment setup |", "|---|---|---|---|---|---|---|"]
for c, t in teach.items():
    L.append(f"| {c} | {t['conv_step']} | {f(t['full_budget_flops'])} / {f(t['to_convergence_flops'])} | {t['full_budget_s']:.0f} / {t['to_convergence_s']:.0f} | {f(t['cache_flops'])} | {f(t['identification_flops'])} | {f(t['aux_setup_flops'])} |")
L += ["", "Break-even number of students (teacher + cache cost / marginal supervised-minus-KD student saving; supervised non-converged runs charged the 30,000-step budget):", "",
      "| scope | KD variant / teacher cost basis | A | B | C | cost ratio KD/supervised at N=1 / 10 / 25 / 100 (pooled over configs) |", "|---|---|---|---|---|---|"]
for scope in am:
    for key, per in am[scope].items():
        be = [("n/a" if per[c]["break_even_students"] is None else f"{per[c]['break_even_students']:.1f}") for c in CONFIGS]
        rat = " / ".join(f"{np.mean([per[c]['cost_ratio_kd_over_sup_at_N'][n] for c in CONFIGS]):.2f}" for n in ("1", "10", "25", "100"))
        L.append(f"| {scope} | {key} | {be[0]} | {be[1]} | {be[2]} | {rat} |")
L += ["", "Five pilot pairs only (pair means; teacher charged at the 30,000-step budget, break-even vs supervised): " + "; ".join(f"{NAMES.get(k, 'T=8 + key alignment (lambda=100)')}: {v['break_even']:.1f} students" for k, v in S["pilot_end_to_end"].items()) + ".",
      "", "## Five-pair pilot including the frequency-guided condition (NOT confirmed on the 25 out-of-pilot pairs)", "",
      "| condition | converged | mean student FLOPs | + one-off per teacher |", "|---|---|---|---|"]
for k in NAMES:
    v = S["pilot"]["conditions"][k]; L.append(f"| {NAMES[k]} | {v['converged']}/5 | {f(v['pooled_flops'])} (wall-clock {v['pooled_wallclock_s']:.2f} s) | teacher + cache |")
L.append(f"| T=8 + key-frequency alignment (lambda=100) | {freq['converged']}/5 | {f(freq['student_flops'])} (incl. +0.6%/step aux FLOPs; wall-clock {freq['student_s']:.2f} s incl. +6.3%/step) | teacher + cache + {f(np.mean([t['identification_flops'] for t in teach.values()]))} identification |")
open("results/ladder/ladder_summary.md", "w").write("\n".join(L) + "\n")

fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
cols = {"sup": "#888", "kd2": "#d95f02", "std_T8": "#1b9e77", "tonly": "#7570b3"}
for i, c in enumerate(CONFIGS):
    sp_c = [sp for sp in OUT if cfg_of(sp) == c]; x = np.arange(len(sp_c))
    for j, k in enumerate(NAMES):
        ax[i].scatter(x + (j - 1.5) * 0.12, [trunc(k, sp) for sp in sp_c], s=18, color=cols[k], label=NAMES[k] if i == 0 else None)
    ax[i].set_yscale("log"); ax[i].set_xticks(x); ax[i].set_xticklabels([sp.split(":")[1] for sp in sp_c], fontsize=7); ax[i].set_title(f"Config {c} (out-of-pilot pairs)"); ax[i].set_xlabel("student seed")
ax[0].set_ylabel("steps to sustained 95% val acc (NC = 30,000)"); ax[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig("results/ladder/ladder.png", dpi=110)
print("\n".join(L))
