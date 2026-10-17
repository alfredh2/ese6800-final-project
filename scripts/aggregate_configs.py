"""Phase 1 robustness: aggregate paired supervised/KD runs over 3 teacher/split configurations.
Outputs to results/phase1_robustness/. RMST through the 30,000-step cap; paired bootstrap CIs."""
import csv, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.analysis.plots import load_rows

CONFIGS = {"A": dict(teacher="results/teacher", seeds="results/seeds", split=0, tseed=0),
           "B": dict(teacher="results/config_B/teacher", seeds="results/config_B/seeds", split=1, tseed=1),
           "C": dict(teacher="results/config_C/teacher", seeds="results/config_C/seeds", split=2, tseed=2)}
CAP = 30000
OUT = "results/phase1_robustness"
os.makedirs(OUT, exist_ok=True)
B = 20000
rng = np.random.default_rng(0)

# ---------- load ----------
recs, teachers = [], {}
for cfgname, c in CONFIGS.items():
    ts = json.load(open(f"{c['teacher']}/summary.json"))
    trows = load_rows(c["teacher"])
    tconv = ts["first_sustained_step"]
    teachers[cfgname] = dict(conv_step=tconv, val_acc=ts["final"]["val_acc"], test_acc=ts["test_acc"],
                             train_flops=ts["final"]["train_flops"], train_s=ts["final"]["elapsed_s"],
                             flops_to_conv=next(r for r in trows if r["step"] == tconv)["train_flops"] if tconv else None,
                             s_to_conv=next(r for r in trows if r["step"] == tconv)["elapsed_s"] if tconv else None)
    for d in sorted(glob.glob(f"{c['seeds']}/seed_*"), key=lambda p: int(p.split("_")[-1])):
        seed = int(d.split("_")[-1]); rec = dict(config=cfgname, seed=seed)
        for cond in ("supervised", "kd"):
            s = json.load(open(f"{d}/{cond}/summary.json")); rows = load_rows(f"{d}/{cond}")
            st = s["first_sustained_step"]
            rec[f"{cond}_step"] = st
            rec[f"{cond}_trunc"] = st if st is not None else CAP
            row = next(r for r in rows if r["step"] == rec[f"{cond}_trunc"])
            rec[f"{cond}_time_s"] = row["elapsed_s"]  # training time at convergence, or at cap if censored
            rec[f"{cond}_flops"] = row["train_flops"]
            rec[f"{cond}_val_acc"] = s["final"]["val_acc"]
            rec[f"{cond}_test_acc"] = s["test_acc"]
            if cond == "kd":
                rec["cache_flops"] = s["cost"]["teacher_inference_flops"]
        recs.append(rec)
assert len(recs) == 30, len(recs)

# ---------- helpers ----------
def boot_stat(idx_fn, stat_fn, n_items):
    out = np.empty(B)
    for b in range(B):
        out[b] = stat_fn(idx_fn(n_items))
    return np.percentile(out, [2.5, 97.5])

def arr(rs, k): return np.array([r[k] for r in rs], float)

def paired_stats(rs):
    """RMST (mean truncated step), paired difference, relative reduction, with paired bootstrap CIs."""
    s, k = arr(rs, "supervised_trunc"), arr(rs, "kd_trunc"); n = len(rs)
    idx = rng.integers(0, n, (B, n))
    d = (s - k)[idx].mean(1); rel = 1 - k[idx].mean(1) / s[idx].mean(1)
    return dict(n=n, rmst_sup=s.mean(), rmst_kd=k.mean(), diff=(s - k).mean(), diff_ci=list(np.percentile(d, [2.5, 97.5])),
                rel=1 - k.mean() / s.mean(), rel_ci=list(np.percentile(rel, [2.5, 97.5])),
                median_diff=float(np.median(s - k)),
                sup_conv=int(sum(r["supervised_step"] is not None for r in rs)),
                kd_conv=int(sum(r["kd_step"] is not None for r in rs)),
                kd_earlier=int((k < s).sum()), kd_later=int((k > s).sum()), ties=int((k == s).sum()),
                both_censored=int(sum(r["supervised_step"] is None and r["kd_step"] is None for r in rs)))

def conv_summary(rs, cond):
    x = [r[f"{cond}_step"] for r in rs if r[f"{cond}_step"] is not None]
    return (float(np.mean(x)), float(np.median(x)), len(x)) if x else (None, None, 0)

by = {c: [r for r in recs if r["config"] == c] for c in CONFIGS}
stats_cfg = {c: paired_stats(by[c]) for c in CONFIGS}
stats_all = paired_stats(recs)

# Hierarchical bootstrap: resample configs (3 clusters), then pairs within each sampled config.
s_by = {c: arr(by[c], "supervised_trunc") for c in CONFIGS}; k_by = {c: arr(by[c], "kd_trunc") for c in CONFIGS}
h_diff = np.empty(B); h_rel = np.empty(B); names = list(CONFIGS)
for b in range(B):
    ss, kk = [], []
    for c in rng.choice(names, len(names)):
        i = rng.integers(0, len(s_by[c]), len(s_by[c])); ss.append(s_by[c][i]); kk.append(k_by[c][i])
    ss, kk = np.concatenate(ss), np.concatenate(kk)
    h_diff[b] = (ss - kk).mean(); h_rel[b] = 1 - kk.mean() / ss.mean()
hier = dict(diff_ci=list(np.percentile(h_diff, [2.5, 97.5])), rel_ci=list(np.percentile(h_rel, [2.5, 97.5])))

# ---------- all-pairs table ----------
fmt = lambda v, f: "NOT CONVERGED" if v is None else format(v, f)
tbl = ["| cfg | seed | sup step | KD step | sup val/test acc | KD val/test acc | sup time to conv (s) | KD time to conv (s) | sup FLOPs to conv | KD FLOPs to conv | KD earlier (truncated) |",
       "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in recs:
    both = r["supervised_step"] is None and r["kd_step"] is None
    verdict = "tie (both censored)" if both else ("yes" if r["kd_trunc"] < r["supervised_trunc"] else "no")
    tc = lambda c: (f"{r[c+'_time_s']:.1f}" if r[c + "_step"] is not None else f">{r[c+'_time_s']:.1f} (censored)")
    fc = lambda c: (f"{r[c+'_flops']:.3e}" if r[c + "_step"] is not None else f">{r[c+'_flops']:.3e} (censored)")
    tbl.append(f"| {r['config']} | {r['seed']} | {fmt(r['supervised_step'],'d')} | {fmt(r['kd_step'],'d')} | "
               f"{r['supervised_val_acc']:.3f}/{r['supervised_test_acc']:.3f} | {r['kd_val_acc']:.3f}/{r['kd_test_acc']:.3f} | "
               f"{tc('supervised')} | {tc('kd')} | {fc('supervised')} | {fc('kd')} | {verdict} |")
open(f"{OUT}/all_pairs.md", "w").write("\n".join(tbl) + "\n")
with open(f"{OUT}/all_pairs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)

# ---------- compute accounting & break-even ----------
def breakeven(teacher_cost, sup_cost, kd_cost, cache_cost=0.0):
    save = sup_cost - kd_cost - cache_cost
    formula = teacher_cost / save if save > 0 else None
    n = None
    if save > 0:  # brute-force verification of the closed form
        n = 1
        while teacher_cost + n * (kd_cost + cache_cost) >= n * sup_cost:
            n += 1
    return save, formula, n

comp = {}
for c in list(CONFIGS) + ["ALL"]:
    rs = recs if c == "ALL" else by[c]
    tk = list(CONFIGS) if c == "ALL" else [c]
    T_f = np.mean([teachers[t]["train_flops"] for t in tk]); T_f_conv = np.mean([teachers[t]["flops_to_conv"] for t in tk])
    T_s = np.mean([teachers[t]["train_s"] for t in tk])
    sf, kf = arr(rs, "supervised_flops").mean(), arr(rs, "kd_flops").mean()
    cf = arr(rs, "cache_flops").mean()
    st, kt = arr(rs, "supervised_time_s").mean(), arr(rs, "kd_time_s").mean()
    d = dict(sup_flops_rmst=sf, kd_flops_rmst=kf, cache_flops=cf, teacher_train_flops=T_f, teacher_flops_to_conv=T_f_conv,
             sup_time_rmst=st, kd_time_rmst=kt, teacher_train_s=T_s,
             marginal_flop_saving_frac=1 - kf / sf, marginal_time_saving_frac=1 - kt / st,
             full_single_student_ratio=(T_f + cf + kf) / sf)
    for tag, T in (("full_budget", T_f), ("to_conv", T_f_conv)):
        sv, fo, bf = breakeven(T, sf, kf, cf)
        d[f"breakeven_flops_{tag}"] = dict(saving_per_student=sv, formula=fo, verified_integer=bf)
    sv, fo, bf = breakeven(T_s, st, kt)
    d["breakeven_time_full_budget"] = dict(saving_per_student_s=sv, formula=fo, verified_integer=bf)
    comp[c] = d

# ---------- summary markdown ----------
L = ["# Phase 1 robustness summary (3 teacher/split configurations x 10 paired students)", "",
     "Config = (teacher init seed, split seed): A=(0,0) [original], B=(1,1), C=(2,2). Teacher init and split vary together; "
     "their effects are confounded. n=3 independent teacher/split configurations, so cross-configuration generalization is weakly identified.", "",
     "## Teachers", "", "| cfg | converged step (sustained 95% val) | final val acc | test acc | train FLOPs (30k steps) | train time (s) |", "|---|---|---|---|---|---|"]
for c, t in teachers.items():
    L.append(f"| {c} | {fmt(t['conv_step'],'d')} | {t['val_acc']:.4f} | {t['test_acc']:.4f} | {t['train_flops']:.3e} | {t['train_s']:.1f} |")
L += ["", "## Convergence reliability and speed (steps to sustained 95% val acc; cap 30,000)", "",
      "| cfg | sup converged | KD converged | KD earlier / later / tie | sup mean/median step (converged only) | KD mean/median step (converged only) | RMST sup | RMST KD | RMST diff (sup-KD) [95% paired bootstrap CI] | rel. reduction [95% CI] |",
      "|---|---|---|---|---|---|---|---|---|---|"]
def row(name, rs, st):
    sm, smed, sn = conv_summary(rs, "supervised"); km, kmed, kn = conv_summary(rs, "kd")
    f = lambda m, md: "n/a" if m is None else f"{m:.0f} / {md:.0f}"
    return (f"| {name} | {st['sup_conv']}/{st['n']} | {st['kd_conv']}/{st['n']} | {st['kd_earlier']} / {st['kd_later']} / {st['ties']} | "
            f"{f(sm, smed)} | {f(km, kmed)} | {st['rmst_sup']:.0f} | {st['rmst_kd']:.0f} | {st['diff']:.0f} [{st['diff_ci'][0]:.0f}, {st['diff_ci'][1]:.0f}] | "
            f"{st['rel']:.1%} [{st['rel_ci'][0]:.1%}, {st['rel_ci'][1]:.1%}] |")
for c in CONFIGS: L.append(row(c, by[c], stats_cfg[c]))
L.append(row("ALL 30 (pair-level bootstrap)", recs, stats_all))
L += ["", f"Hierarchical bootstrap over ALL (resample the 3 configs, then pairs): RMST diff 95% CI [{hier['diff_ci'][0]:.0f}, {hier['diff_ci'][1]:.0f}], "
      f"relative reduction 95% CI [{hier['rel_ci'][0]:.1%}, {hier['rel_ci'][1]:.1%}]. "
      "With only 3 clusters this is coarse and mainly shows the intervals are wide once configuration-level variability is respected.",
      "", "Mean/median step columns exclude non-converged runs and are therefore biased low (more so for supervised, which censors more); "
      "RMST (mean of min(step, 30,000)) treats non-converged runs as lasting at least the cap, so RMST differences are lower bounds on the true advantage "
      "when KD is better and the censoring is on the supervised side.", "",
      "## Non-converged runs", ""]
nc = [(r["config"], r["seed"], c) for r in recs for c in ("supervised", "kd") if r[f"{c}_step"] is None]
L.append(", ".join(f"{a}/{b}/{c}" for a, b, c in nc) if nc else "none")
L += ["", "## Compute accounting (analytic matmul FLOPs and measured training wall-clock; restricted at the 30k cap)", "",
      "Student FLOPs/step are identical across conditions; KD adds loss arithmetic that is not in the FLOP count but is in wall-clock. "
      "Non-converged runs are charged the full 30k steps, so savings are lower bounds.", "",
      "| scope | sup FLOPs RMST | KD FLOPs RMST | marginal FLOP saving | marginal wall-clock saving | teacher train FLOPs (30k) | teacher FLOPs to its own conv | cache FLOPs | single-student fully-accounted cost ratio (KD+cache+teacher)/sup | break-even students, teacher 30k (formula / verified) | break-even, teacher stopped at conv | break-even by wall-clock |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
be = lambda b: "never" if b["formula"] is None else f"{b['formula']:.1f} / {b['verified_integer']}"
for c, d in comp.items():
    L.append(f"| {c} | {d['sup_flops_rmst']:.3e} | {d['kd_flops_rmst']:.3e} | {d['marginal_flop_saving_frac']:.1%} | {d['marginal_time_saving_frac']:.1%} | "
             f"{d['teacher_train_flops']:.3e} | {d['teacher_flops_to_conv']:.3e} | {d['cache_flops']:.2e} | {d['full_single_student_ratio']:.1f}x | "
             f"{be(d['breakeven_flops_full_budget'])} | {be(d['breakeven_flops_to_conv'])} | {be(d['breakeven_time_full_budget'])} |")
L += ["", "Break-even = smallest N such that teacher cost + N*(KD student + cache) < N*(supervised student); the verified integer is found by brute-force "
      "search and equals ceil(formula) (the inequality is strict). One teacher is assumed shared by all N students on the same split."]
open(f"{OUT}/summary.md", "w").write("\n".join(L) + "\n")
json.dump(dict(teachers=teachers, per_config=stats_cfg, all=stats_all, hierarchical=hier, compute=comp, nonconverged=nc),
          open(f"{OUT}/summary.json", "w"), indent=2, default=float)

# ---------- plots ----------
col = {"supervised": "tab:blue", "kd": "tab:red"}
fig, ax = plt.subplots(2, 3, figsize=(17, 8), sharey="row")
for j, (cfgname, c) in enumerate(CONFIGS.items()):
    for cond in ("supervised", "kd"):
        runs = [load_rows(f"{c['seeds']}/seed_{r['seed']}/{cond}") for r in by[cfgname]]
        L_ = min(len(x) for x in runs)
        steps = np.array([r["step"] for r in runs[0][:L_]]); fl = np.array([r["train_flops"] for r in runs[0][:L_]])
        M = np.array([[r["val_acc"] for r in x[:L_]] for x in runs])
        for m in M:
            ax[0, j].plot(steps, m, color=col[cond], alpha=.15, lw=.8); ax[1, j].plot(fl, m, color=col[cond], alpha=.15, lw=.8)
        ax[0, j].plot(steps, np.median(M, 0), color=col[cond], lw=2, label=f"{cond} median")
        ax[1, j].plot(fl, np.median(M, 0), color=col[cond], lw=2, label=f"{cond} median")
    ax[0, j].set_title(f"Config {cfgname} (teacher {CONFIGS[cfgname]['tseed']}, split {CONFIGS[cfgname]['split']})")
    ax[0, j].set_xlabel("optimization step"); ax[0, j].set_xscale("symlog", linthresh=100); ax[0, j].set_xlim(left=0)
    ax[1, j].set_xlabel("cumulative student training FLOPs (excl. teacher)"); ax[1, j].set_xscale("symlog", linthresh=1e11); ax[1, j].set_xlim(left=0)
    ax[0, j].legend(loc="upper left")
ax[0, 0].set_ylabel("validation accuracy"); ax[1, 0].set_ylabel("validation accuracy")
fig.suptitle("Validation accuracy: 10 paired seeds per configuration (thin = single seeds)"); fig.tight_layout()
fig.savefig(f"{OUT}/aggregate_curves_by_config.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
labels = list(CONFIGS) + ["ALL"]; sts = [stats_cfg[c] for c in CONFIGS] + [stats_all]
x = np.arange(len(labels))
ax[0].bar(x - .2, [s["rmst_sup"] for s in sts], .4, color=col["supervised"], label="supervised")
ax[0].bar(x + .2, [s["rmst_kd"] for s in sts], .4, color=col["kd"], label="KD")
ax[0].set_xticks(x, labels); ax[0].set_ylabel("RMST to sustained 95% (steps, cap 30k)"); ax[0].legend(); ax[0].set_title("Restricted mean time")
ax[1].errorbar(x, [s["diff"] for s in sts], yerr=[[s["diff"] - s["diff_ci"][0] for s in sts], [s["diff_ci"][1] - s["diff"] for s in sts]],
               fmt="o", capsize=4, color="k"); ax[1].axhline(0, color="gray", ls="--")
ax[1].set_xticks(x, labels); ax[1].set_ylabel("RMST(sup) - RMST(KD) [steps], 95% paired bootstrap CI"); ax[1].set_title("KD speedup (lower bound)")
w = .2
ax[2].bar(x - w, [s["sup_conv"] / s["n"] for s in sts], w, color=col["supervised"], label="supervised converged")
ax[2].bar(x, [s["kd_conv"] / s["n"] for s in sts], w, color=col["kd"], label="KD converged")
ax[2].bar(x + w, [s["kd_earlier"] / s["n"] for s in sts], w, color="gray", label="KD earlier (truncated)")
ax[2].set_xticks(x, labels); ax[2].set_ylim(0, 1.4); ax[2].set_ylabel("fraction of pairs"); ax[2].legend(loc="upper center", fontsize=8, ncol=1); ax[2].set_title("Reliability")
fig.tight_layout(); fig.savefig(f"{OUT}/config_comparison.png", dpi=140); plt.close(fig)

fig, a = plt.subplots(figsize=(7, 4.5))
for r in recs:
    cc = {"A": "tab:blue", "B": "tab:orange", "C": "tab:green"}[r["config"]]
    a.plot([0, 1], [r["supervised_trunc"], r["kd_trunc"]], color=cc, marker="o", alpha=.6, ls="--" if r["supervised_step"] is None else "-")
a.set_xticks([0, 1], ["supervised", "KD"]); a.set_ylabel("steps to sustained 95% (capped at 30k)")
a.set_title("All 30 pairs (A blue, B orange, C green; dashed = supervised censored)")
fig.tight_layout(); fig.savefig(f"{OUT}/paired_steps_all.png", dpi=140)
print("\n".join(L))
