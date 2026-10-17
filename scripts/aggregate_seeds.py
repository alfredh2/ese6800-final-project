"""Aggregate paired seed runs -> results/seeds/summary.{csv,json,md} and aggregate curves."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.analysis.plots import load_rows

ROOT = "results/seeds"
TARGET, SUSTAIN = 0.95, 5
teacher = json.load(open("results/teacher/summary.json"))["final"]
T_TRAIN = teacher["train_flops"]; T_TRAIN_S = teacher["elapsed_s"]


def at_conv(rows, step):
    r = next(r for r in rows if r["step"] == step)
    return r["elapsed_s"], r["train_flops"]


recs = []
for d in sorted(glob.glob(f"{ROOT}/seed_*"), key=lambda p: int(p.split("_")[-1])):
    seed = int(d.split("_")[-1]); rec = {"seed": seed}
    for c in ("supervised", "kd"):
        s = json.load(open(f"{d}/{c}/summary.json")); rows = load_rows(f"{d}/{c}")
        st = s["first_sustained_step"]
        rec[f"{c}_step"] = st
        rec[f"{c}_final_val_acc"] = s["final"]["val_acc"]
        rec[f"{c}_test_acc"] = s.get("test_acc")
        if st is not None:
            rec[f"{c}_time_s"], rec[f"{c}_flops"] = at_conv(rows, st)
        else:
            rec[f"{c}_time_s"] = rec[f"{c}_flops"] = None
        if c == "kd":
            rec["cache_flops"] = s["cost"]["teacher_inference_flops"]
    recs.append(rec)

bad = [(r["seed"], c) for r in recs for c in ("supervised", "kd") if r[f"{c}_step"] is None]
ok = [r for r in recs if r["supervised_step"] is not None and r["kd_step"] is not None]
n = len(ok)


def ci_t(x, conf=0.95):
    x = np.asarray(x, float); m = x.mean(); se = x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf((1 + conf) / 2, len(x) - 1) * se
    return m - h, m + h


def boot_ci(x, f=np.mean, B=20000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    v = f(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    return tuple(np.percentile(v, [2.5, 97.5]))


lines = ["# Phase 1 paired seed summary", "",
         f"Pairs: {len(recs)} run, {n} with both conditions converged. Non-converged: {bad if bad else 'none'}.", "",
         "## Per-seed", "",
         "| seed | sup step | KD step | sup val acc | KD val acc | sup time (s) | KD time (s) | sup FLOPs | KD FLOPs | step rel. improv. |",
         "|---|---|---|---|---|---|---|---|---|---|"]
f = lambda v, fmt: "NOT CONVERGED" if v is None else format(v, fmt)
for r in recs:
    ri = (1 - r["kd_step"] / r["supervised_step"]) if r["kd_step"] and r["supervised_step"] else None
    lines.append(f"| {r['seed']} | {f(r['supervised_step'],'d')} | {f(r['kd_step'],'d')} | {r['supervised_final_val_acc']:.4f} | "
                 f"{r['kd_final_val_acc']:.4f} | {f(r['supervised_time_s'],'.1f')} | {f(r['kd_time_s'],'.1f')} | "
                 f"{f(r['supervised_flops'],'.3e')} | {f(r['kd_flops'],'.3e')} | {f(ri,'.1%')} |")

summary = {"n_pairs": len(recs), "n_converged_pairs": n, "nonconverged": bad}
lines += ["", "## Aggregate (converged pairs only)", "",
          "| metric | condition | mean | median | std | 95% t-CI of mean |", "|---|---|---|---|---|---|"]
for key, label in (("step", "steps to sustained 95% val"), ("time_s", "train time to conv (s)"), ("flops", "student FLOPs to conv")):
    for c in ("supervised", "kd"):
        x = np.array([r[f"{c}_{key}"] for r in ok], float); lo, hi = ci_t(x)
        fm = ".3e" if key == "flops" else ".1f"
        lines.append(f"| {label} | {c} | {x.mean():{fm}} | {np.median(x):{fm}} | {x.std(ddof=1):{fm}} | [{lo:{fm}}, {hi:{fm}}] |")
        summary[f"{c}_{key}"] = dict(mean=x.mean(), median=float(np.median(x)), std=x.std(ddof=1), ci=[lo, hi])

lines += ["", "## Paired comparison (supervised vs KD)", ""]
sup = np.array([r["supervised_step"] for r in ok], float); kd = np.array([r["kd_step"] for r in ok], float)
diff = sup - kd; rel = 1 - kd / sup
t, pt = stats.ttest_rel(sup, kd); w = stats.wilcoxon(sup, kd)
lines += [f"- Steps saved (sup − KD): mean {diff.mean():.0f}, median {np.median(diff):.0f}, std {diff.std(ddof=1):.0f}, "
          f"95% t-CI [{ci_t(diff)[0]:.0f}, {ci_t(diff)[1]:.0f}]",
          f"- Per-pair relative improvement 1 − KD/sup: mean {rel.mean():.1%}, median {np.median(rel):.1%}, std {rel.std(ddof=1):.1%}, "
          f"95% t-CI [{ci_t(rel)[0]:.1%}, {ci_t(rel)[1]:.1%}], bootstrap CI [{boot_ci(rel)[0]:.1%}, {boot_ci(rel)[1]:.1%}]",
          f"- Ratio of means (1 − mean KD / mean sup): {1 - kd.mean() / sup.mean():.1%}",
          f"- KD faster in {int((diff > 0).sum())}/{n} pairs; paired t-test p={pt:.4f}; Wilcoxon signed-rank p={w.pvalue:.4f}",
          f"- log-ratio (geometric) speedup sup/KD: {np.exp(np.mean(np.log(sup / kd))):.2f}x"]
summary["paired_steps"] = dict(mean_diff=diff.mean(), rel_mean=rel.mean(), rel_median=float(np.median(rel)), rel_std=rel.std(ddof=1),
                              rel_t_ci=list(ci_t(rel)), rel_boot_ci=list(boot_ci(rel)), t_p=pt, wilcoxon_p=w.pvalue,
                              kd_faster=int((diff > 0).sum()))

# Censored analysis: a run that never reached the target is right-censored at the budget (>= 30000), so dropping
# those pairs biases against KD. Use the budget as a LOWER bound on that run's convergence step.
BUDGET = 30000
all_ok = [r for r in recs if r["kd_step"] is not None]  # KD converged in every pair
sup_c = np.array([r["supervised_step"] if r["supervised_step"] is not None else BUDGET for r in all_ok], float)
kd_c = np.array([r["kd_step"] for r in all_ok], float)
cens = np.array([r["supervised_step"] is None for r in all_ok])
rel_c = 1 - kd_c / sup_c; d_c = sup_c - kd_c
sg = stats.binomtest(int((d_c > 0).sum()), len(d_c), 0.5)
lines += ["", "## Censored analysis (all %d pairs; non-converged supervised runs set to the %d-step budget = lower bound)" % (len(all_ok), BUDGET), "",
          f"- Supervised non-converged: {int(cens.sum())}/{len(all_ok)}; KD non-converged: {len(recs) - len(all_ok)}/{len(recs)}",
          f"- Steps saved (lower bound): mean {d_c.mean():.0f}, median {np.median(d_c):.0f}, 95% t-CI [{ci_t(d_c)[0]:.0f}, {ci_t(d_c)[1]:.0f}]",
          f"- Relative improvement (lower bound): mean {rel_c.mean():.1%}, median {np.median(rel_c):.1%}, std {rel_c.std(ddof=1):.1%}, "
          f"95% t-CI [{ci_t(rel_c)[0]:.1%}, {ci_t(rel_c)[1]:.1%}], bootstrap CI [{boot_ci(rel_c)[0]:.1%}, {boot_ci(rel_c)[1]:.1%}]",
          f"- Ratio of means: {1 - kd_c.mean() / sup_c.mean():.1%}; KD faster in {int((d_c > 0).sum())}/{len(d_c)} pairs; "
          f"sign test p={sg.pvalue:.4f}; Wilcoxon p={stats.wilcoxon(sup_c, kd_c).pvalue:.4f}; paired t p={stats.ttest_rel(sup_c, kd_c).pvalue:.4f}",
          f"- Marginal student FLOPs saved (lower bound, ratio of means): {1 - kd_c.mean() / sup_c.mean():.1%} (FLOPs/step identical)"]
summary["censored"] = dict(n=len(all_ok), sup_censored=int(cens.sum()), rel_mean=rel_c.mean(), rel_median=float(np.median(rel_c)),
                           rel_t_ci=list(ci_t(rel_c)), rel_boot_ci=list(boot_ci(rel_c)), ratio_of_means=1 - kd_c.mean() / sup_c.mean(),
                           kd_faster=int((d_c > 0).sum()), sign_p=sg.pvalue)

# Compute accounting. Marginal = student optimization only; full adds cached-logit inference + teacher training (amortized: 1 teacher).
kdf = np.array([r["kd_flops"] for r in ok]); supf = np.array([r["supervised_flops"] for r in ok])
cache = np.array([r["cache_flops"] for r in ok])
full_one = kdf + cache + T_TRAIN
fr = 1 - kdf / supf; fr_full1 = 1 - full_one / supf
lines += ["", "## Compute accounting (FLOPs to sustained 95%)", "",
          f"- Marginal student-training FLOPs saved (1 − KD/sup), per pair: mean {fr.mean():.1%} "
          f"(95% t-CI [{ci_t(fr)[0]:.1%}, {ci_t(fr)[1]:.1%}]). Student FLOPs/step are identical, so this equals the step saving; "
          "FLOPs are analytic matmul counts and exclude KD-loss arithmetic.",
          f"- Teacher training (one-time): {T_TRAIN:.3e} FLOPs, {T_TRAIN_S:.1f} s. Teacher logit caching: {cache[0]:.3e} FLOPs.",
          f"- Fully accounted, teacher used for a single student (KD + cache + teacher training): mean {full_one.mean():.3e} vs supervised {supf.mean():.3e} "
          f"→ KD is {full_one.mean() / supf.mean():.1f}x MORE expensive (relative change {fr_full1.mean():.0%}).",
          f"- Break-even: teacher training amortizes only over ≥ {T_TRAIN / (supf - kdf - cache).mean():.0f} students at the mean per-student saving."]
summary["compute"] = dict(marginal_flop_saving_mean=fr.mean(), teacher_train_flops=T_TRAIN, cache_flops=float(cache[0]),
                          fully_accounted_ratio_single_student=float(full_one.mean() / supf.mean()),
                          breakeven_students=float(T_TRAIN / (supf - kdf - cache).mean()))
tk = np.array([r["kd_time_s"] for r in ok]); ts = np.array([r["supervised_time_s"] for r in ok])
lines.append(f"- Wall-clock to convergence: KD saves {1 - tk.mean() / ts.mean():.1%} on average (KD loss adds per-step overhead).")

with open(f"{ROOT}/summary.md", "w") as fh: fh.write("\n".join(lines) + "\n")
json.dump({"summary": summary, "per_seed": recs}, open(f"{ROOT}/summary.json", "w"), indent=2, default=float)
import csv
with open(f"{ROOT}/summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)

# Aggregate curves
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
for c, col in (("supervised", "tab:blue"), ("kd", "tab:red")):
    runs = [load_rows(f"{ROOT}/seed_{r['seed']}/{c}") for r in recs]
    L = min(len(x) for x in runs)
    steps = np.array([r["step"] for r in runs[0][:L]])
    for ai, key in enumerate(("val_acc", "val_loss")):
        M = np.array([[r[key] for r in x[:L]] for x in runs])
        for m in M: ax[ai].plot(steps, m, color=col, alpha=0.18, lw=0.8)
        ax[ai].plot(steps, np.median(M, 0), color=col, lw=2, label=f"{c} median")
    fl = np.array([r["train_flops"] for r in runs[0][:L]])
    M = np.array([[r["val_acc"] for r in x[:L]] for x in runs])
    for m in M: ax[2].plot(fl, m, color=col, alpha=0.18, lw=0.8)
    ax[2].plot(fl, np.median(M, 0), color=col, lw=2, label=f"{c} median")
ax[0].set_ylabel("validation accuracy"); ax[1].set_ylabel("validation CE loss"); ax[1].set_yscale("log")
ax[2].set_ylabel("validation accuracy"); ax[2].set_xlabel("cumulative student training FLOPs (excl. teacher)")
for a in ax[:2]: a.set_xlabel("optimization step"); a.set_xscale("symlog", linthresh=100); a.set_xlim(left=0)
ax[2].set_xscale("symlog", linthresh=1e11); ax[2].set_xlim(left=0)
for a in ax: a.legend()
fig.suptitle(f"{len(recs)} paired seeds (thin = individual seeds)"); fig.tight_layout(); fig.savefig(f"{ROOT}/aggregate_curves.png", dpi=150)

fig, a = plt.subplots(figsize=(6, 4))
for r in ok: a.plot([0, 1], [r["supervised_step"], r["kd_step"]], "o-", color="gray", alpha=.6)
a.set_xticks([0, 1], ["supervised", "KD"]); a.set_ylabel("steps to sustained 95% val acc"); a.set_title("Paired convergence steps")
fig.tight_layout(); fig.savefig(f"{ROOT}/paired_steps.png", dpi=150)
print("\n".join(lines))
