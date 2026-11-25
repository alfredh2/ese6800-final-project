"""Diagnostic steps 3-4: does circuit importance predict student per-example outcomes beyond simple baselines?

PRE-SPECIFIED (written before any importance-vs-outcome statistic was computed; see docs/phase3d/feasibility_report.md):
  Importance variants (teacher + labels only): logit_raw, logit_res, emb_raw, emb_res (margin drop under the grid logit
    projection / the embedding ablation; *_res subtract the per-label-class mean over the whole grid).
  Targets per student (60 Phase 1 students, test rows never loaded):
    A  train-row memorization difficulty: mean per-example CE over checkpoints up to the student's own first
       checkpoint with train acc >= 0.99 (5-fold CV within TRAIN rows; used only to DESIGN/choose the variant)
    B  val-row generalization order: log10 first sustained-correct step of each validation row (students whose
       validation rows are >20% censored are skipped); 5-fold CV within validation rows (used for EVALUATION)
  Models (ridge on rank features + in-fold class target encoding, 5-fold out-of-fold Spearman):
    M0 class + teacher confidence (rank margin, rank entropy at T=1)
    M1 M0 + importance variant           M2 M0 + student difficulty (A: CE at first ckpt with train acc >= .5;
                                           B: val CE at first ckpt with val acc >= .10; B baseline uses val rows, optimistic)
    M3 M2 + importance variant           MI class + importance only (what is available before student training)
  Gain = Spearman(M1) - Spearman(M0), (M3) - (M2). Null: importance shuffled within label class, 30 permutations.
  Variant chosen on target A (largest mean M1 gain over students); then reported on B. All variants are reported.
  'Predictive' requires: median gain >= 0.05 and a bootstrap CI (students resampled within config) excluding 0.
Usage: python scripts/analyze_importance_predictive.py"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import stats
from src.analysis.importance import auc_loss, first_sustained_correct
from src.analysis.importance_eval import cv_spearman, rank_norm, residualize_by_class

P, NPERM = 113, 30
VARIANTS = ["logit_raw", "logit_res", "emb_raw", "emb_res"]
rng = np.random.default_rng(0)
T = {c: dict(np.load(f"results/phase3d/importance_{c}.npz")) for c in "ABC"}
cls_grid = {c: T[c]["labels"] for c in "ABC"}
for c in "ABC":
    T[c]["logit_raw"] = T[c]["logit_margin_drop"]; T[c]["emb_raw"] = T[c]["emb_margin_drop"]
    T[c]["logit_res"] = residualize_by_class(T[c]["logit_raw"], cls_grid[c], P)
    T[c]["emb_res"] = residualize_by_class(T[c]["emb_raw"], cls_grid[c], P)


def eval_models(rows, cls, base_extra, y, imp):
    """rows: grid indices; returns dict of out-of-fold Spearman for each model; imp: dict variant -> rank feature."""
    conf = np.column_stack([rank_norm(T_cur["t_margin"][rows]), rank_norm(T_cur["t_entropy"][rows])])
    res = {"M0": cv_spearman(conf, y, cls, P), "M2": cv_spearman(np.column_stack([conf, base_extra]), y, cls, P)}
    for v, f in imp.items():
        res[f"M1_{v}"] = cv_spearman(np.column_stack([conf, f]), y, cls, P)
        res[f"M3_{v}"] = cv_spearman(np.column_stack([conf, base_extra, f]), y, cls, P)
        res[f"MI_{v}"] = cv_spearman(f[:, None], y, cls, P)
        res[f"marg_{v}"] = float(stats.spearmanr(f, y)[0])
    return res


def permuted(f, cls):
    g = f.copy()
    for c in np.unique(cls):
        sel = np.where(cls == c)[0]; g[sel] = f[rng.permutation(sel)]
    return g


rows_out = []
for cfgc in "ABC":
    T_cur = T[cfgc]
    for seed in range(100, 110):
        for cond in ("supervised", "kd"):
            d = np.load(f"results/phase3d/traj/{cfgc}_{seed}_{cond}.npz")
            steps, ce, ok, rows, nt = d["steps"], d["ce"].astype(float), d["ok"], d["rows"], int(d["n_train"])
            tr_rows, va_rows = rows[:nt], rows[nt:]
            acc = ok[:, :nt].mean(1); vacc = ok[:, nt:].mean(1)
            rec = dict(config=cfgc, seed=seed, cond=cond)
            # ---- target A (train rows)
            i99 = int(np.argmax(acc >= .99)) if (acc >= .99).any() else len(steps) - 1
            yA = auc_loss(ce[:, :nt], steps, steps[i99])
            i50 = int(np.argmax(acc >= .5))
            dA = rank_norm(ce[i50, :nt])
            impA = {v: rank_norm(T_cur[v][tr_rows]) for v in VARIANTS}
            rec["A"] = eval_models(tr_rows, cls_grid[cfgc][tr_rows], dA[:, None], yA, impA)
            nullA = {v: [] for v in VARIANTS}
            for _ in range(NPERM):
                for v in VARIANTS:
                    f = permuted(impA[v], cls_grid[cfgc][tr_rows])
                    conf = np.column_stack([rank_norm(T_cur["t_margin"][tr_rows]), rank_norm(T_cur["t_entropy"][tr_rows]), f])
                    nullA[v].append(cv_spearman(conf, yA, cls_grid[cfgc][tr_rows], P) - rec["A"]["M0"])
            rec["A_null_gain"] = {v: [float(np.mean(x)), float(np.std(x))] for v, x in nullA.items()}
            # ---- target B (val rows)
            ls = first_sustained_correct(ok[:, nt:], steps)
            cens = float(np.isnan(ls).mean()); rec["B_censored"] = cens
            if cens <= 0.2:
                keep = ~np.isnan(ls)
                yB = np.log10(ls[keep] + 1.0)
                iv = int(np.argmax(vacc >= .10)) if (vacc >= .10).any() else len(steps) - 1
                dB = rank_norm(ce[iv, nt:][keep])
                vr = va_rows[keep]
                impB = {v: rank_norm(T_cur[v][vr]) for v in VARIANTS}
                rec["B"] = eval_models(vr, cls_grid[cfgc][vr], dB[:, None], yB, impB)
                rec["B_n"] = int(keep.sum()); rec["B_spread_log10"] = float(yB.std())
            rows_out.append(rec)
os.makedirs("results/phase3d", exist_ok=True)
json.dump(rows_out, open("results/phase3d/predictive_per_student.json", "w"), indent=1)


def boot_ci(vals, cfgs, n=2000):
    vals, cfgs = np.asarray(vals), np.asarray(cfgs); b = []
    idx = {c: np.where(cfgs == c)[0] for c in set(cfgs)}
    for _ in range(n):
        b.append(np.mean(np.concatenate([vals[rng.choice(i, len(i))] for i in idx.values()])))
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


agg = {}
for tgt in ("A", "B"):
    for cond in ("supervised", "kd", "all"):
        sel = [r for r in rows_out if tgt in r and (cond == "all" or r["cond"] == cond)]
        if not sel:
            continue
        a = dict(n_students=len(sel), M0=float(np.mean([r[tgt]["M0"] for r in sel])), M2=float(np.mean([r[tgt]["M2"] for r in sel])))
        for v in VARIANTS:
            g1 = [r[tgt][f"M1_{v}"] - r[tgt]["M0"] for r in sel]
            g3 = [r[tgt][f"M3_{v}"] - r[tgt]["M2"] for r in sel]
            cf = [r["config"] for r in sel]
            a[v] = dict(gain_M1_mean=float(np.mean(g1)), gain_M1_median=float(np.median(g1)), gain_M1_ci=boot_ci(g1, cf),
                        gain_M3_mean=float(np.mean(g3)), gain_M3_median=float(np.median(g3)), gain_M3_ci=boot_ci(g3, cf),
                        MI_mean=float(np.mean([r[tgt][f"MI_{v}"] for r in sel])), marginal_spearman_mean=float(np.mean([r[tgt][f"marg_{v}"] for r in sel])),
                        frac_students_M1_gain_pos=float(np.mean(np.array(g1) > 0)),
                        null_gain_mean=float(np.mean([r["A_null_gain"][v][0] for r in sel])) if tgt == "A" else None)
        agg[f"{tgt}/{cond}"] = a
best = max(VARIANTS, key=lambda v: agg["A/all"][v]["gain_M1_mean"])
agg["chosen_variant_from_A"] = best
json.dump(agg, open("results/phase3d/predictive_summary.json", "w"), indent=1)
print("chosen on A:", best)
for k, a in agg.items():
    if k == "chosen_variant_from_A": continue
    print(k, "n", a["n_students"], "M0 %.3f M2 %.3f" % (a["M0"], a["M2"]))
    for v in VARIANTS:
        x = a[v]
        print(f"   {v:10s} M1 gain {x['gain_M1_mean']:+.3f} med {x['gain_M1_median']:+.3f} CI [{x['gain_M1_ci'][0]:+.3f},{x['gain_M1_ci'][1]:+.3f}]"
              f" | M3 gain {x['gain_M3_mean']:+.3f} CI [{x['gain_M3_ci'][0]:+.3f},{x['gain_M3_ci'][1]:+.3f}] | MI {x['MI_mean']:+.3f} marg {x['marginal_spearman_mean']:+.3f} null {x['null_gain_mean']}")
