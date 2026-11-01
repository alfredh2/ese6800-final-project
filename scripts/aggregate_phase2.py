"""Phase 2 aggregate analysis over all 30 paired students (frozen protocol phase2-v1).
Reads results/analysis/all_pairs/*, writes results/analysis/aggregate/{master_table.csv,aggregate_summary.md,*.json,*.png}."""
import csv, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.analysis.aggregate import CAP, crosstab, overlap_stats, paired_diffs, spearman, summarize_groups
from src.analysis.protocol import protocol_hash

ROOT, OUT = "results/analysis/all_pairs", "results/analysis/aggregate"
os.makedirs(OUT, exist_ok=True)
CFGS = ["A", "B", "C"]
CONDS = ["supervised", "kd"]
COL = {"supervised": "tab:blue", "kd": "tab:red"}
CCOL = {"A": "tab:blue", "B": "tab:orange", "C": "tab:green"}
B_BOOT = 20000

# ------------------------------------------------------------------ load
raw, teacher_sets = {}, {}
for d in sorted(glob.glob(f"{ROOT}/*_*")):
    cfg, seed = os.path.basename(d).split("_"); seed = int(seed)
    sm = json.load(open(f"{d}/summary.json"))
    assert sm["protocol_hash"] == protocol_hash(), "analysis was produced under a different protocol"
    teacher_sets[cfg] = sm["teacher_key_freqs"]
    raw[(cfg, seed)] = dict(summary=sm, **{c: json.load(open(f"{d}/{c}.json")) for c in CONDS})
assert len(raw) == 30, len(raw)
PAIRS = sorted(raw)


def traj(r, which, key):
    return np.array([x[which][key] for x in r["rows"]], float)


def steps_of(r):
    return np.array([x["step"] for x in r["rows"]])


def student(cfg, seed, cond):
    r, sm = raw[(cfg, seed)][cond], raw[(cfg, seed)]["summary"]
    info = sm[cond]
    own, tset = info["own_key_freqs"], sm["teacher_key_freqs"]
    last, tl = r["rows"][-1]["own"], r["rows"][-1]["teacher"]
    ov = overlap_stats(own, tset)
    cross = [overlap_stats(own, teacher_sets[o])["recall"] for o in CFGS if o != cfg]
    st = steps_of(r); e = traj(r, "own", "key_logit_energy_frac")
    e25 = e[int(np.argmin(np.abs(st - 25000)))]
    rec = dict(config=cfg, seed=seed, cond=cond, converged=info["converged"], generalize=info["generalize_step"], status=info["status_own"],
               n_key=info["n_own_key"], own_freqs=own, teacher_freqs=tset, jaccard=info["jaccard_own_vs_teacher"],
               spec_frac=info["frac_neurons_specialized_final"], final_val_acc=info["final_val_acc"],
               final_restricted_val_acc=last["restricted_val_acc"], key_energy=last["key_logit_energy_frac"], key_energy_slope5k=float(e[-1] - e25),
               eff_n=last["emb_eff_n"], emb_top5=last["emb_top5"], W_E_sq=last["sum_sq_by_param"]["W_E"], sum_sq=last["sum_sq_weights"],
               teacher_key_energy=tl["key_logit_energy_frac"], cross_recall=float(np.mean(cross)),
               recall_minus_cross=ov["recall"] - float(np.mean(cross)), **{k: ov[k] for k in ("overlap", "recall", "precision", "excess_recall", "excess_precision")})
    for k, v in info["milestones_own"].items():
        rec[f"ms_{k}"] = v
    for k, v in info["milestones_teacher_ref"].items():
        rec[f"tms_{k}"] = v
    for setname, tag in (("own", "own"), ("teacher", "teach")):
        rep = r["ablation"][setname]; em, lg = rep["embed"], rep["logit"]
        rnd = em["random_nonkey"]
        rec[f"{tag}_embed_key_acc"] = em["key_all"]["val_acc"]
        rec[f"{tag}_embed_rand_acc"] = None if rnd is None else rnd["val_acc"]["mean"]
        rec[f"{tag}_embed_drop_specific"] = None if rnd is None else rnd["val_acc"]["mean"] - em["key_all"]["val_acc"]
        rec[f"{tag}_logit_key_acc"] = lg["key_all"]["val_acc"]
        rec[f"{tag}_keep_only_acc"] = em["keep_only_key_plus_dc"]["val_acc"]
        rec[f"{tag}_control_size"] = em["control_size"]
        rec[f"{tag}_match_ratio"] = None if em["energy_matched_nonkey"] is None else em["energy_matched_nonkey"]["mean_energy_ratio_to_key"]
    for k_ in ("eff_n_at_gen", "W_E_sq_at_gen", "sum_sq_at_gen", "key_energy_at_gen", "spec_at_gen"):
        rec[k_] = None
    if rec["generalize"] is not None:
        row_ = next(x for x in r["rows"] if x["step"] == rec["generalize"])["own"]
        rec.update(eff_n_at_gen=row_["emb_eff_n"], W_E_sq_at_gen=row_["sum_sq_by_param"]["W_E"], sum_sq_at_gen=row_["sum_sq_weights"],
                   key_energy_at_gen=row_["key_logit_energy_frac"], spec_at_gen=row_["frac_neurons_specialized"])
    rec["lag_dom_gen"] = None if rec["generalize"] is None or rec["ms_dominate"] is None else rec["generalize"] - rec["ms_dominate"]
    rec["lag_det_gen"] = None if rec["generalize"] is None or rec["ms_detect"] is None else rec["generalize"] - rec["ms_detect"]
    rec["lag_dep_gen"] = None if rec["generalize"] is None or rec["ms_dependence"] is None else rec["generalize"] - rec["ms_dependence"]
    return rec


S = {(c, s, k): student(c, s, k) for (c, s) in PAIRS for k in CONDS}
with open(f"{OUT}/master_table.csv", "w", newline="") as fh:
    rows = [S[(c, s, k)] for (c, s) in PAIRS for k in CONDS]
    keys = list(rows[0].keys())
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
    for r in rows:
        w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})

fm = lambda v, f=".3g": "-" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, f)
L = [f"# Phase 2 aggregate analysis (30 paired students; protocol {protocol_hash()}, pilot-informed thresholds, frozen)", "",
     "Pairs are grouped by teacher/split configuration (A, B, C: 10 pairs each). **Own** = the student's own candidate key frequencies (from its final checkpoint); **teacher-ref** = the configuration teacher's key frequencies. "
     "Differences are KD − supervised unless marked (sup − KD for milestone steps, positive = KD earlier). CIs: *pair* = pair-level bootstrap, *hier* = two-stage bootstrap (resample configs then pairs; only 3 configs, so coarse). Descriptive; no population-level significance claims.", ""]

# ------------------------------------------------------------------ master table (markdown, compact)
L += ["## Master table: all 30 pairs", "",
      "| cfg | seed | sup gen | KD gen | sup status (n) | KD status (n) | sup recall / KD recall | sup eff-n / KD eff-n | sup W_E²/ KD W_E² | sup dominate / KD dominate | sup detect / KD detect | sup own-key energy / KD | teacher-set emb. drop (specific) sup / KD |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for (c, s) in PAIRS:
    a, b = S[(c, s, "supervised")], S[(c, s, "kd")]
    L.append(f"| {c} | {s} | {fm(a['generalize'], 'd')} | {fm(b['generalize'], 'd')} | {a['status']} ({a['n_key']}) | {b['status']} ({b['n_key']}) | "
             f"{a['recall']:.2f} / {b['recall']:.2f} | {a['eff_n']:.1f} / {b['eff_n']:.1f} | {a['W_E_sq']:.0f} / {b['W_E_sq']:.0f} | "
             f"{fm(a['ms_dominate'], 'd')} / {fm(b['ms_dominate'], 'd')} | {fm(a['ms_detect'], 'd')} / {fm(b['ms_detect'], 'd')} | "
             f"{a['key_energy']:.2f} / {b['key_energy']:.2f} | {fm(a['teach_embed_drop_specific'], '.2f')} / {fm(b['teach_embed_drop_specific'], '.2f')} |")
L += ["", "`-` = never reached / undefined (no fabricated values). Full table with all columns: `master_table.csv`.", ""]


# ------------------------------------------------------------------ helpers for paired metric analysis
def metric_groups(metric, require_both_converged=False, only_converged=False):
    g = {}
    for c in CFGS:
        v = []
        for (cc, s) in PAIRS:
            if cc != c:
                continue
            a, b = S[(c, s, "supervised")], S[(c, s, "kd")]
            if (require_both_converged or only_converged) and not (a["converged"] and b["converged"]):
                continue
            if a[metric] is None or b[metric] is None:
                continue
            v.append(b[metric] - a[metric])
        g[c] = np.array(v, float)
    return g


def table(summ, fmt=".3g"):
    rows = []
    for k in CFGS + ["POOLED"]:
        d = summ[k]
        ci = f"pair [{fm(d['ci_pair'][0], fmt)}, {fm(d['ci_pair'][1], fmt)}]" + (f"; hier [{fm(d['ci_hier'][0], fmt)}, {fm(d['ci_hier'][1], fmt)}]" if "ci_hier" in d else "")
        rows.append(f"| {k} | {d['n']} | {fm(d['mean'], fmt)} | {fm(d['median'], fmt)} | {fm(d['sd'], fmt)} | {fm(d['dz'], '.2f')} | {ci} |")
    return rows


HDR = ["| group | n pairs | mean | median | sd | d_z | 95% CI of mean |", "|---|---|---|---|---|---|---|"]
results = {"protocol_hash": protocol_hash()}

# ------------------------------------------------------------------ RQ1
L += ["# RQ1: does KD promote teacher-frequency inheritance?", "",
      "Overlap with the configuration teacher's key set. recall = |S∩T|/|T|; excess recall = recall − |S|/56 (expectation under a random set of the student's size); "
      "cross-teacher null = the same student's recall against the other two configurations' teacher sets (a null that accounts for set sizes and for selecting S from the evaluated model). "
      "Per-run hypergeometric p-values are not used.", ""]
means = {}
for cond in CONDS:
    for m in ("n_key", "recall", "precision", "excess_recall", "cross_recall", "recall_minus_cross"):
        for c in CFGS:
            means[(cond, m, c)] = np.mean([S[(c, s, cond)][m] for (cc, s) in PAIRS if cc == c])
L += ["## Level by condition (mean over 10 students per configuration)", "", "| metric | cond | A | B | C |", "|---|---|---|---|---|"]
for m, lab in (("n_key", "key-set size"), ("recall", "recall of teacher set"), ("precision", "precision"), ("excess_recall", "excess recall (vs random of same size)"),
               ("cross_recall", "recall vs OTHER teachers (null)"), ("recall_minus_cross", "recall − cross-teacher null")):
    for cond in CONDS:
        L.append(f"| {lab} | {cond} | " + " | ".join(f"{means[(cond, m, c)]:.3f}" for c in CFGS) + " |")
rq1_metrics = [("recall", "recall of teacher set"), ("excess_recall", "excess recall (vs random of same size)"), ("recall_minus_cross", "recall minus cross-teacher null"),
               ("n_key", "key-set size"), ("eff_n", "effective # embedding frequencies"), ("W_E_sq", "embedding ‖W_E‖²"), ("sum_sq", "total sum of squared weights"),
               ("key_energy", "key-(a+b) logit-energy share"), ("spec_frac", "specialized-neuron fraction")]
for tag, kw, ttl in (("all", {}, "all 30 pairs"), ("both_converged", dict(require_both_converged=True), "sensitivity: pairs where both students converged")):
    L += ["", f"## Paired differences KD − supervised ({ttl})", ""]
    for m, lab in rq1_metrics:
        g = metric_groups(m, **kw)
        summ = summarize_groups(g, B_BOOT, 0)
        results[f"rq1_{tag}_{m}"] = summ
        L += ["", f"**{lab}**", ""] + HDR + table(summ, ".3f" if m in ("recall", "excess_recall", "recall_minus_cross", "key_energy", "spec_frac") else ".4g")

# teacher-set causal importance
L += ["", "## Causal importance of the teacher's frequencies (embedding-space removal; generalized models only)", "",
      "specific drop = val acc after removing equal-size random non-key frequencies − val acc after removing the set (higher = more specific dependence). Energy-matching ratios are weak (see below).", "",
      "| group | cond | n generalized | teacher-set specific drop mean | median | own-set specific drop mean | median | teacher-set keep-only acc median |", "|---|---|---|---|---|---|---|---|"]
for c in CFGS + ["ALL"]:
    for cond in CONDS:
        rs = [S[(cc, s, cond)] for (cc, s) in PAIRS if (c == "ALL" or cc == c) and S[(cc, s, cond)]["converged"]]
        td = [r["teach_embed_drop_specific"] for r in rs if r["teach_embed_drop_specific"] is not None]
        od = [r["own_embed_drop_specific"] for r in rs if r["own_embed_drop_specific"] is not None]
        ko = [r["teach_keep_only_acc"] for r in rs]
        L.append(f"| {c} | {cond} | {len(rs)} | {fm(np.mean(td) if td else None, '.3f')} | {fm(np.median(td) if td else None, '.3f')} | {fm(np.mean(od) if od else None, '.3f')} | {fm(np.median(od) if od else None, '.3f')} | {fm(np.median(ko) if ko else None, '.3f')} |")
g = metric_groups("teach_embed_drop_specific", only_converged=True)
summ = summarize_groups(g, B_BOOT, 0); results["rq1_teacher_set_drop_both_converged"] = summ
L += ["", "**Teacher-set specific drop, paired KD − supervised (pairs where both converged)**", ""] + HDR + table(summ, ".3f")
ratios = [S[(c, s, k)]["own_match_ratio"] for (c, s) in PAIRS for k in CONDS if S[(c, s, k)]["converged"] and S[(c, s, k)]["own_match_ratio"] is not None]
tr = [S[(c, s, k)]["teach_match_ratio"] for (c, s) in PAIRS for k in CONDS if S[(c, s, k)]["converged"] and S[(c, s, k)]["teach_match_ratio"] is not None]
L += ["", f"Energy-matching quality (mean ratio of matched non-key to key energy, embedding space, generalized models): own sets median {np.median(ratios):.3g} (range {min(ratios):.2g}–{max(ratios):.2g}); "
      f"teacher sets median {np.median(tr):.3g} (range {min(tr):.2g}–{max(tr):.2g}). A ratio far below 1 means the matched control carries much less energy than the key set; "
      "a genuinely energy-matched control is not available when the key set holds almost all of the energy, so these are key-vs-non-key comparisons.", ""]

# overlap vs generalization (descriptive)
L += ["## Does teacher-frequency overlap relate to generalization? (Spearman, descriptive; not causal)", "",
      "| subset | n | rho(excess recall, generalization step) among generalized | n | rho(excess recall, generalized 0/1) |", "|---|---|---|---|---|"]
for lab, sel in (("supervised, all", lambda r: r["cond"] == "supervised"), ("KD, all", lambda r: r["cond"] == "kd"),
                 ("config A", lambda r: r["config"] == "A"), ("config B", lambda r: r["config"] == "B"), ("config C", lambda r: r["config"] == "C"),
                 ("all 60", lambda r: True)):
    rs = [r for r in S.values() if sel(r)]
    r1, n1 = spearman([r["excess_recall"] if r["converged"] else None for r in rs], [r["generalize"] for r in rs])
    r2, n2 = spearman([r["excess_recall"] for r in rs], [int(r["converged"]) for r in rs])
    L.append(f"| {lab} | {n1} | {fm(r1, '.2f')} | {n2} | {fm(r2, '.2f')} |")
L += ["", "Caveat: key sets are selected from the final model, KD students inherit teacher frequencies by construction of the objective, and condition confounds both overlap and speed; pooled correlations mix the two conditions.", ""]

# ------------------------------------------------------------------ RQ2
L += ["# RQ2: does KD change the timing of Fourier circuit dominance?", "",
      "Milestones (own frequencies). Steps are absolute training steps. **Never-reached milestones are undefined, not imputed**, except in the explicitly labelled lower-bound version (undefined → 30,000).", "",
      "## Undefined counts (of 30 students per condition)", "", "| milestone | supervised undefined | KD undefined |", "|---|---|---|"]
MSK = ["detect", "dependence", "dominate", "generalize", "sufficient"]
for m in MSK:
    L.append(f"| {m} | {sum(S[(c, s, 'supervised')]['ms_' + m] is None for (c, s) in PAIRS)} | {sum(S[(c, s, 'kd')]['ms_' + m] is None for (c, s) in PAIRS)} |")
for m in MSK:
    for lab, kw in (("defined in both", None), ("undefined imputed at 30,000 (lower bound)", CAP)):
        g = {}
        und = {}
        for c in CFGS:
            ps = [(cc, s) for (cc, s) in PAIRS if cc == c]
            d = paired_diffs([S[(c, s, "supervised")]["ms_" + m] for (_, s) in ps], [S[(c, s, "kd")]["ms_" + m] for (_, s) in ps], cap=kw)
            g[c] = d["diffs"]; und[c] = (d["n_sup_undefined"], d["n_kd_undefined"])
        summ = summarize_groups(g, B_BOOT, 0)
        results[f"rq2_{m}_{'defined' if kw is None else 'imputed'}"] = summ
        L += ["", f"**{m}: sup − KD (positive = KD earlier), {lab}**" + (" — secondary diagnostic" if m == "sufficient" else ""),
              f"undefined (sup, KD) per config: " + ", ".join(f"{c} {und[c]}" for c in CFGS), ""] + HDR + table(summ, ".0f")

# lags among generalized students
L += ["", "## Dominance vs generalization (generalized students only)", "",
      "| milestone | cond | n | median lag (generalize − milestone) | IQR | mean |lag| | rho(milestone, generalize) |", "|---|---|---|---|---|---|---|"]
for lagk, mk in (("lag_dom_gen", "dominate"), ("lag_dep_gen", "dependence"), ("lag_det_gen", "detect")):
    for cond in CONDS + ["both"]:
        rs = [r for r in S.values() if r["converged"] and (cond == "both" or r["cond"] == cond) and r["ms_" + mk] is not None]
        lag = np.array([r[lagk] for r in rs], float)
        rho, n = spearman([r["ms_" + mk] for r in rs], [r["generalize"] for r in rs])
        L.append(f"| {mk} | {cond} | {len(rs)} | {np.median(lag):.0f} | [{np.percentile(lag, 25):.0f}, {np.percentile(lag, 75):.0f}] | {np.mean(np.abs(lag)):.0f} | {fm(rho, '.2f')} |")
        results[f"rq2_lag_{mk}_{cond}"] = dict(n=len(rs), median=float(np.median(lag)), mean_abs=float(np.mean(np.abs(lag))), rho=rho)
L += ["", "Per-configuration Spearman(milestone, generalize), generalized students pooled over both conditions:", "", "| milestone | A | B | C |", "|---|---|---|---|"]
for mk in ("dominate", "dependence", "detect"):
    cells = []
    for c in CFGS:
        rs = [r for r in S.values() if r["converged"] and r["config"] == c and r["ms_" + mk] is not None]
        rho, n = spearman([r["ms_" + mk] for r in rs], [r["generalize"] for r in rs]); cells.append(f"{fm(rho, '.2f')} (n={n})")
    L.append(f"| {mk} | " + " | ".join(cells) + " |")
for lagk, mk in (("lag_dom_gen", "dominate"), ("lag_det_gen", "detect"), ("lag_dep_gen", "dependence")):
    g = {}
    for c in CFGS:
        v = []
        for (cc, s) in PAIRS:
            if cc != c:
                continue
            a, b = S[(c, s, "supervised")], S[(c, s, "kd")]
            if a[lagk] is not None and b[lagk] is not None:
                v.append(b[lagk] - a[lagk])
        g[c] = np.array(v, float)
    summ = summarize_groups(g, B_BOOT, 0); results[f"rq2_pairedlag_{mk}"] = summ
    L += ["", f"**Paired lag (generalize − {mk}), KD − supervised, pairs where both generalized and the milestone is defined**", ""] + HDR + table(summ, ".0f")


L += ["", "## State of the model at the generalization step (EXPLORATORY: added after viewing the relative-trajectory plots; not in the frozen protocol)", "",
      "Paired KD − supervised over pairs where both generalized.", ""]
for m, lab, fmt_ in (("key_energy_at_gen", "key-logit-energy share at generalization", ".3f"), ("eff_n_at_gen", "effective # embedding frequencies at generalization", ".3g"),
                     ("W_E_sq_at_gen", "‖W_E‖² at generalization", ".4g"), ("sum_sq_at_gen", "total sum of squared weights at generalization", ".4g"),
                     ("spec_at_gen", "specialized-neuron fraction at generalization", ".3f")):
    g = metric_groups(m, only_converged=True)
    summ = summarize_groups(g, B_BOOT, 0); results[f"explore_{m}"] = summ
    med = {cond: np.median([S[k][m] for k in S if k[2] == cond and S[k][m] is not None]) for cond in CONDS}
    L += ["", f"**{lab}** (median supervised {med['supervised']:{fmt_}}, KD {med['kd']:{fmt_}})", ""] + HDR + table(summ, fmt_)
L += ["", "## Is each milestone reached by the models that generalize? (all 60 students)", "", "| milestone | reached & generalized | reached, not generalized | not reached, generalized | not reached, not generalized |", "|---|---|---|---|---|"]
for mk in MSK:
    rs = list(S.values())
    ct = crosstab([r["ms_" + mk] is not None for r in rs], [r["converged"] for r in rs]); results[f"crosstab_{mk}"] = ct
    L.append(f"| {mk} | {ct['reached_gen']} | {ct['reached_nogen']} | {ct['notreached_gen']} | {ct['notreached_nogen']} |")

# ------------------------------------------------------------------ RQ3
L += ["", "# RQ3: what distinguishes successful and unsuccessful students?", "",
      "Groups: converged supervised; non-converged supervised; the KD counterparts of each; the non-converged KD student. Medians [min, max]. Non-converged = censored at 30,000 steps, not proven to fail; an incomplete circuit is not assumed to cause failure.", ""]
sup_nc = [(c, s) for (c, s) in PAIRS if not S[(c, s, "supervised")]["converged"]]
sup_c = [(c, s) for (c, s) in PAIRS if S[(c, s, "supervised")]["converged"]]
groups = {"supervised converged": [S[(c, s, "supervised")] for (c, s) in sup_c],
          "supervised NOT converged": [S[(c, s, "supervised")] for (c, s) in sup_nc],
          "KD counterpart of converged sup": [S[(c, s, "kd")] for (c, s) in sup_c if S[(c, s, "kd")]["converged"]],
          "KD counterpart of NOT-converged sup": [S[(c, s, "kd")] for (c, s) in sup_nc if S[(c, s, "kd")]["converged"]],
          "KD NOT converged": [S[(c, s, "kd")] for (c, s) in PAIRS if not S[(c, s, "kd")]["converged"]]}
# KD counterparts of converged sup that did not converge belong to the NOT-converged KD group only
rq3_metrics = [("n_key", "key-set size"), ("eff_n", "effective # emb. frequencies"), ("emb_top5", "emb. top-5 share"), ("key_energy", "key-logit-energy share (own)"),
               ("spec_frac", "specialized neurons"), ("key_energy_slope5k", "Δ key energy, steps 25k→30k"), ("own_embed_drop_specific", "own-set embedding drop (specific)"),
               ("teach_embed_drop_specific", "teacher-set embedding drop (specific)"), ("teacher_key_energy", "teacher-set logit-energy share"), ("excess_recall", "excess recall"),
               ("W_E_sq", "‖W_E‖²")]
L += ["| group | n | " + " | ".join(lab for _, lab in rq3_metrics) + " |", "|---|---|" + "---|" * len(rq3_metrics)]
for gname, rs in groups.items():
    cells = []
    for m, _ in rq3_metrics:
        v = [r[m] for r in rs if r[m] is not None]
        cells.append("-" if not v else f"{np.median(v):.3g} [{min(v):.2g}, {max(v):.2g}]")
    L.append(f"| {gname} | {len(rs)} | " + " | ".join(cells) + " |")
L += ["", "| group | n | status established | reached detect | reached dominate | reached dependence | median own-set restricted val acc (secondary) |", "|---|---|---|---|---|---|---|"]
for gname, rs in groups.items():
    L.append(f"| {gname} | {len(rs)} | {sum(r['status'] == 'established' for r in rs)} | {sum(r['ms_detect'] is not None for r in rs)} | {sum(r['ms_dominate'] is not None for r in rs)} | "
             f"{sum(r['ms_dependence'] is not None for r in rs)} | {fm(np.median([r['final_restricted_val_acc'] for r in rs]) if rs else None, '.2f')} |")
nc = [S[(c, s, k)] for (c, s) in PAIRS for k in CONDS if not S[(c, s, k)]["converged"]]
L += ["", "**Per non-converged student**", "", "| cfg/seed | cond | final val acc | n key | eff-n | key energy | Δ energy 25k→30k | spec. neurons | teacher-set energy | reached detect / dependence / dominate |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in nc:
    L.append(f"| {r['config']}/{r['seed']} | {r['cond']} | {r['final_val_acc']:.3f} | {r['n_key']} | {r['eff_n']:.1f} | {r['key_energy']:.3f} | {r['key_energy_slope5k']:+.3f} | {r['spec_frac']:.2f} | {r['teacher_key_energy']:.3f} | "
             f"{fm(r['ms_detect'], 'd')} / {fm(r['ms_dependence'], 'd')} / {fm(r['ms_dominate'], 'd')} |")

# ------------------------------------------------------------------ sensitivity (separate from the frozen protocol)
def first_sustained(rows, cond, sustain=5):
    run = 0
    for i, r in enumerate(rows):
        run = run + 1 if cond(r) else 0
        if run >= sustain:
            return rows[i - sustain + 1]["step"]
    return None


L += ["", "# Sensitivity analysis (NOT part of the frozen protocol; alternative thresholds recomputed from the stored own-set trajectories)", "",
      "Question: does the near-coincidence of key-energy dominance with generalization depend on the 0.90 threshold? Generalized students only; lag = generalize − milestone.", "",
      "| milestone definition | n defined | median lag | mean |lag| | rho(milestone, generalize) |", "|---|---|---|---|---|"]
for lab, thr, kind in (("dominate ≥ 0.75", .75, "dom"), ("dominate ≥ 0.80", .80, "dom"), ("dominate ≥ 0.90 (frozen)", .90, "dom"), ("dominate ≥ 0.95", .95, "dom"),
                       ("detect ≥ max(0.15, 3n/56)", .15, "det"), ("detect ≥ max(0.25, 3n/56) (frozen)", .25, "det"), ("detect ≥ max(0.40, 3n/56)", .40, "det")):
    ms, gs = [], []
    for (c, s_, k), r in S.items():
        if not r["converged"]:
            continue
        rows_ = [dict(x["own"], step=x["step"]) for x in raw[(c, s_)][k]["rows"]]
        if kind == "dom":
            v = first_sustained(rows_, lambda x: x["key_logit_energy_frac"] >= thr)
        else:
            v = first_sustained(rows_, lambda x: x["key_logit_energy_frac"] >= max(thr, 3 * r["n_key"] / 56))
        ms.append(v); gs.append(r["generalize"])
    ok = [(m, g_) for m, g_ in zip(ms, gs) if m is not None]
    lagv = np.array([g_ - m for m, g_ in ok], float); rho, n = spearman(ms, gs)
    L.append(f"| {lab} | {len(ok)} | {np.median(lagv):.0f} | {np.mean(np.abs(lagv)):.0f} | {fm(rho, '.2f')} |")

open(f"{OUT}/aggregate_summary.md", "w").write("\n".join(L) + "\n")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


json.dump(clean(results), open(f"{OUT}/aggregate_stats.json", "w"), indent=1)

# ------------------------------------------------------------------ plots
# 1. RQ1 paired plots
fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
panels = [("excess_recall", "excess recall of teacher's frequencies\n(recall − |S|/56)", False), ("eff_n", "effective # embedding frequencies", False),
          ("W_E_sq", "‖W_E‖² (sum of squares)", True), ("teach_embed_drop_specific", "teacher-set causal dependence (generalized pairs)\nrandom-control acc − acc after removal", False)]
for a, (m, lab, logy) in zip(ax, panels):
    for (c, s) in PAIRS:
        x, y = S[(c, s, "supervised")][m], S[(c, s, "kd")][m]
        if x is None or y is None:
            continue
        if m == "teach_embed_drop_specific" and not (S[(c, s, "supervised")]["converged"] and S[(c, s, "kd")]["converged"]):
            continue
        a.plot([0, 1], [x, y], "-o", color=CCOL[c], alpha=.6, ms=4)
    a.set_xticks([0, 1], ["supervised", "KD"]); a.set_title(lab, fontsize=9); a.set_xlim(-.3, 1.3)
    if logy:
        a.set_yscale("log")
ax[0].plot([], [], color=CCOL["A"], label="config A"); ax[0].plot([], [], color=CCOL["B"], label="config B"); ax[0].plot([], [], color=CCOL["C"], label="config C"); ax[0].legend(fontsize=8)
fig.suptitle("RQ1: paired supervised vs KD students (lines = same initialization)", fontsize=10); fig.tight_layout(); fig.savefig(f"{OUT}/fig1_rq1_paired.png", dpi=130); plt.close(fig)

# 2. trajectories
grid_rel = np.arange(-12000, 8001, 250)
TM = [("key_logit_energy_frac", "key-(a+b) logit energy share (own set)", False), ("emb_eff_n", "effective # embedding frequencies", False),
      ("W_E_sq", "‖W_E‖²", True), ("teacher_energy", "teacher-set logit energy share", False)]


def get_traj(cfg, seed, cond, key):
    r = raw[(cfg, seed)][cond]
    if key == "W_E_sq":
        return np.array([x["own"]["sum_sq_by_param"]["W_E"] for x in r["rows"]], float)
    if key == "teacher_energy":
        return traj(r, "teacher", "key_logit_energy_frac")
    return traj(r, "own", key)


for relative in (False, True):
    fig, ax = plt.subplots(len(TM), 3, figsize=(16, 3.2 * len(TM)), sharex="col")
    for j, c in enumerate(CFGS):
        for i, (key, lab, logy) in enumerate(TM):
            a = ax[i, j]
            for cond in CONDS:
                curves = []
                for (cc, s) in PAIRS:
                    if cc != c:
                        continue
                    info = S[(c, s, cond)]
                    st = steps_of(raw[(c, s)][cond]); y = get_traj(c, s, cond, key)
                    if relative:
                        if not info["converged"]:
                            continue
                        x = st - info["generalize"]
                        curves.append(np.interp(grid_rel, x, y, left=np.nan, right=np.nan))
                    else:
                        curves.append(y); xs = st
                        a.plot(st, y, color=COL[cond], alpha=.12, lw=.7)
                if not curves:
                    continue
                M = np.array(curves)
                xs_ = grid_rel if relative else xs
                med = np.nanmedian(M, 0)
                a.plot(xs_, med, color=COL[cond], lw=2, label=f"{cond} median (n={len(curves)})")
                a.fill_between(xs_, np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0), color=COL[cond], alpha=.18)
            if logy:
                a.set_yscale("log")
            if i == 0:
                a.set_title(f"config {c}")
            if j == 0:
                a.set_ylabel(lab, fontsize=8)
            if relative:
                a.axvline(0, color="k", lw=.7)
            else:
                a.set_xscale("symlog", linthresh=100); a.set_xlim(left=0)
            if i == 0:
                a.legend(fontsize=7)
    fig.suptitle(("steps relative to each student's own sustained-95% generalization (generalized students only)" if relative else "absolute training steps (all students; thin = single seeds, band = IQR)"), fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_trajectories_{'relative' if relative else 'absolute'}.png", dpi=120); plt.close(fig)

# 3. dominance vs generalization (and detect / dependence)
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for a, (mk, lab) in zip(ax, (("dominate", "key energy ≥ 90% (dominate)"), ("dependence", "logit-space dependence"), ("detect", "first detectable (detect)"))):
    xs_all, ys_all = [], []
    for r in S.values():
        x, y = r["ms_" + mk], r["generalize"]
        mk_ = "o" if r["cond"] == "kd" else "s"
        if y is not None and x is not None:
            a.scatter(y, x, c=COL[r["cond"]], marker=mk_, s=30, alpha=.7, edgecolors=CCOL[r["config"]], linewidths=1.2); xs_all.append(x); ys_all.append(y)
        elif y is None and x is not None:
            a.scatter(CAP + 800, x, facecolors="none", edgecolors=COL[r["cond"]], marker=mk_, s=30, alpha=.7)
    rho, n = spearman(xs_all, ys_all)
    a.plot([0, CAP], [0, CAP], "k--", lw=.7); a.set_xlabel("generalization step (hollow at right = never generalized within 30k)"); a.set_ylabel(f"{lab} step")
    a.set_title(f"{mk}: Spearman rho = {rho:.2f} (n={n} generalized)", fontsize=9); a.set_xlim(0, CAP + 2500)
ax[0].scatter([], [], c="tab:blue", marker="s", label="supervised"); ax[0].scatter([], [], c="tab:red", marker="o", label="KD"); ax[0].legend(fontsize=8)
fig.suptitle("Which circuit milestone tracks generalization? (edge colour = configuration A blue / B orange / C green)", fontsize=10); fig.tight_layout(); fig.savefig(f"{OUT}/fig3_milestones_vs_generalization.png", dpi=130); plt.close(fig)

# 4. converged vs non-converged
gn = list(groups)
fig, ax = plt.subplots(2, 4, figsize=(19, 8))
for a, (m, lab) in zip(ax.flat, [("n_key", "key-set size"), ("eff_n", "effective # emb. frequencies"), ("key_energy", "final key logit-energy share"),
                                 ("spec_frac", "specialized-neuron fraction"), ("own_embed_drop_specific", "own-set embedding drop (specific)"),
                                 ("teach_embed_drop_specific", "teacher-set embedding drop (specific)"), ("key_energy_slope5k", "Δ key energy over last 5k steps")]):
    for xi, g in enumerate(gn):
        v = [r[m] for r in groups[g] if r[m] is not None]
        a.scatter(np.random.default_rng(0).normal(xi, .06, len(v)), v, s=22, alpha=.7, color=["tab:blue", "navy", "tab:red", "darkred", "black"][xi])
        if v:
            a.hlines(np.median(v), xi - .25, xi + .25, color="k", lw=1.5)
    a.set_xticks(range(len(gn)), [f"{g}\n(n={len(groups[g])})" for g in gn], rotation=20, ha="right", fontsize=6.5); a.set_title(lab, fontsize=9)
a = ax.flat[7]
for gi, g in enumerate(gn):
    for r in groups[g]:
        key_traj = traj(raw[(r["config"], r["seed"])][r["cond"]], "own", "key_logit_energy_frac")
        a.plot(steps_of(raw[(r["config"], r["seed"])][r["cond"]]), key_traj, color=["tab:blue", "navy", "tab:red", "darkred", "black"][gi], alpha=.35, lw=.8)
a.set_xscale("symlog", linthresh=100); a.set_xlim(left=0); a.set_title("key-energy share trajectories by group", fontsize=9); a.set_xlabel("step")
fig.suptitle("RQ3: converged vs non-converged students (line = median)", fontsize=10); fig.tight_layout(); fig.savefig(f"{OUT}/fig4_converged_vs_nonconverged.png", dpi=120); plt.close(fig)

# 5. milestone differences forest
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for a, kind, ttl in ((ax[0], "defined", "pairs where both milestones defined"), (ax[1], "imputed", "undefined imputed at 30,000 (lower bound)")):
    y0 = 0; ticks = []
    for mk in ("detect", "dependence", "dominate", "generalize"):
        summ = results[f"rq2_{mk}_{kind}"]
        for k in CFGS + ["POOLED"]:
            d = summ[k]
            if d["n"] == 0:
                y0 += 1; continue
            ci = d["ci_hier"] if k == "POOLED" else d["ci_pair"]
            a.errorbar(d["mean"], y0, xerr=[[d["mean"] - ci[0]], [ci[1] - d["mean"]]], fmt="o", color=CCOL.get(k, "k"), capsize=3)
            ticks.append((y0, f"{mk} {k} (n={d['n']})")); y0 += 1
        y0 += .6
    a.axvline(0, color="gray", ls="--"); a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7); a.invert_yaxis()
    a.set_xlabel("supervised − KD, steps (+ = KD earlier)\nconfig: pair-bootstrap CI; POOLED: two-stage CI", fontsize=8); a.set_title(ttl, fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_milestone_differences.png", dpi=130); plt.close(fig)
print("\n".join(L))
