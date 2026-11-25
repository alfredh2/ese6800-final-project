"""Phase-2 circuit analysis (frozen protocol, same functions and thresholds as scripts/analyze_pair.py) of the representative fast students.
Per pair (A:108, B:101, C:108; median-T8 rule), four models: supervised and original T=2 KD (Phase 1 runs, reused), and the dense-checkpoint T=8 and
teacher-only re-runs (results/ladder/dense). Own key frequencies come from each student's final checkpoint; teacher-referenced measures use the teacher's key set.
Per-model sweeps are cached in results/ladder/mech/<cfg>_<seed>/<cond>.json; run with --summarize to build the comparison tables/figure from the cache.
Usage: python scripts/analyze_fast_students.py [--summarize]"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.analysis.circuits import (FourierGrid, ablation_report, causal_metrics, circuit_status, grid_forward, make_controls, milestones,
                                   neuron_frequency_stats, progress_metrics, select_key_frequencies)
from src.analysis.fourier import embedding_spectrum
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model

REP = ["A:108", "B:101", "C:108"]
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
COND = {"supervised": lambda c, s: f"{ROOT[c]}/seed_{s}/supervised", "kd_T2": lambda c, s: f"{ROOT[c]}/seed_{s}/kd",
        "kd_T8": lambda c, s: f"results/ladder/dense/{c}_{s}/std_T8", "tonly_T16": lambda c, s: f"results/ladder/dense/{c}_{s}/tonly_T16"}
OUT = "results/ladder/mech"
dev = "cuda"


def key_set(run_dir, step):
    d = load_grid_data(run_dir, dev); m = load_model(run_dir, step, dev)
    L, acts = grid_forward(m, d["tokens"], want_acts=True)
    best, frac = neuron_frequency_stats(acts, FourierGrid(d["p"], dev))
    return select_key_frequencies(best), {int(f): int((best == f).sum()) for f in best.unique()}, frac


def sweep(run, sets):
    data = load_grid_data(run, dev); grid = FourierGrid(data["p"], dev)
    steps = checkpoint_steps(run)
    rnd = {n: make_controls([1.0] * 56, ks, 5, 123)[0] for n, ks in sets.items()}
    rows = []
    for s in steps:
        m = load_model(run, s, dev)
        pre = grid_forward(m, data["tokens"], want_acts=True)
        r = {"step": s}
        for n, ks in sets.items():
            pm = progress_metrics(m, data, grid, ks, precomputed=pre); pm.update(causal_metrics(m, data, grid, ks, rnd[n])); pm["key_freqs"] = ks; r[n] = pm
        rows.append(r)
    return data, grid, steps, rows, {n: milestones([dict(x[n], step=x["step"]) for x in rows], n_key=len(ks)) for n, ks in sets.items()}


def run_model(spec, cond):
    c, seed = spec.split(":"); run = COND[cond](c, seed); out = f"{OUT}/{c}_{seed}/{cond}.json"
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tkey, _, _ = key_set(TEACHER[c], checkpoint_steps(TEACHER[c])[-1])
    final = checkpoint_steps(run)[-1]
    okey, ocounts, ofrac = key_set(run, final)
    sets = {"own": okey, "teacher": tkey}
    data, grid, steps, rows, ms = sweep(run, sets)
    fm = load_model(run, final, dev)
    extra = [[int(k) + 1] for k in embedding_spectrum(fm.W_E.data[:data["p"]].double(), grid.basis)["frac"].argsort(descending=True).tolist() if int(k) + 1 not in okey][:2]
    reports = {n: ablation_report(fm, data, grid, ks, extra_sets=extra, n_random=100, seed=0) for n, ks in sets.items()}
    spec_frac = (ofrac >= 0.85).double().mean().item()
    final_val = rows[-1]["own"]["full_val_acc"]
    status, reasons = circuit_status(final_val, len(okey), spec_frac, reports["own"])
    info = dict(run=run, teacher_key_freqs=tkey, own_key_freqs=okey, n_own_key=len(okey), frac_neurons_specialized_final=spec_frac, final_step=final, final_val_acc=final_val,
                generalize_step=ms["own"]["generalize"], status_own=status, status_reasons=reasons, milestones_own=ms["own"], milestones_teacher_ref=ms["teacher"],
                jaccard_own_vs_teacher=len(set(okey) & set(tkey)) / max(len(set(okey) | set(tkey)), 1), overlap_with_teacher=len(set(okey) & set(tkey)))
    json.dump(dict(info=info, rows=rows, ablation=reports), open(out, "w"))
    print(spec, cond, "gen", info["generalize_step"], "own", okey, status, flush=True)


if __name__ == "__main__" and "--summarize" not in sys.argv:
    if "--all" in sys.argv:    # breadth: the two fast conditions on all 25 out-of-pilot pairs (dense re-runs from scripts/run_ladder_dense.py --all)
        from run_ladder import PAIRS
        for spec in PAIRS:
            for cond in ("kd_T8", "tonly_T16"):
                run_model(spec, cond)
    else:
        for spec in REP:
            for cond in COND:
                run_model(spec, cond)


def breadth(S):
    """All 25 out-of-pilot pairs: circuit timing relative to generalization. Fast conditions from the dense re-runs (results/ladder/mech), supervised and T=2 KD from the
    existing all-pairs Phase 2 analysis (results/analysis/all_pairs, same frozen protocol)."""
    from scipy.stats import spearmanr
    from run_ladder import PAIRS
    rec = {c: [] for c in COND}
    for spec in PAIRS:
        c_, s_ = spec.split(":")
        for c in COND:
            if c in ("kd_T8", "tonly_T16"):
                p = f"{OUT}/{c_}_{s_}/{c}.json"
                if not os.path.exists(p): continue
                i = json.load(open(p))["info"]
            else:
                i = json.load(open(f"results/analysis/all_pairs/{c_}_{s_}/summary.json"))["supervised" if c == "supervised" else "kd"]
            m = i["milestones_own"]; tk = i["teacher_key_freqs"] if "teacher_key_freqs" in i else json.load(open(f"results/analysis/all_pairs/{c_}_{s_}/summary.json"))["teacher_key_freqs"]
            ok = i["own_key_freqs"]
            rec[c].append(dict(pair=spec, gen=m["generalize"], m=m, overlap=len(set(ok) & set(tk)) / len(tk), n_own=len(ok), status=i["status_own"]))
    out = {}; L = ["", "## Breadth: all 25 out-of-pilot pairs (converged models only for timing)", "",
                   "| model | models analysed | established | median fraction of teacher key set recovered [min, max] | median n own key freqs | median tau detect | median tau dominate | dominate precedes gen by >100 steps | dominate within +-100 steps of gen | Spearman(dominate step, gen step) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c, rs in rec.items():
        cv = [r for r in rs if r["gen"] and r["m"]["dominate"] and r["m"]["detect"]]
        td = [r["m"]["dominate"] / r["gen"] for r in cv]; tt = [r["m"]["detect"] / r["gen"] for r in cv]
        lead = [r["gen"] - r["m"]["dominate"] for r in cv]
        rho = spearmanr([r["m"]["dominate"] for r in cv], [r["gen"] for r in cv])[0] if len(cv) > 3 else float("nan")
        ov = [r["overlap"] for r in rs]
        out[c] = dict(n=len(rs), n_timing=len(cv), established=sum(r["status"] == "established" for r in rs), overlap_median=float(np.median(ov)), overlap_min=float(min(ov)), overlap_max=float(max(ov)), n_own_median=float(np.median([r["n_own"] for r in rs])),
                      tau_detect_median=float(np.median(tt)), tau_dominate_median=float(np.median(td)), dominate_precedes_gt100=sum(l > 100 for l in lead), dominate_within_100=sum(abs(l) <= 100 for l in lead), spearman_dominate_gen=float(rho),
                      tau_dominate_q=[float(x) for x in np.percentile(td, [10, 90])])
        o = out[c]
        L.append(f"| {c} | {len(rs)} ({len(cv)} with all milestones) | {o['established']}/{len(rs)} | {o['overlap_median']:.2f} [{o['overlap_min']:.2f}, {o['overlap_max']:.2f}] | {o['n_own_median']:.0f} | {o['tau_detect_median']:.2f} | {o['tau_dominate_median']:.2f} (10-90%: {o['tau_dominate_q'][0]:.2f}-{o['tau_dominate_q'][1]:.2f}) | {o['dominate_precedes_gt100']}/{len(cv)} | {o['dominate_within_100']}/{len(cv)} | {rho:.2f} |")
    S["breadth"] = out
    S["breadth_models"] = {c: {r["pair"]: dict(generalize=r["gen"], milestones=r["m"], teacher_key_recovered=r["overlap"], n_own_key=r["n_own"], status=r["status"]) for r in rs} for c, rs in rec.items()}
    return L


def summarize():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M = {sp: {c: json.load(open(f"{OUT}/{sp.replace(':', '_')}/{c}.json")) for c in COND} for sp in REP}
    MS = ("detect", "dependence", "dominate", "sufficient")
    S = {"pairs": REP, "models": {}, "tau_median": {}}
    L = ["# Mechanistic analysis of fast KD students (auto-generated; 3 representative out-of-pilot pairs, one per teacher; descriptive, not a statistical test)", "",
         "Milestones (frozen Phase 2 definitions, own key frequencies from the final checkpoint; sustained over 5 consecutive checkpoints; checkpoints every 25 steps for the T=8 / teacher-only re-runs, Phase 1 spacing for supervised and T=2). tau = milestone / generalization step.", "",
         "| pair | model | gen step | detect | dependence | dominate | sufficient | dominate tau | gen - dominate | own key set (n; overlap with teacher) | neurons specialized | status | key removal in W_E: val acc (random non-key) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tau = {c: {m: [] for m in MS} for c in COND}; lead = {c: [] for c in COND}
    for sp in REP:
        for c in COND:
            i = M[sp][c]["info"]; m = i["milestones_own"]; g = i["generalize_step"]
            ab = M[sp][c]["ablation"]["own"]["embed"]; rnd = ab["random_nonkey"]["val_acc"]["mean"]
            S["models"][f"{sp}/{c}"] = dict(gen=g, milestones_own=m, milestones_teacher_ref=i["milestones_teacher_ref"], n_key=i["n_own_key"], overlap=i["overlap_with_teacher"], n_teacher=len(i["teacher_key_freqs"]),
                                            own_key_freqs=i["own_key_freqs"], spec=i["frac_neurons_specialized_final"], status=i["status_own"], key_removal_val=ab["key_all"]["val_acc"], random_removal_val=rnd)
            for k in MS:
                if m[k] is not None and g: tau[c][k].append(m[k] / g)
            if m["dominate"] is not None and g: lead[c].append(g - m["dominate"])
            L.append(f"| {sp} | {c} | {g} | " + " | ".join(str(m[k]) for k in MS) + f" | {m['dominate'] / g:.2f} | {g - m['dominate']} | {i['own_key_freqs']} ({i['n_own_key']}; {i['overlap_with_teacher']}/{len(i['teacher_key_freqs'])}) | {i['frac_neurons_specialized_final']:.2f} | {i['status_own']} | {ab['key_all']['val_acc']:.3f} ({rnd:.3f}) |")
    L += ["", "Median over the three pairs of tau = milestone / generalization step (1 = coincident with generalization; < 1 = precedes it):", "", "| model | detect | dependence | dominate | sufficient | median (gen - dominate) steps |", "|---|---|---|---|---|---|"]
    for c in COND:
        S["tau_median"][c] = {k: float(np.median(v)) for k, v in tau[c].items()}; S["tau_median"][c]["gen_minus_dominate"] = float(np.median(lead[c]))
        L.append(f"| {c} | " + " | ".join(f"{S['tau_median'][c][k]:.2f}" for k in MS) + f" | {S['tau_median'][c]['gen_minus_dominate']:.0f} |")
    # teacher-referenced sufficiency (teacher key set) and weight norm
    L += ["", "Teacher-referenced milestones (teacher key set): sufficient / dominate, and sum of squared weights at generalization vs at the end of the run:", "", "| pair | model | gen | sufficient (teacher key set) | dominate (teacher key set) | sum sq. weights at gen / final |", "|---|---|---|---|---|---|"]
    for sp in REP:
        for c in COND:
            i = M[sp][c]["info"]; t = i["milestones_teacher_ref"]; rows = M[sp][c]["rows"]; g = i["generalize_step"]
            wg = next(r["own"]["sum_sq_weights"] for r in rows if r["step"] == g); wf = rows[-1]["own"]["sum_sq_weights"]
            L.append(f"| {sp} | {c} | {g} | {t['sufficient']} | {t['dominate']} | {wg:.0f} / {wf:.0f} |")
    L += breadth(S)
    open("results/ladder/mech_summary.md", "w").write("\n".join(L) + "\n"); json.dump(S, open("results/ladder/mech_summary.json", "w"), indent=1)
    cols = {"supervised": "#888", "kd_T2": "#d95f02", "kd_T8": "#1b9e77", "tonly_T16": "#7570b3"}
    fig, ax = plt.subplots(3, 3, figsize=(14, 10))
    for r, sp in enumerate(REP):
        for c in COND:
            rows = M[sp][c]["rows"]; g = M[sp][c]["info"]["generalize_step"]; st = np.array([x["step"] for x in rows]); ok = st > 0
            en = np.array([x["own"]["key_logit_energy_frac"] for x in rows]); va = np.array([x["own"]["full_val_acc"] for x in rows]); rv = np.array([x["teacher"]["restricted_val_acc"] for x in rows])
            ax[r, 0].plot(st[ok], en[ok], color=cols[c], label=c); ax[r, 1].plot(st[ok], va[ok], color=cols[c]); ax[r, 1].plot(st[ok], rv[ok], color=cols[c], ls=":")
            ax[r, 2].plot(st[ok] / g, en[ok], color=cols[c]); ax[r, 2].axvline(1, color="k", lw=.5)
        for k in range(3): ax[r, k].set_xscale("log")
        ax[r, 0].set_ylabel(sp); ax[r, 0].set_title("key (a+b) logit-energy share (own key set)" if r == 0 else ""); ax[r, 1].set_title("val acc (solid) / teacher-key restricted val acc (dotted)" if r == 0 else "")
        ax[r, 2].set_title("energy share vs step / generalization step" if r == 0 else "")
    ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig("results/ladder/mech.png", dpi=110)
    print("\n".join(L))


if "--summarize" in sys.argv:
    summarize()
