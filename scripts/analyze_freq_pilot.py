"""Analysis of the teacher-frequency-guided KD pilot (five Phase 3A pilot pairs; EXPLORATORY). Writes results/phase3e/pilot_summary.json/.md and pilot.png.
Steps = first step starting >= 400 steps of validation accuracy >= 0.95 (dense eval every 25 steps to step 1,000). NC = not converged within the
horizon (30,000-step budget; runs that converged were stopped 3,000 steps after the target). RMST charges NC runs 30,000.
Compute: student FLOPs to convergence = steps x per-step FLOPs (including the auxiliary term); wall-clock = steps x clean per-step time
(results/phase3e/bench_clean.json, measured with nothing else on the GPU; logged elapsed times were contended).
Usage: python scripts/analyze_freq_pilot.py"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.analysis.loading import checkpoint_steps, load_model, run_config
from src.config import load_config
from src.data import build_dataset
from src.freq_loss import FreqAux, frequency_loss
from src.losses import kd_loss
from src.metrics import first_sustained_by_window
from src.model import forward_flops

PAIRS = ["A:100", "A:104", "A:103", "B:102", "C:105"]
LAMBDAS = [100, 300, 1000]
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
SPLIT = {"A": 0, "B": 1, "C": 2}
CAP = 30000
bench = json.load(open("results/phase3e/bench_clean.json")); prep = json.load(open("results/phase3e/prep.json"))
MS = {"base": bench["kd_T8"]["ms_per_step_median"], "aux": bench["kd_T8_plus_freq"]["ms_per_step_median"]}


def load(run):
    rows = [json.loads(l) for l in open(f"{run}/metrics.jsonl")]
    steps, acc = [r["step"] for r in rows], [r["val_acc"] for r in rows]
    s = first_sustained_by_window(steps, acc, 0.95)
    reg = False
    if s is not None:
        later = [a for st, a in zip(steps, acc) if st > s]
        reg = any(a < 0.95 for a in later)
    summ = json.load(open(f"{run}/summary.json"))
    flops_step = rows[-1]["train_flops"] / max(rows[-1]["step"], 1)
    return dict(steps=s, final_val=rows[-1]["val_acc"], regressed=reg, horizon=rows[-1]["step"], flops_step=flops_step,
                freq_final=rows[-1].get("freq_loss"), flops_to_conv=None if s is None else s * flops_step,
                aux=("freq_loss" in rows[-1]))


COND = {"supervised": lambda c, s: f"{ROOT[c]}/seed_{s}/supervised", "std_T8": lambda c, s: f"results/phase3a/step2/runs/{c}_{s}/std_T8",
        "tonly_T16": lambda c, s: f"results/phase3a/step2/runs/{c}_{s}/tonly_T16"}
for l in LAMBDAS:
    COND[f"key_l{l}"] = lambda c, s, l=l: f"results/phase3e/runs/{c}_{s}/key_l{l}"
    COND[f"rand_l{l}"] = lambda c, s, l=l: f"results/phase3e/runs/{c}_{s}/rand_l{l}"
for k in range(3):
    COND[f"noise_T8_{k}"] = lambda c, s, k=k: f"results/phase3e/runs/{c}_{s}/noise_T8_{k}"

R = {n: {sp: load(f(*sp.split(":"))) for sp in PAIRS} for n, f in COND.items()}
# supervised: Phase 1 runs have 100-step eval spacing and the same window metric
def rm(n):
    v = [R[n][sp]["steps"] if R[n][sp]["steps"] is not None else CAP for sp in PAIRS]
    return float(np.mean(v))
def conv(n):
    return sum(R[n][sp]["steps"] is not None for sp in PAIRS)

noise_dev = [abs(R[f"noise_T8_{k}"][sp]["steps"] - R["std_T8"][sp]["steps"]) for sp in PAIRS for k in range(3)]
noise_floor = {"max_abs_diff_steps": int(max(noise_dev)), "median_abs_diff_steps": float(np.median(noise_dev)),
               "per_pair_range": {sp: [min(R[f"noise_T8_{k}"][sp]["steps"] for k in range(3)), max(R[f"noise_T8_{k}"][sp]["steps"] for k in range(3))] for sp in PAIRS}}
sel = min(LAMBDAS, key=lambda l: (rm(f"key_l{l}"), l))      # pre-specified rule
fast = lambda a, b, thr: sum((R[a][sp]["steps"] or CAP) < (R[b][sp]["steps"] or CAP) - thr for sp in PAIRS)

summary = dict(noise_floor_T8=noise_floor, frozen_lambda=sel, rows={}, comparisons={})
lines = ["# Teacher-frequency-guided KD pilot (auto-generated; exploratory, five Phase 3A pilot pairs)", "",
         "Steps to sustained 95% validation accuracy (final val acc). All KD rows use alpha = 0.5; new rows: T_student = 8 plus the alignment term. NC = not converged in the 30,000-step budget.", "",
         "| condition | " + " | ".join(PAIRS) + " | converged | median (conv.) | RMST | mean final val acc | regressed <95% | mean student FLOPs to conv. | mean clean wall-clock to conv. (s) |", "|---|" + "---|" * (len(PAIRS) + 6)]
names = ["supervised", "std_T8", "tonly_T16"] + [f"key_l{l}" for l in LAMBDAS] + [f"rand_l{l}" for l in LAMBDAS] + [f"noise_T8_{k}" for k in range(3)]
for n in names:
    cells = [f"{R[n][sp]['steps']} ({R[n][sp]['final_val']:.2f})" if R[n][sp]["steps"] is not None else f"NC ({R[n][sp]['final_val']:.2f})" for sp in PAIRS]
    st = [R[n][sp]["steps"] for sp in PAIRS if R[n][sp]["steps"] is not None]
    fl = np.mean([R[n][sp]["flops_to_conv"] if R[n][sp]["steps"] is not None else CAP * R[n][sp]["flops_step"] for sp in PAIRS])
    ms = MS["aux"] if n.startswith(("key", "rand")) else MS["base"]
    wc = np.mean([(R[n][sp]["steps"] or CAP) * ms / 1000 for sp in PAIRS])
    lines.append(f"| {n} | " + " | ".join(cells) + f" | {conv(n)}/5 | {np.median(st) if st else float('nan'):.0f} | {rm(n):.0f} | {np.mean([R[n][sp]['final_val'] for sp in PAIRS]):.3f} | {sum(R[n][sp]['regressed'] for sp in PAIRS)}/5 | {fl:.2e} | {wc:.2f} |")
    summary["rows"][n] = dict(steps={sp: R[n][sp]["steps"] for sp in PAIRS}, converged=conv(n), rmst=rm(n), mean_flops=float(fl), mean_wallclock_s=float(wc),
                              final_val={sp: R[n][sp]["final_val"] for sp in PAIRS}, freq_final={sp: R[n][sp]["freq_final"] for sp in PAIRS})
thr = noise_floor["max_abs_diff_steps"]
comp = {"noise_floor_steps": thr}
for l in LAMBDAS:
    comp[f"key_l{l}_vs_std_T8"] = dict(faster=fast(f"key_l{l}", "std_T8", thr), slower=fast("std_T8", f"key_l{l}", thr), rmst_diff=rm(f"key_l{l}") - rm("std_T8"))
    comp[f"rand_l{l}_vs_std_T8"] = dict(faster=fast(f"rand_l{l}", "std_T8", thr), slower=fast("std_T8", f"rand_l{l}", thr), rmst_diff=rm(f"rand_l{l}") - rm("std_T8"))
    comp[f"key_l{l}_vs_rand_l{l}"] = dict(key_faster=fast(f"key_l{l}", f"rand_l{l}", thr), rand_faster=fast(f"rand_l{l}", f"key_l{l}", thr), rmst_diff=rm(f"key_l{l}") - rm(f"rand_l{l}"))
comp[f"key_frozen_vs_tonly_T16"] = dict(key_faster=fast(f"key_l{sel}", "tonly_T16", thr), tonly_faster=fast("tonly_T16", f"key_l{sel}", thr), rmst_diff=rm(f"key_l{sel}") - rm("tonly_T16"))
summary["comparisons"] = comp
lines += ["", f"Noise floor (T=8 baseline vs 3 replicates with 3e-6 logit noise): max |difference| = {thr} steps, median {noise_floor['median_abs_diff_steps']:.0f}; per pair range {noise_floor['per_pair_range']}.",
          f"Frozen lambda by the pre-specified rule (lowest key RMST): **{sel}**.", "", "Counts of pairs (of 5) faster by more than the noise floor:", ""]
for k, v in comp.items():
    if k != "noise_floor_steps":
        lines.append(f"- {k}: {v}")

# gradient balance along the trajectory (lambda = 100 runs): ||lambda g_aux|| / ||g_kd|| at saved checkpoints
dev = "cuda"
traj = {}
for sp in PAIRS:
    c, seed = sp.split(":"); seed = int(seed)
    cfg0 = load_config("configs/student_kd.yaml", [f"data.split_seed={SPLIT[c]}"])
    data, _ = build_dataset(cfg0.data, dev); xtr, ytr = data["train"]
    for kind in ("key", "rand"):
        run = f"results/phase3e/runs/{c}_{seed}/{kind}_l100"
        a = torch.load(f"results/phase3e/aux/{c}_key.pt" if kind == "key" else f"results/phase3e/aux/{c}_{seed}_rand.pt")
        aux = FreqAux(a["Phi"], a["C_T"], a["norm"], a["freqs"]).to(dev)
        lam = 100.0 if kind == "key" else 100.0 * prep["per_pair"][sp]["key"]["grad_norm"] / prep["per_pair"][sp]["rand"]["grad_norm"]
        tl = torch.load(f"results/phase3a/step2/ls_logits_{c}.pt", map_location=dev) if False else None
        from src.train import load_teacher
        teacher, _ = load_teacher({"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}[c], dev)
        with torch.no_grad():
            tl = teacher(xtr)
        out = []
        for s in [x for x in checkpoint_steps(run) if x in (0, 5, 10, 25, 50, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000)]:
            m = load_model(run, s, dev, run_config(run)); m.train()
            lg = m(xtr)
            gk = torch.cat([g.reshape(-1).double() for g in torch.autograd.grad(kd_loss(lg, tl, ytr, 0.5, 8.0)[0], list(m.parameters()), retain_graph=True)])
            lg2 = m(xtr)
            fl = frequency_loss(lg2, aux)
            gf = torch.cat([g.reshape(-1).double() for g in torch.autograd.grad(fl, list(m.parameters()))])
            out.append(dict(step=s, ratio=float(lam * gf.norm() / gk.norm()), freq_loss=float(fl)))
        traj[f"{sp}/{kind}"] = out
summary["gradient_balance_lambda100"] = traj
json.dump(summary, open("results/phase3e/pilot_summary.json", "w"), indent=1)
lines += ["", "Gradient balance ||lambda g_aux|| / ||g_KD|| (lambda = 100 runs; random control uses its gradient-matched lambda), median over pairs at selected steps:", "",
          "| step | key | random control |", "|---|---|---|"]
for s in (0, 10, 500, 1000, 2000):
    def med(kind):
        v = [x["ratio"] for sp in PAIRS for x in traj[f"{sp}/{kind}"] if x["step"] == s]
        return f"{np.median(v):.3f}" if v else "n/a"
    lines.append(f"| {s} | {med('key')} | {med('rand')} |")
open("results/phase3e/pilot_summary.md", "w").write("\n".join(lines) + "\n")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
x = np.arange(len(PAIRS)); w = 0.14
show = [("std_T8", "KD T=8"), ("tonly_T16", "teacher-only T_t=16"), ("key_l100", "T=8 + key align λ=100"), ("key_l300", "key λ=300"), ("rand_l100", "T=8 + random align (matched)")]
for i, (n, lab) in enumerate(show):
    ax[0].bar(x + (i - 2) * w, [R[n][sp]["steps"] or CAP for sp in PAIRS], w, label=lab)
ax[0].set_yscale("log"); ax[0].set_xticks(x); ax[0].set_xticklabels(PAIRS); ax[0].set_ylabel("steps to sustained 95% val acc (NC = 30,000)"); ax[0].legend(fontsize=7); ax[0].set_title("Pilot (exploratory, 5 pairs)")
for sp in PAIRS:
    ax[1].plot([r["step"] for r in traj[f"{sp}/key"]], [r["ratio"] for r in traj[f"{sp}/key"]], "o-", label=f"{sp} key", alpha=.7)
    ax[1].plot([r["step"] for r in traj[f"{sp}/rand"]], [r["ratio"] for r in traj[f"{sp}/rand"]], "x--", color="gray", alpha=.5)
ax[1].set_xscale("symlog"); ax[1].set_yscale("log"); ax[1].set_xlabel("step"); ax[1].set_ylabel("‖λ g_freq‖ / ‖g_KD‖"); ax[1].set_title("Auxiliary/KD gradient balance (gray = random control)"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig("results/phase3e/pilot.png", dpi=110)
print("\n".join(lines))
