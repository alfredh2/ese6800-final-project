"""Fourier analysis and training-efficiency numbers of the modular-addition runs (report section 3.1, Figs. 1 and 4).

  python modular_addition/analyze.py

Reads the runs of run.py in results/modular_addition/ and writes results/modular_addition/analysis.json (the input of
figures.py), printing the numbers quoted in the report:
  teachers    key frequencies (the distinct best frequencies of the MLP neurons on the full input grid) and the share
              of the teacher's centred logit energy on the full grid that lies in their (a + b) Fourier components
  Fig. 1      the first teacher (teacher_seed0): embedding spectrum; validation accuracy intact, with the key frequencies removed from the
              embedding, with random non-key sets of the same size removed (mean of 100), and with only the key
              frequencies kept
  recall      for each supervised / KD (T = 2) student pair: the student's own key frequencies S and its recall of
              the teacher's set T, |S & T| / |T|, and excess recall = recall - |S| / 56 (the recall of a random set)
  Fig. 4      student FLOPs to convergence (first step of >= 400 steps at >= 95% validation accuracy) for the
              frequency-loss pairs; wall-clock = steps x per-step time, measured here with nothing else running
              (5 repetitions of 400 steps of KD T = 8 with and without the frequency loss, median)."""
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
from src.analysis.circuits import FourierGrid, ablation_report, grid_forward, key_frequencies
from src.analysis.fourier import embedding_spectrum
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model, run_config
from src.data import build_dataset
from src.freq_loss import FreqAux, center, frequency_loss
from src.losses import kd_loss
from src.metrics import first_sustained_by_window
from src.model import build_model

OUT = "results/modular_addition"
CONDITIONS = ["kd_T8", "kd_T8_key", "kd_T8_random", "teacher_only"]   # Fig. 4
dev = "cuda" if torch.cuda.is_available() else "cpu"


def final_model(run):
    return load_model(run, checkpoint_steps(run)[-1], dev)


def teacher_stats(run):
    m, p = final_model(run), run_config(run).data.p
    key = key_frequencies(m, p)
    grid = FourierGrid(p, dev)
    t = center(grid_forward(m, load_grid_data(run, dev)["tokens"]))
    return dict(key=key, key_logit_energy_fraction=float(grid.project(t, key).pow(2).sum() / t.pow(2).sum()))


def fig1(run, key, n_random=100):
    m, data = final_model(run), load_grid_data(run, dev)
    grid = FourierGrid(data["p"], dev)
    rep = ablation_report(m, data, grid, key, n_random=n_random)
    e = rep["embed"]
    return dict(key=key, embedding_spectrum=embedding_spectrum(m.W_E.data[:data["p"]].double(), grid.basis)["frac"].tolist(),
                val_acc=dict(intact=rep["baseline"]["val_acc"], remove_key=e["key_all"]["val_acc"],
                             remove_random=e["random_nonkey"]["val_acc"]["mean"], keep_only_key=e["keep_only_key_plus_dc"]["val_acc"]))


def convergence(run):
    rows = [json.loads(l) for l in open(os.path.join(run, "metrics.jsonl"))]
    steps = first_sustained_by_window([r["step"] for r in rows], [r["val_acc"] for r in rows], 0.95)
    return steps, rows[-1]["train_flops"] / rows[-1]["step"], rows[-1]["step"]


def benchmark(aux_path, reps=5, steps=400, warmup=50):
    """Median ms per training step of a T = 8 KD student without and with the frequency loss."""
    teacher_run = run_config(os.path.dirname(aux_path)).train.teacher_run_dir
    cfg = run_config(teacher_run)
    data, _ = build_dataset(cfg.data, dev)
    xtr, ytr = data["train"]
    with torch.no_grad():
        tl = final_model(teacher_run)(xtr)
    a = torch.load(aux_path)
    aux = FreqAux(a["Phi"], a["C_T"], a["norm"], a["freqs"]).to(dev)
    student_cfg = run_config(os.path.dirname(aux_path)).model
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    res = {}
    for name, lam in (("kd_T8", 0.0), ("kd_T8_key", 100.0)):
        ts = []
        for _ in range(reps):
            model = build_model(student_cfg, cfg.data.p).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
            for i in range(warmup + steps):
                if i == warmup:
                    sync(); t0 = time.perf_counter()
                lg = model(xtr)
                loss = kd_loss(lg, tl, ytr, 0.5, 8.0)[0]
                if lam:
                    loss = loss + lam * frequency_loss(lg, aux)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sync(); ts.append((time.perf_counter() - t0) / steps)
        res[name] = 1000 * float(np.median(ts))
    return res


def report(A):
    """Print the report's numbers from analysis.json contents (also used by figures.py)."""
    print("teacher key frequencies:", {t: v["key"] for t, v in A["teachers"].items()})
    print("share of teacher logit energy in its key frequencies:",
          ", ".join(f"{v['key_logit_energy_fraction']:.3f}" for v in A["teachers"].values()))
    f = A["fig1"]["val_acc"]
    print(f"Fig. 1 (teacher_seed0) validation accuracy: intact {f['intact']:.3f}, key frequencies removed "
          f"{f['remove_key']:.3f}, random non-key removed {f['remove_random']:.3f}, only key kept {f['keep_only_key']:.3f}")
    by_t = {}
    for pair, v in A["recall"].items():
        by_t.setdefault(pair.split("_")[0], []).append(v)
    for cond in ("kd", "supervised"):
        means = [np.mean([v[cond]["recall"] for v in vs]) for vs in by_t.values()]
        print(f"recall of the teacher's key frequencies, {cond}: mean per teacher " + ", ".join(f"{m:.3f}" for m in means))
    n = sum(v["kd"]["excess_recall"] > v["supervised"]["excess_recall"] for v in A["recall"].values())
    print(f"KD excess recall > supervised in {n}/{len(A['recall'])} pairs")
    E = A["efficiency"]
    for c, v in E["conditions"].items():
        print(f"Fig. 4 {c:<13} steps " + " ".join(f"{s}" for s in v["steps"].values()) +
              f"; mean FLOPs {v['mean_flops']:.3e}, mean wall-clock {v['mean_wallclock_s']:.3f} s")
    k, b = E["conditions"]["kd_T8_key"], E["conditions"]["kd_T8"]
    print(f"key-frequency loss vs KD T=8: {k['mean_flops'] / b['mean_flops'] - 1:+.1%} FLOPs, "
          f"{k['mean_wallclock_s'] / b['mean_wallclock_s'] - 1:+.1%} wall-clock")


if __name__ == "__main__":
    teachers = sorted(glob.glob(f"{OUT}/teacher_seed*"), key=lambda d: int(d.rsplit("seed", 1)[1]))
    A = {"teachers": {}}
    for run in teachers:
        A["teachers"][run.rsplit("seed", 1)[1]] = teacher_stats(run)
    A["fig1"] = fig1(teachers[0], A["teachers"][teachers[0].rsplit("seed", 1)[1]]["key"])

    A["recall"] = {}
    for sup in sorted(glob.glob(f"{OUT}/students/*_supervised")):
        pair = os.path.basename(sup)[:-len("_supervised")]   # t<teacher seed>_s<student seed>
        T = A["teachers"][re.match(r"t(\d+)_s\d+", pair).group(1)]["key"]
        A["recall"][pair] = {}
        for cond, run in (("supervised", sup), ("kd", sup[:-len("supervised")] + "kd")):
            S = key_frequencies(final_model(run), 113)
            r = len(set(S) & set(T)) / len(T)
            A["recall"][pair][cond] = dict(key=S, recall=r, excess_recall=r - len(S) / 56)

    pairs = sorted({os.path.basename(d)[:-len("_kd_T8_key")] for d in glob.glob(f"{OUT}/students/*_kd_T8_key")},
                   key=lambda s: tuple(int(x) for x in re.findall(r"\d+", s)))
    ms = benchmark(f"{OUT}/students/{pairs[0]}_kd_T8_key/freq_aux.pt")
    E = {"pairs": pairs, "ms_per_step": ms, "conditions": {}}
    for c in CONDITIONS:
        res = {p: convergence(f"{OUT}/students/{p}_{c}") for p in pairs}
        steps = {p: s for p, (s, _, _) in res.items()}
        flops = [(s if s is not None else cap) * f for s, f, cap in res.values()]
        msc = ms["kd_T8_key"] if "_key" in c or "_random" in c else ms["kd_T8"]
        wall = [(s if s is not None else cap) * msc / 1000 for s, _, cap in res.values()]
        E["conditions"][c] = dict(steps=steps, mean_flops=float(np.mean(flops)), mean_wallclock_s=float(np.mean(wall)))
    A["efficiency"] = E
    json.dump(A, open(f"{OUT}/analysis.json", "w"), indent=1)
    report(A)
    print("wrote", f"{OUT}/analysis.json")
