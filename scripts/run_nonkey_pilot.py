"""Dominance-triggered non-key logit penalty for T=8 KD students: pilot on the five Phase 3A pilot pairs (exploratory).
Intervention (src/nonkey.py): conventional KD at T = 8 (alpha 0.5); every 25 steps the student's own key set and key-frequency
dominance are measured on the full input grid (outputs/activations only, no labels; counted as training FLOPs); at the
first check with dominance >= 0.90 (the Phase 2 'dominate' threshold) the student's own key set is frozen and
loss += lambda * mean squared non-key logit (training rows) is switched on for the rest of training.

Conditions per pair (same teacher, split, initialization, optimizer, dense evaluation and early-stop rule as the
Phase 3A / 3E runs):
  kd_T8           baseline KD T = 8 (logs the own-set dominance it would have triggered on)
  dyn_l<lambda>   the intervention, lambda in LAMBDAS
  static_l<lam>   static control: the same penalty from step 0 on the teacher's key set (no trigger)
Every run logs own-set dominance at each evaluation (log_dominance; evaluation cost, not charged).

Teachers are trained first if missing (configs/teacher.yaml; A: split 0 / init 0, B: split 1 / init 1, C: split 2 /
init 2, 30,000 steps, the Phase 1 recipe). A fresh machine re-trains them, so absolute step counts can differ from the
earlier RTX 5090 runs; compare conditions within this run only (the baseline is re-run here).

Usage: python scripts/run_nonkey_pilot.py [--teachers-only] [--lambdas 1 3 10 30] [--override k=v ...] [A:100 ...]
Then:  python scripts/analyze_nonkey_pilot.py"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.config import load_config
from src.train import train

PAIRS = ["A:100", "A:104", "A:103", "B:102", "C:105"]
LAMBDAS = [1.0, 3.0, 10.0, 30.0]
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
SPLIT = {"A": 0, "B": 1, "C": 2}
ROOT = "results/nonkey_pilot"
OVERRIDE = []


def conditions(lambdas):
    c = {"kd_T8": []}
    for l in lambdas:
        c[f"dyn_l{l:g}"] = [f"train.nonkey_lambda={l}", "train.nonkey_trigger=dominance", "train.nonkey_threshold=0.9",
                            "train.nonkey_sustain=1", "train.nonkey_check_every=25", "train.nonkey_keys=own"]
    for l in lambdas:
        c[f"static_l{l:g}"] = [f"train.nonkey_lambda={l}", "train.nonkey_trigger=step", "train.nonkey_switch_step=0",
                               "train.nonkey_keys=teacher"]
    return c


def ensure_teacher(c):
    d = TEACHER[c]
    if os.path.exists(f"{d}/summary.json"):
        return
    s = SPLIT[c]
    cfg = load_config("configs/teacher.yaml", [f"train.run_dir={d}", f"data.split_seed={s}", f"model.init_seed={s}", f"train.seed={s}", *OVERRIDE])
    _, _, summ = train(cfg)
    print(f"teacher {c}: converged at {summ['first_sustained_step_by_window']}, final val acc {summ['final']['val_acc']:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="*", default=PAIRS)
    ap.add_argument("--lambdas", type=float, nargs="+", default=LAMBDAS)
    ap.add_argument("--teachers-only", action="store_true")
    ap.add_argument("--override", nargs="*", default=[], help="extra section.key=value applied to every run (teachers too), e.g. for a smoke test")
    a = ap.parse_args()
    OVERRIDE = a.override
    print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", flush=True)
    for c in sorted({p.split(":")[0] for p in a.pairs}):
        ensure_teacher(c)
    if a.teachers_only:
        sys.exit()
    os.makedirs(ROOT, exist_ok=True)
    with open(f"{ROOT}/protocol.json", "w") as f:
        json.dump({"pairs": a.pairs, "lambdas": a.lambdas, "conditions": conditions(a.lambdas)}, f, indent=1)
    for spec in a.pairs:
        c, seed = spec.split(":"); seed = int(seed)
        base = f"{ROOT}/{c}_{seed}"
        for name, extra in conditions(a.lambdas).items():
            run = f"{base}/{name}"
            if os.path.exists(f"{run}/summary.json"):
                continue
            ov = [f"model.init_seed={seed}", f"train.seed={seed}", f"data.split_seed={SPLIT[c]}", f"train.run_dir={run}",
                  f"train.init_path={base}/init.pt", f"train.teacher_run_dir={TEACHER[c]}", "train.kd_temperature=8.0",
                  "train.kd_teacher_temperature=0.0", "train.kd_alpha=0.5", "train.kd_weight=1.0", "train.eval_dense_until=1000",
                  "train.eval_dense_every=25", "train.early_stop_after=3000", "train.log_dominance=true", *extra, *OVERRIDE]
            _, _, summ = train(load_config("configs/student_kd.yaml", ov))
            init_a, init_b = torch.load(f"{run}/init.pt")["model"], torch.load(f"{base}/init.pt")["model"]
            assert all(torch.equal(init_a[k], init_b[k]) for k in init_a), f"{spec}/{name}: initialization differs"
            cost = summ["cost"]
            print(spec, name, "converged at", summ["first_sustained_step_by_window"], "horizon", summ["horizon_steps"],
                  "val", round(summ["final"]["val_acc"], 4), "switch", cost.get("nonkey_switch_step"), "freqs", cost.get("nonkey_freqs"),
                  "grad ratio", None if "nonkey_logit_grad_ratio" not in cost else round(cost["nonkey_logit_grad_ratio"], 3), flush=True)
