"""Teacher-frequency-guided KD pilot on the five Phase 3A pilot pairs (exploratory; same pairs used for the temperature screen).
Step 0 (--protocol): freeze the pilot conditions in docs/phase3e/pilot_protocol.json from results/phase3e/prep.json (init-gradient diagnostics).
Step 1 (default): train the new conditions. Baselines (supervised, std T=8, teacher-only T_t=16) are REUSED from existing runs with identical
initialization/split/optimizer/dense evaluation; they are not re-run.
Conditions (alpha = 0.5, student T = 8 for all new runs): key_l{100,300,1000}: KD + lambda * L_freq(key set);
rand_l{...}: KD + lambda_rand * L_freq(random non-key set of equal size, Phase 3A seeds), lambda_rand = lambda * ||g_key|| / ||g_rand|| at the shared
initialization (per-pair gradient matching, a deterministic diagnostic calibration, not tuned on outcomes);
noise_T8_{k}: the T=8 baseline with the teacher logits perturbed by sigma = 3e-6 (the audited rounding level), k = 0..2.
Usage: python scripts/run_freq_pilot.py [--protocol] [A:100 ...]"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

PAIRS = ["A:100", "A:104", "A:103", "B:102", "C:105"]
LAMBDAS = [100, 300, 1000]
NOISE_SIGMA, N_NOISE = 3e-6, 3
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
SPLIT = {"A": 0, "B": 1, "C": 2}
PROTO = "docs/phase3e/pilot_protocol.json"

if "--protocol" in sys.argv:
    prep = json.load(open("results/phase3e/prep.json"))
    proto = {"status": "frozen before any frequency-aligned student was trained", "pairs": PAIRS, "alpha": 0.5, "student_temperature": 8.0, "lambdas": LAMBDAS,
             "lambda_rationale": "geometric x3 grid around lambda ~ 300, where the key term's initial parameter-gradient norm is ~ the T=8 KD gradient norm",
             "initial_gradient_ratio_lambda_over_kd": {s: {str(l): l * v["key"]["grad_norm"] / v["kd_grad_norm"] for l in LAMBDAS} for s, v in prep["per_pair"].items()},
             "random_control_gradient_factor": {s: v["key"]["grad_norm"] / v["rand"]["grad_norm"] for s, v in prep["per_pair"].items()},
             "random_freqs": {s: v["rand_freqs"] for s, v in prep["per_pair"].items()},
             "reused_baselines": {"supervised": "results/<root>/seed_<s>/supervised", "std_T8": "results/phase3a/step2/runs/<pair>/std_T8", "tonly_T16": "results/phase3a/step2/runs/<pair>/tonly_T16"},
             "noise": {"sigma": NOISE_SIGMA, "draws": N_NOISE, "applies_to": "std T=8 baseline (before) and the frozen key lambda (after selection)"},
             "run": {"max_steps": 30000, "eval_dense_until": 1000, "eval_dense_every": 25, "early_stop_after": 3000, "metric": "first step starting >= 400 steps of validation accuracy >= 0.95"},
             "selection_rule": "frozen lambda = the grid value with the lowest restricted mean steps (non-converged = 30,000) of the KEY condition over the five pairs; ties -> smaller lambda",
             "promising_if": ["key RMST below std T=8 RMST by more than the T=8 noise floor (largest |difference| between the original and any noise replicate), faster in >= 4/5 pairs",
                              "key faster than the gradient-matched random control by more than the noise floor in >= 4/5 pairs",
                              "advantage not erased by the overhead (one-off identification and per-step auxiliary FLOPs)"]}
    json.dump(proto, open(PROTO, "w"), indent=1); print("wrote", PROTO); sys.exit()

from src.config import load_config
from src.train import train

prep = json.load(open("results/phase3e/prep.json"))
pairs = [a for a in sys.argv[1:] if ":" in a] or PAIRS
for spec in pairs:
    c, seed = spec.split(":"); seed = int(seed)
    base = f"results/phase3e/runs/{c}_{seed}"
    gfac = prep["per_pair"][spec]["key"]["grad_norm"] / prep["per_pair"][spec]["rand"]["grad_norm"]
    conds = {f"key_l{l}": dict(aux=f"results/phase3e/aux/{c}_key.pt", lam=l) for l in LAMBDAS}
    conds.update({f"rand_l{l}": dict(aux=f"results/phase3e/aux/{c}_{seed}_rand.pt", lam=l * gfac) for l in LAMBDAS})
    for k in range(N_NOISE):
        conds[f"noise_T8_{k}"] = dict(noise=k)
    for name, cd in conds.items():
        run = f"{base}/{name}"
        if os.path.exists(f"{run}/summary.json"):
            continue
        ov = [f"model.init_seed={seed}", f"train.seed={seed}", f"data.split_seed={SPLIT[c]}", f"train.run_dir={run}", f"train.init_path={ROOT[c]}/seed_{seed}/init.pt",
              f"train.teacher_run_dir={TEACHER[c]}", "train.kd_temperature=8.0", "train.eval_dense_until=1000", "train.eval_dense_every=25", "train.early_stop_after=3000"]
        if "noise" in cd:
            from src.data import build_dataset
            from src.train import load_teacher
            cfg0 = load_config("configs/student_kd.yaml", ov)
            data, _ = build_dataset(cfg0.data, "cuda"); teacher, _ = load_teacher(TEACHER[c], "cuda")
            with torch.no_grad():
                tl = teacher(data["train"][0])
            g = torch.Generator(device="cuda").manual_seed(1000 + cd["noise"])
            os.makedirs(f"{base}/noise_targets", exist_ok=True)
            path = f"{base}/noise_targets/noise{cd['noise']}.pt"
            torch.save((tl + NOISE_SIGMA * torch.randn(tl.shape, generator=g, device="cuda")).cpu(), path)
            ov.append(f"train.teacher_logits_path={path}")
        else:
            ov += [f"train.freq_aux_path={cd['aux']}", f"train.freq_lambda={cd['lam']}"]
        _, _, summ = train(load_config("configs/student_kd.yaml", ov))
        a = torch.load(f"{run}/init.pt")["model"]; b = torch.load(f"{ROOT[c]}/seed_{seed}/kd/init.pt")["model"]
        assert all(torch.equal(a[k], b[k]) for k in a), f"{spec}/{name}: initialization differs"
        print(spec, name, "converged at", summ["first_sustained_step_by_window"], "horizon", summ["horizon_steps"], "val acc", round(summ["final"]["val_acc"], 4),
              "freq", round(summ["final"].get("freq_loss", float("nan")), 4), flush=True)
