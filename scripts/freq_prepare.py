"""Teacher-frequency-guided KD, preparation and diagnostics (no student training).
1. Identify each teacher's key frequencies (Phase 2 rule; asserted against the Phase 2 sets), timing the identification.
2. Cache the alignment objects for the training rows: key set per configuration, random non-key control per pilot pair
   (the SAME random sets as Phase 3A, results/phase3a/targets/<cfg>_<seed>/diagnostics.json), normalized by the key set's energy.
3. Diagnostics at the shared student initialization (T=8 KD): alignment loss value, parameter-space gradient norms, cosines,
   and the per-pair factor that gives the random control the key term's initial gradient norm.
Outputs: results/phase3e/aux/*.pt, results/phase3e/prep.json. Usage: python scripts/freq_prepare.py"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.analysis.circuits import FourierGrid, grid_forward, neuron_frequency_stats, select_key_frequencies
from src.analysis.loading import load_grid_data
from src.config import load_config
from src.data import build_dataset
from src.freq_loss import build_aux, frequency_flops_per_step, frequency_loss, frequency_setup_flops
from src.losses import kd_loss
from src.model import build_model, forward_flops
from src.train import load_teacher

PAIRS = ["A:100", "A:104", "A:103", "B:102", "C:105"]
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
SPLIT = {"A": 0, "B": 1, "C": 2}
EXPECTED = {"A": [5, 8, 44, 50], "B": [11, 16, 26], "C": [5, 10, 14, 53]}
dev = "cuda"
os.makedirs("results/phase3e/aux", exist_ok=True)
sync = torch.cuda.synchronize
prep = {"per_config": {}, "per_pair": {}}


def flat_grad(loss, model):
    g = torch.autograd.grad(loss, [p for p in model.parameters()], retain_graph=False)
    return torch.cat([x.reshape(-1).double() for x in g])


for c in "ABC":
    cfg0 = load_config("configs/student_kd.yaml", [f"data.split_seed={SPLIT[c]}"])
    data, _ = build_dataset(cfg0.data, dev); xtr = data["train"][0]
    teacher, _ = load_teacher(TEACHER[c], dev)
    grid = FourierGrid(113, dev)
    gd = load_grid_data(TEACHER[c], dev)
    sync(); t0 = time.perf_counter()
    L, acts = grid_forward(teacher, gd["tokens"], want_acts=True)
    key = select_key_frequencies(neuron_frequency_stats(acts, grid)[0])
    sync(); t_ident = time.perf_counter() - t0
    assert key == EXPECTED[c], (c, key)
    with torch.no_grad():
        tl = teacher(xtr)                                                    # identical call to the KD cache in train.py
    m, n, p = 2 * len(key), len(xtr), 113
    aux = build_aux(grid, key, xtr, tl)
    torch.save(dict(Phi=aux.Phi.cpu(), C_T=aux.C_T.cpu(), norm=aux.norm, freqs=aux.freqs), f"results/phase3e/aux/{c}_key.pt")
    ev = torch.linalg.eigvalsh(aux.Phi @ aux.Phi.T)
    # identification cost: one full-grid teacher forward + the neuron-frequency FFT einsum (2 * p^2 * p * d_mlp * 2 contractions, analytic)
    d_mlp = acts.shape[1]
    ident_flops = forward_flops(teacher, p * p) + 2 * 2 * p ** 3 * d_mlp + 2 * 2 * p ** 3 * d_mlp
    prep["per_config"][c] = dict(key=key, n_train=n, identification_s=t_ident, identification_flops=ident_flops,
                                 setup_flops=frequency_setup_flops(m, n, p), per_step_flops=frequency_flops_per_step(m, n, p),
                                 phi_gram_eig_min=float(ev.min()), phi_gram_eig_max=float(ev.max()), key_energy=aux.norm,
                                 key_energy_fraction_of_centered_teacher=float(aux.norm / ((tl.double() - tl.double().mean(-1, keepdim=True)).pow(2).sum())),
                                 teacher_train_flops=json.load(open(f"{TEACHER[c]}/summary.json"))["final"]["train_flops"])
    for spec in [x for x in PAIRS if x.startswith(c)]:
        seed = int(spec.split(":")[1])
        rand = json.load(open(f"results/phase3a/targets/{c}_{seed}/diagnostics.json"))["rand_freqs"]
        raux = build_aux(grid, rand, xtr, tl, norm=aux.norm)
        torch.save(dict(Phi=raux.Phi.cpu(), C_T=raux.C_T.cpu(), norm=raux.norm, freqs=raux.freqs), f"results/phase3e/aux/{c}_{seed}_rand.pt")
        # diagnostics at the shared init
        model = build_model(cfg0.model, 113).to(dev)
        model.load_state_dict(torch.load(f"{ROOT[c]}/seed_{seed}/init.pt", map_location=dev)["model"])
        lg = model(xtr)
        kd, ce, kl = kd_loss(lg, tl, data["train"][1], 0.5, 8.0)
        gk = flat_grad(kd, model)
        out = dict(rand_freqs=rand, kd_loss_init=float(kd), kd_grad_norm=float(gk.norm()))
        for name, a in (("key", aux), ("rand", raux)):
            lg = model(xtr)
            fl = frequency_loss(lg, a)
            g = flat_grad(fl, model)
            out[name] = dict(loss_init=float(fl), grad_norm=float(g.norm()), cos_with_kd=float(g @ gk / (g.norm() * gk.norm())))
        out["rand_to_key_grad_ratio"] = out["rand"]["grad_norm"] / out["key"]["grad_norm"]
        prep["per_pair"][spec] = out
        print(spec, json.dumps({k: v for k, v in out.items() if k != "rand_freqs"}))
json.dump(prep, open("results/phase3e/prep.json", "w"), indent=1)
for c, v in prep["per_config"].items():
    print(c, {k: v[k] for k in ("key", "identification_s", "identification_flops", "phi_gram_eig_min", "phi_gram_eig_max", "key_energy_fraction_of_centered_teacher")})
