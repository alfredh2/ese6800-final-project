"""Build frozen Fourier-filtered teacher targets (training rows) and their diagnostics for pilot pairs.
Usage: python scripts/build_teacher_targets.py A:100 A:104 ..."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.analysis.circuits import FourierGrid, grid_forward, neuron_frequency_stats, select_key_frequencies
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model
from src.analysis.targets import build_variants, filter_flops, random_nonkey_set, target_diagnostics
from src.model import forward_flops

TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
EXPECTED = {"A": [5, 8, 44, 50], "B": [11, 16, 26], "C": [5, 10, 14, 53]}   # Phase 2 teacher key sets
OFFSET = {"A": 0, "B": 1000, "C": 2000}
T = 2.0
dev = "cuda"


def sync():
    torch.cuda.synchronize()


for spec in sys.argv[1:]:
    cfg, seed = spec.split(":"); seed = int(seed)
    run = TEACHER[cfg]
    data = load_grid_data(run, dev); grid = FourierGrid(data["p"], dev)
    teacher = load_model(run, checkpoint_steps(run)[-1], dev)
    sync(); t0 = time.perf_counter()
    L, acts = grid_forward(teacher, data["tokens"], want_acts=True)
    sync(); t_fwd = time.perf_counter() - t0
    best, _ = neuron_frequency_stats(acts, grid)
    key = select_key_frequencies(best)
    assert key == EXPECTED[cfg], (cfg, key)
    rand_seed = 5000 + OFFSET[cfg] + seed
    rand = random_nonkey_set(key, data["p"], rand_seed)
    idx_tr, idx_val, y = data["train"], data["val"], data["labels"]
    sync(); t0 = time.perf_counter()
    variants, scales = build_variants(L, grid, key, rand, idx_tr, T, labels=y)
    sync(); t_variants = time.perf_counter() - t0
    out = f"results/phase3a/targets/{cfg}_{seed}"
    os.makedirs(out, exist_ok=True)
    proj_flops = {"full": 0, "key_only": filter_flops(data["p"], len(key)), "key_removed": filter_flops(data["p"], len(key)),
                  "rand_removed": filter_flops(data["p"], len(rand)), "rand_only": filter_flops(data["p"], len(rand)),
                  "scaled_to_key_removed": filter_flops(data["p"], len(key)), "scaled_to_key_only": filter_flops(data["p"], len(key)), "onehot_matched_full": 0}
    diag = {}
    for name, V in variants.items():
        # one-hot control derives from the training labels only; its construction needs no teacher forward at all
        diag[name] = dict(train=target_diagnostics(V, L, y, idx_tr, T), val=target_diagnostics(V, L, y, idx_val, T))
        torch.save(V[idx_tr].float().cpu(), f"{out}/{name}.pt")
        json.dump(dict(variant=name, config=cfg, pair_seed=seed, key_freqs=key, rand_freqs=rand, rand_seed=rand_seed, T=T,
                       scale=scales.get(name), build_s=t_fwd + t_variants / len(variants),   # grid forward + equal share of variant construction
                       build_flops=forward_flops(teacher, data["p"] ** 2) + proj_flops[name], projection_flops=proj_flops[name],
                       grid_forward_flops=forward_flops(teacher, data["p"] ** 2), grid_forward_s=t_fwd), open(f"{out}/{name}.json", "w"), indent=1)
    json.dump(dict(config=cfg, pair_seed=seed, key_freqs=key, rand_freqs=rand, scales=scales, diagnostics=diag), open(f"{out}/diagnostics.json", "w"), indent=1)
    print(f"{cfg}/{seed}: key {key} rand {rand} scales {scales}")
