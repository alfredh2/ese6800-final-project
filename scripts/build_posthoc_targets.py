"""Build the post-hoc soft-matched control targets (label-only and key-only at the key-removed entropy). Additive: existing target files untouched.
Usage: python scripts/build_posthoc_targets.py A:100 ..."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.analysis.circuits import FourierGrid, grid_forward
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model
from src.analysis.targets import filter_flops, soft_matched_variants, target_diagnostics
from src.model import forward_flops

TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
for spec in sys.argv[1:]:
    cfg, seed = spec.split(":"); seed = int(seed)
    d0 = json.load(open(f"results/phase3a/targets/{cfg}_{seed}/diagnostics.json")); key = d0["key_freqs"]
    data = load_grid_data(TEACHER[cfg], "cuda"); grid = FourierGrid(data["p"], "cuda")
    teacher = load_model(TEACHER[cfg], checkpoint_steps(TEACHER[cfg])[-1], "cuda")
    torch.cuda.synchronize(); t0 = time.perf_counter()
    L = grid_forward(teacher, data["tokens"]); torch.cuda.synchronize(); t_fwd = time.perf_counter() - t0
    V, scales = soft_matched_variants(L, grid, key, data["labels"], data["train"], 2.0)
    out = f"results/phase3a/targets/{cfg}_{seed}"
    for name, X in V.items():
        d = dict(train=target_diagnostics(X, L, data["labels"], data["train"], 2.0), val=target_diagnostics(X, L, data["labels"], data["val"], 2.0))
        d0["diagnostics"][name] = d; d0["scales"][name] = scales[name]
        torch.save(X[data["train"]].float().cpu(), f"{out}/{name}.pt")
        json.dump(dict(variant=name, config=cfg, pair_seed=seed, key_freqs=key, T=2.0, scale=scales[name], posthoc=True, build_s=t_fwd,
                       build_flops=forward_flops(teacher, data["p"] ** 2) + (filter_flops(data["p"], len(key)) if "key_only" in name else 0)), open(f"{out}/{name}.json", "w"), indent=1)
    json.dump(d0, open(f"{out}/diagnostics.json", "w"), indent=1)
    x = d0["diagnostics"]["onehot_matched_key_removed"]["train"]; y = d0["diagnostics"]["key_only_matched_key_removed"]["train"]
    print(cfg, seed, "scales", {k: round(v, 3) for k, v in scales.items()}, "| onehot-soft H2", round(x["entropy_T2"], 3), "pc2", round(x["p_correct_T2"], 3), "| key-only-soft H2", round(y["entropy_T2"], 3), "pc2", round(y["p_correct_T2"], 3), "acc", y["acc"])
