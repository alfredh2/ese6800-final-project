"""Step 1 audit: are the original cached-logit KD pipeline and the new full-grid target pipeline equivalent?
Fast element-wise / gradient / optimizer-step / trajectory comparisons for one pair (default A:104).
Writes results/phase3a/audit/fast_checks.json.  Usage: python scripts/audit_kd_pipelines.py [A:104]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from src.analysis.circuits import FourierGrid, grid_forward
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model
from src.config import load_config
from src.data import build_dataset
from src.evaluate import evaluate
from src.losses import kd_loss
from src.model import build_model
from src.train import load_teacher

spec = (sys.argv[1] if len(sys.argv) > 1 else "A:104")
cfg_name, seed = spec.split(":"); seed = int(seed)
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}[cfg_name]
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}[cfg_name]
SPLIT = {"A": 0, "B": 1, "C": 2}[cfg_name]
dev = "cuda"
out = {"pair": spec}
os.makedirs("results/phase3a/audit", exist_ok=True)

cfg = load_config("configs/student_kd.yaml", [f"model.init_seed={seed}", f"train.seed={seed}", f"data.split_seed={SPLIT}", f"train.teacher_run_dir={TEACHER}"])
data, split = build_dataset(cfg.data, dev)
xtr, ytr = data["train"]; xva, yva = data["val"]

# ---------------------------------------------------------------- 1. logits: original path vs new full-grid path
teacher, tcfg = load_teacher(TEACHER, dev)                       # original pipeline's loader
torch.manual_seed(0)
with torch.no_grad():
    t_orig = teacher(xtr)                                         # original: forward over the 3,830 training rows, float32
    t_orig_chunked = torch.cat([teacher(xtr[i:i + 500]) for i in range(0, len(xtr), 500)])
    teacher.train(); t_trainmode = teacher(xtr); teacher.eval()
g = load_grid_data(TEACHER, dev); grid_model = load_model(TEACHER, checkpoint_steps(TEACHER)[-1], dev)
L_grid = grid_forward(grid_model, g["tokens"])                    # new pipeline: grid forward in 16,384-row chunks, float64 cast
t_grid = L_grid[g["train"]].float()                               # then the training rows
t_saved = torch.load(f"results/phase3a/targets/{cfg_name}_{seed}/full.pt").to(dev)   # what the full_grid runs actually consumed


def cmp(a, b):
    d = (a.double() - b.double()).abs()
    rel = d / b.double().abs().clamp_min(1e-3)
    return dict(max_abs=d.max().item(), rms=d.pow(2).mean().sqrt().item(), max_rel=rel.max().item(), frac_bitwise_equal=(a == b).double().mean().item(),
                argmax_equal=bool((a.argmax(1) == b.argmax(1)).all()))


out["logits"] = {"orig_vs_saved_full_pt": cmp(t_orig, t_saved), "orig_vs_recomputed_grid": cmp(t_orig, t_grid), "saved_vs_recomputed_grid": cmp(t_saved, t_grid),
                 "orig_vs_orig_batched_500": cmp(t_orig, t_orig_chunked), "orig_eval_vs_train_mode": cmp(t_orig, t_trainmode),
                 "logit_abs_max": t_orig.abs().max().item(), "float32_eps": float(torch.finfo(torch.float32).eps),
                 "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32), "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)}
# ordering / labels
idx = g["train"]
out["ordering"] = {"train_rows_sorted": bool((idx[1:] > idx[:-1]).all()), "tokens_equal": bool(torch.equal(g["tokens"][idx], xtr)),
                   "labels_equal": bool(torch.equal(g["labels"][idx], ytr)), "grid_row_is_a_times_p_plus_b": bool(((xtr[:, 0] * 113 + xtr[:, 1]) == idx).all())}
# checkpoint loading
sd_a, sd_b = teacher.state_dict(), grid_model.state_dict()
out["checkpoint"] = {"weights_bitwise_equal": all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a), "same_checkpoint_step": checkpoint_steps(TEACHER)[-1],
                     "dtype": str(next(teacher.parameters()).dtype), "requires_grad_off": not any(p.requires_grad for p in teacher.parameters()),
                     "eval_mode": not teacher.training, "no_dropout_or_norm_layers": not any(isinstance(m, (torch.nn.Dropout, torch.nn.LayerNorm, torch.nn.BatchNorm1d)) for m in teacher.modules())}


# ---------------------------------------------------------------- 2. loss, gradients, one optimizer step from the identical initialization
def fresh_student():
    m = build_model(cfg.model, cfg.data.p).to(dev)
    m.load_state_dict(torch.load(f"{ROOT}/seed_{seed}/init.pt", map_location=dev)["model"])
    return m


tc = cfg.train
res = {}
grads, losses, params_after = {}, {}, {}
for name, tl in (("orig", t_orig), ("saved", t_saved)):
    m = fresh_student(); opt = torch.optim.AdamW(m.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=tc.betas)
    loss, ce, kl = kd_loss(m(xtr), tl, ytr, tc.kd_alpha, tc.kd_temperature)
    opt.zero_grad(); loss.backward()
    grads[name] = torch.cat([p.grad.flatten() for p in m.parameters()]).clone(); losses[name] = (loss.item(), ce.item(), kl.item())
    opt.step()
    params_after[name] = torch.cat([p.detach().flatten() for p in m.parameters()]).clone()
gd = (grads["orig"] - grads["saved"]).abs()
out["step1"] = {"loss_orig": losses["orig"], "loss_saved": losses["saved"], "abs_loss_diff": abs(losses["orig"][0] - losses["saved"][0]),
                "grad_norm": grads["orig"].norm().item(), "grad_max_abs_diff": gd.max().item(), "grad_rel_l2_diff": (gd.norm() / grads["orig"].norm()).item(),
                "param_max_abs_diff_after_one_adamw_step": (params_after["orig"] - params_after["saved"]).abs().max().item()}
# objective identity: same function, same constants
out["objective"] = {"alpha": tc.kd_alpha, "T": tc.kd_temperature, "weighting": "alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * CE, float64 losses, batchmean",
                    "both_paths_call": "src.losses.kd_loss(model(xb), teacher_logits_train_rows, labels, alpha, T)", "effective_T2_factor": tc.kd_temperature ** 2}

# ---------------------------------------------------------------- 3. trajectory divergence from identical init (full-batch, same optimizer as train())
steps_total, every = 6000, 100
trajs = {}
for name, tl in (("orig", t_orig), ("orig_repeat", t_orig), ("saved", t_saved)):
    m = fresh_student(); opt = torch.optim.AdamW(m.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=tc.betas)
    snaps = {}
    for step in range(1, steps_total + 1):
        loss, _, _ = kd_loss(m(xtr), tl, ytr, tc.kd_alpha, tc.kd_temperature)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % every == 0:
            snaps[step] = (torch.cat([p.detach().flatten() for p in m.parameters()]).clone(), evaluate(m, xva, yva)[1])
    trajs[name] = snaps
div = []
for step in trajs["orig"]:
    div.append(dict(step=step, orig_vs_orig_repeat=(trajs["orig"][step][0] - trajs["orig_repeat"][step][0]).abs().max().item(),
                    orig_vs_saved=(trajs["orig"][step][0] - trajs["saved"][step][0]).abs().max().item(),
                    val_acc_orig=trajs["orig"][step][1], val_acc_saved=trajs["saved"][step][1]))
out["trajectory"] = div
json.dump(out, open("results/phase3a/audit/fast_checks.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "trajectory"}, indent=1))
print("param divergence orig vs saved at steps 100/1000/3000/6000:", [round(d["orig_vs_saved"], 8) for d in div if d["step"] in (100, 1000, 3000, 6000)])
print("orig vs orig_repeat (bitwise determinism):", max(d["orig_vs_orig_repeat"] for d in div))
