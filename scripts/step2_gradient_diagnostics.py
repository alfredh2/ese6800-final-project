"""Initial-gradient diagnostics for every Step-2 condition (parameter-space, at the pair's saved student initialization, full training batch).
Reports gradient norms of the KD term / CE term / total, cosine of the KD term and of the total with the supervised CE gradient, and
the cosine between the KD gradients of different conditions' totals. Outputs results/phase3a/step2/gradient_diagnostics.json.
Usage: python scripts/step2_gradient_diagnostics.py"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn.functional as F
from src.analysis.kd_conditions import ALPHA
from src.config import load_config
from src.data import build_dataset
from src.losses import ce_loss, kd_loss
from src.model import build_model
from src.train import load_teacher

PAIRS = ["A:100", "A:104", "A:103", "B:102", "C:105"]
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
SPLIT = {"A": 0, "B": 1, "C": 2}
dev = "cuda"
res = {}
for spec in PAIRS:
    c, seed = spec.split(":"); seed = int(seed)
    cfg = load_config("configs/student_kd.yaml", [f"model.init_seed={seed}", f"data.split_seed={SPLIT[c]}"])
    data, _ = build_dataset(cfg.data, dev); xtr, ytr = data["train"]
    teacher, _ = load_teacher(TEACHER[c], dev)
    with torch.no_grad():
        t = teacher(xtr)
    conds = json.load(open(f"results/phase3a/step2/conditions_{c}.json"))
    ls_t = torch.load(f"results/phase3a/step2/ls_logits_{c}.pt").to(dev)
    m = build_model(cfg.model, cfg.data.p).to(dev)
    m.load_state_dict(torch.load(f"{ROOT[c]}/seed_{seed}/init.pt", map_location=dev)["model"])
    params = [p for p in m.parameters()]
    flat = lambda gs: torch.cat([g.flatten() for g in gs])
    logits = m(xtr)
    g_sup = flat(torch.autograd.grad(ce_loss(logits, ytr), params, retain_graph=True))         # supervised CE gradient
    out = {"supervised_ce_grad_norm": g_sup.norm().item(), "conditions": {}}
    for name, cd in conds.items():
        tl = ls_t if cd["family"] == "ls" else t
        _, ce, kl = kd_loss(logits, tl, ytr, ALPHA, cd["kd_temperature"], teacher_temperature=cd["kd_teacher_temperature"] or None, kd_weight=cd["kd_weight"])
        kd_term = ALPHA * cd["kd_weight"] * cd["kd_temperature"] ** 2 * kl; ce_term = (1 - ALPHA) * ce
        g_kd = flat(torch.autograd.grad(kd_term, params, retain_graph=True)); g_ce = flat(torch.autograd.grad(ce_term, params, retain_graph=True)); g_tot = g_kd + g_ce
        cos = lambda a, b: (a @ b / (a.norm() * b.norm()).clamp_min(1e-30)).item()
        out["conditions"][name] = dict(kd_term_grad_norm=g_kd.norm().item(), ce_term_grad_norm=g_ce.norm().item(), total_grad_norm=g_tot.norm().item(),
                                       total_over_supervised_norm=(g_tot.norm() / g_sup.norm()).item(), cos_kd_term_vs_supervised_ce=cos(g_kd, g_sup),
                                       cos_total_vs_supervised_ce=cos(g_tot, g_sup), kd_term_loss=kd_term.item(), ce_term_loss=ce_term.item(), kl=kl.item(),
                                       _gtot=None)
        out["conditions"][name].pop("_gtot")
        res.setdefault("_tot", {})[(spec, name)] = g_tot.cpu()
    res[spec] = out
# pairwise cosine of total gradients between conditions with the standard T=2 target and the soft pilot-equivalent target
for spec in PAIRS:
    tot = res["_tot"]
    a, b = tot[(spec, "std_T2")], tot[(spec, "pilot_equiv")]
    res[spec]["cos_total_std2_vs_pilot_equiv"] = (a @ b / (a.norm() * b.norm())).item()
res.pop("_tot")
json.dump(res, open("results/phase3a/step2/gradient_diagnostics.json", "w"), indent=1)
for spec in PAIRS:
    cs = res[spec]["conditions"]
    print(spec, "sup |g|=%.4f" % res[spec]["supervised_ce_grad_norm"], {n: (round(cs[n]["total_over_supervised_norm"], 2), round(cs[n]["cos_total_vs_supervised_ce"], 2)) for n in ("std_T2", "std_T16", "tonly_T16", "pilot_equiv", "gc_std2_matchsoft", "gc_tonly16_matchstd", "ls_matched_tonly16")})
