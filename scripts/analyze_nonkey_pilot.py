"""Summarize scripts/run_nonkey_pilot.py: convergence (first evaluation starting >= 400 steps of validation accuracy
>= 0.95), the switch step and key set, compute to convergence, and the dominance timing of the baseline.
Usage: python scripts/analyze_nonkey_pilot.py [--root results/nonkey_pilot] [--out results/nonkey_pilot/summary.md]
RMST charges non-converged runs the 30,000-step cap. 'faster' counts pairs where a condition converged earlier than
kd_T8 on the same pair by more than --floor steps (default 450, the T=8 noise floor of the Phase 3E pilot)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.metrics import first_sustained_by_window

CAP = 30000


def load(run):
    rows = [json.loads(l) for l in open(f"{run}/metrics.jsonl")]
    s = json.load(open(f"{run}/summary.json"))
    steps, acc = [r["step"] for r in rows], [r["val_acc"] for r in rows]
    conv = first_sustained_by_window(steps, acc, 0.95)
    at = lambda k: None if conv is None else next(r[k] for r in rows if r["step"] == conv)
    dom = [(r["step"], r.get("own_dominance")) for r in rows if r.get("own_dominance") is not None]
    cross = next((st for st, d in dom if d >= 0.9), None)
    return dict(conv=conv, flops=at("train_flops"), secs=at("elapsed_s"), final_acc=rows[-1]["val_acc"], cost=s["cost"],
                dom_cross=cross, regressed=conv is not None and any(r["val_acc"] < 0.95 for r in rows if r["step"] > conv + 400))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/nonkey_pilot")
    ap.add_argument("--out", default=None)
    ap.add_argument("--floor", type=float, default=450)
    a = ap.parse_args()
    proto = json.load(open(f"{a.root}/protocol.json"))
    pairs, conds = proto["pairs"], list(proto["conditions"])
    R = {(p, c): load(f"{a.root}/{p.replace(':', '_')}/{c}") for p in pairs for c in conds
         if os.path.exists(f"{a.root}/{p.replace(':', '_')}/{c}/summary.json")}
    fmt = lambda v: "NC" if v is None else f"{v:,}"
    L = ["# Dominance-triggered non-key penalty: pilot summary (auto-generated)", "",
         "Steps to sustained 95% validation accuracy per pair; NC = not converged within 30,000 steps.", "",
         "| condition | " + " | ".join(pairs) + " | converged | RMST | faster than kd_T8 | slower than kd_T8 | mean FLOPs to conv. | regressed |",
         "|---|" + "---|" * (len(pairs) + 6)]
    out = {}
    for c in conds:
        rs = [R.get((p, c)) for p in pairs]
        if not any(rs):
            continue
        steps = [CAP if r is None or r["conv"] is None else r["conv"] for r in rs]
        base = [CAP if R.get((p, "kd_T8")) is None or R[(p, "kd_T8")]["conv"] is None else R[(p, "kd_T8")]["conv"] for p in pairs]
        faster = sum(b - s > a.floor for s, b in zip(steps, base))
        slower = sum(s - b > a.floor for s, b in zip(steps, base))
        fl = [r["flops"] for r in rs if r and r["flops"] is not None]
        out[c] = dict(steps=steps, rmst=float(np.mean(steps)), faster=faster, slower=slower)
        L.append(f"| {c} | " + " | ".join(fmt(None if r is None else r["conv"]) for r in rs) +
                 f" | {sum(r is not None and r['conv'] is not None for r in rs)}/{len(pairs)} | {np.mean(steps):,.0f} | {faster} | {slower} | "
                 + (f"{np.mean(fl):.2e}" if fl else "-") + f" | {sum(bool(r and r['regressed']) for r in rs)} |")
    L += ["", "Switch step / own key set at the switch / |grad penalty| / |grad KD| at the switch (dyn_*), and the step at which",
          "kd_T8's own-set dominance first reached 0.90 (from its evaluation log):", "",
          "| pair | kd_T8 conv. | kd_T8 dominance >= 0.9 | " + " | ".join(c for c in conds if c.startswith("dyn")) + " |",
          "|---|---|---|" + "---|" * sum(c.startswith("dyn") for c in conds)]
    for p in pairs:
        b = R.get((p, "kd_T8"))
        cells = []
        for c in conds:
            if c.startswith("dyn"):
                r = R.get((p, c))
                cells.append("-" if r is None else f"{r['cost'].get('nonkey_switch_step')} / {r['cost'].get('nonkey_freqs')} / "
                             f"{r['cost'].get('nonkey_logit_grad_ratio', float('nan')):.2f}")
        L.append(f"| {p} | {fmt(None if b is None else b['conv'])} | {fmt(None if b is None else b['dom_cross'])} | " + " | ".join(cells) + " |")
    st = [(p, R[(p, c)]["cost"].get("nonkey_teacher_freqs")) for p in pairs for c in conds if c.startswith("static") and (p, c) in R]
    if st:
        L += ["", "Teacher key sets used by static_*: " + "; ".join(f"{p} {f}" for p, f in dict(st).items())]
    text = "\n".join(L)
    print(text)
    out_path = a.out or f"{a.root}/summary.md"
    open(out_path, "w").write(text + "\n")
    json.dump({"conditions": out, "per_run": {f"{p}/{c}": {k: v for k, v in r.items() if k != "cost"} | {"cost": r["cost"]}
                                             for (p, c), r in R.items()}}, open(out_path.replace(".md", ".json"), "w"), indent=1, default=str)
    print("wrote", out_path)
