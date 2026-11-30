"""Plot scripts/transfer_eval.py results at each run's final checkpoint, grouped into arms (several seeds each).
Usage: python scripts/plot_transfer.py results/text/transfer_eval.jsonl ce=stu_ce,stu_ce_s1,stu_ce_s2 \
           bsched=stu_bsched,stu_bsched_s1,stu_bsched_s2 kd=stu_kd --out results/text/transfer.png
Panels (one column per evaluation set): final loss, loss on the targets the 1-token induction rule predicts
(copyable), on the other targets, each minus the first arm's mean; and the repeated-segment induction gain. One dot per
run, a bar at each arm's mean. Also prints the per-arm means."""
import argparse
import json

import numpy as np

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SETS = ["tinystories", "web", "wiki", "books", "arxiv", "code"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("arms", nargs="+", help="name=run_basename[,run_basename...]")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    final = {}
    for r in map(json.loads, open(a.jsonl)):
        k = (r["run"].rstrip("/").split("/")[-1], r["set"])
        if k not in final or r["step"] > final[k]["step"]:
            final[k] = r
    arms = [(n, rs.split(",")) for n, rs in (x.split("=", 1) for x in a.arms)]
    sets = [s for s in SETS if (arms[0][1][0], s) in final]
    panels = [("loss", "loss − %s mean" % arms[0][0], True), ("loss_ind1", "copyable-token loss − %s mean" % arms[0][0], True),
              ("loss_other", "other-token loss − %s mean" % arms[0][0], True), ("rep_ind_gap", "induction gain, repeated segments (nats)", False)]
    print(f"{'metric':<12}{'arm':<11}" + "".join(f"{s:>12}" for s in sets))
    for key, _, _ in panels:
        for n, runs in arms:
            print(f"{key:<12}{n:<11}" + "".join(f"{np.mean([final[(r, s)][key] for r in runs]):12.3f}" for s in sets))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(panels), 1, figsize=(11, 12), sharex=True)
    w = 0.8 / len(arms)
    for g, (key, label, rel) in zip(ax, panels):
        for i, s in enumerate(sets):
            base = np.mean([final[(r, s)][key] for r in arms[0][1]]) if rel else 0.0
            for j, ((n, runs), c) in enumerate(zip(arms, COLORS)):
                x = i - 0.4 + w * (j + 0.5)
                v = np.array([final[(r, s)][key] for r in runs]) - base
                g.plot([x - w * 0.4, x + w * 0.4], [v.mean()] * 2, color=c, lw=2.5, solid_capstyle="round",
                       label=f"{n} ({len(runs)})" if i == 0 else None)
                g.scatter(np.full(len(v), x), v, s=22, color=c, edgecolor="white", linewidth=1, zorder=3)
        if rel:
            g.axhline(0, color="#999", lw=0.8)
        g.set_ylabel(label)
        g.grid(axis="y", color="#e5e5e5", lw=0.6)
        g.spines[["top", "right"]].set_visible(False)
        for i in range(1, len(sets)):
            g.axvline(i - 0.5, color="#eee", lw=0.8)
    ax[-1].set_xticks(range(len(sets)))
    ax[-1].set_xticklabels([f"{s}\n({'in-dist.' if s in ('tinystories', 'web') else 'transfer'})" for s in sets])
    ax[0].legend(frameon=False, ncol=len(arms), loc="upper left", title="arm (runs); dots = runs, bars = arm mean")
    fig.suptitle("Final checkpoints on in-distribution and transfer text (lower loss is better)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)
