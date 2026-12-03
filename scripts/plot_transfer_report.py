"""Report figure: final-checkpoint loss of the student arms on the training mix and on held-out domains
(scripts/transfer_eval.py output), as the share of the gap between the cross-entropy arm and the teacher that each arm
closes: 100 * (CE mean - arm) / (CE mean - teacher), so CE = 0% and the teacher = 100% in every domain.
Usage: python scripts/plot_transfer_report.py results/text/transfer_eval.jsonl --out results/text/transfer_report.pdf
One panel, loss on all targets. Dot = arm mean over seeds, line = range over seeds (arms and colors as
scripts/plot_students_report.py). Writes a .png next to the .pdf and prints the values."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from plot_students_report import COLORS, GRID, INK, LABELS, MUTED, RUNS, style

SETS = [("tinystories", "TinyStories"), ("web", "Web"), ("wiki", "Wikipedia"), ("books", "Books"), ("arxiv", "arXiv"),
        ("code", "Code")]
N_TRAIN = 2  # the first sets are the training mix; the rest are held-out domains
TEACHER = "mix_32k_d512"
ARMS = ["bsched", "kd", "kdbsched"]  # CE is the 0% reference

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    final = {}
    for r in map(json.loads, open(a.jsonl)):
        k = (r["run"].rstrip("/").split("/")[-1], r["set"])
        if k not in final or r["step"] > final[k]["step"]:
            final[k] = r
    val = lambda key, runs, s: np.array([final[(r, s)][key] for r in runs])
    # rows top to bottom, with a gap between the training mix and the held-out domains
    ys = {s: -(i + (0.6 if i >= N_TRAIN else 0)) for i, (s, _) in enumerate(SETS)}
    off = dict(zip(ARMS, (-0.22, 0.0, 0.22)))
    plt = style()
    fig, g = plt.subplots(figsize=(3.6, 3.0))
    key = "loss"
    for s, _ in SETS:
        ce, te = val(key, RUNS["ce"], s).mean(), val(key, [TEACHER], s)[0]
        for k in ARMS:
            v = 100 * (ce - val(key, RUNS[k], s)) / (ce - te)
            y = ys[s] - off[k]
            g.plot([v.min(), v.max()], [y, y], color=COLORS[k], lw=1.0, alpha=0.6, solid_capstyle="round", zorder=2)
            g.scatter([v.mean()], [y], s=26, color=COLORS[k], edgecolor="white", linewidth=0.8, zorder=3,
                      label=LABELS[k] if s == SETS[0][0] else None)
            print(f"  {s:<12}{k:<10}{v.mean():6.0f}%  seeds " + " ".join(f"{x:.0f}" for x in v))
    for x, t in ((0, "CE"), (100, "Teacher")):
        g.axvline(x, color=MUTED, lw=0.8, zorder=1)
        g.text(x, 1.0, t, transform=g.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=MUTED)
    g.set_xlim(-40, 110)
    g.set_xticks([0, 25, 50, 75, 100])
    g.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    g.spines["left"].set_visible(False)
    g.tick_params(axis="y", length=0, labelcolor=INK)
    g.set_xlabel("Gap to teacher closed (%)")
    g.set_yticks([ys[s] for s, _ in SETS])
    g.set_yticklabels([n for _, n in SETS])
    g.set_ylim(min(ys.values()) - 0.45, 0.75)
    sep = -(N_TRAIN - 0.5 + 0.3)
    g.axhline(sep, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
    for y, t in ((0.5, "Training mix"), (sep - 0.25, "Held-out domains")):
        g.text(-38, y, t, ha="left", va="center", fontsize=7.5, color=MUTED, style="italic")
    g.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.02, 0.99), fontsize=7.5, handletextpad=0.2,
             labelspacing=0.25, borderaxespad=0)
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.02)
    if a.out.endswith(".pdf"):
        fig.savefig(a.out[:-4] + ".png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", a.out)
