"""Report figure: formation importance vs circuit importance of text passages (scripts/circuit_attribution.py output).
Usage: python scripts/plot_attribution_windows.py results/text/attribution_mix.npz --out results/text/attribution_windows.pdf \
           [--corpus web|tinystories|all] [--measure ind1.6]
Each passage is one 512-token training window; its scores are means over its non-end-of-text targets.
  formation importance  A for --measure (formation_scores: -dloss . P grad M), learning-rate weighted sum over the
                        teacher's checkpoints; arbitrary units (the direction P grad M has no natural scale)
  circuit importance    B: loss increase (nats) when the whole circuit is mean-ablated in the final teacher
Panel A: one point per passage, with a least-squares line as a guide. Panel B: Spearman correlation of the two over
passages at each teacher checkpoint, one line per progress measure (--measure drawn emphasized).
Writes --out (and a .png next to a .pdf) and prints the correlations."""
import argparse
import json
import os

import numpy as np

MEASURES = [("ind1.6", "Induction head"), ("ind1.0", "Second induction head"), ("prev0.7", "Previous-token head"),
            ("behavior", "Induction behavior")]
COLORS = {"ind1.6": "#2a78d6", "ind1.0": "#1baf7a", "prev0.7": "#eda100", "behavior": "#eb6834"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"


def spearman(a, b):
    r = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return float(np.corrcoef(r(a), r(b))[0, 1])


def panel_label(ax, s):
    ax.text(-0.17, 1.09, s, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left", color=INK)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", default="web", choices=["web", "tinystories", "all"])
    ap.add_argument("--measure", default="ind1.6")
    a = ap.parse_args()
    z = dict(np.load(a.npz))
    info = json.load(open(a.npz.replace(".npz", ".json")))
    ok = ~z["target_eot"]
    keep = {"web": z["corpus"] == 1, "tinystories": z["corpus"] == 0, "all": np.ones(len(ok), bool)}[a.corpus]
    # per-token arrays are averaged per passage; 1-D arrays are already per-passage means (scripts/export_induction_results.sh)
    win = lambda x: (x if x.ndim == 1 else np.array([x[i][ok[i]].mean() for i in range(len(x))]))[keep]
    steps = [int(s) for s in info["steps"]]
    lr = {int(k): (v or 1.0) for k, v in info["lr"].items()}
    measures = [(m, n) for m, n in MEASURES if f"A_{m}_{steps[0]}" in z]
    B = win(z["B_all"])
    A = {m: {s: win(z[f"A_{m}_{s}"]) for s, in zip(steps)} for m, _ in measures}
    x = sum(lr[s] / max(lr.values()) * A[a.measure][s] for s in steps)
    rho = spearman(x, B)
    curves = {m: [spearman(A[m][s], B) for s in steps] for m, _ in measures}
    print(f"{a.corpus}: {keep.sum()} passages; summed {a.measure}: rho {rho:+.3f}")
    for m, n in measures:
        print(f"  {n:<22}" + "".join(f"{v:+7.3f}" for v in curves[m]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.edgecolor": MUTED, "axes.linewidth": 0.7, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                         "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, (g, h) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.32))

    g.scatter(x, B, s=11, color=COLORS[a.measure], alpha=0.55, linewidth=0, zorder=2)
    k, c = np.polyfit(x, B, 1)
    xs = np.array([x.min(), x.max()])
    g.plot(xs, k * xs + c, color=INK, lw=1.0, zorder=3)
    g.text(0.04, 0.95, f"ρ = {rho:.2f}", transform=g.transAxes, ha="left", va="top", color=INK, fontsize=9)
    pad = lambda v, f=0.03: (v.min() - f * np.ptp(v), v.max() + f * np.ptp(v))
    g.set_xlim(*pad(x))
    g.set_ylim(*pad(B))
    g.set_xlabel("Importance for circuit formation (arbitrary units)")
    g.set_ylabel("Importance of circuit (nats)")
    g.grid(color=GRID, lw=0.6, zorder=0)
    panel_label(g, "A")

    for m, n in measures:
        main = m == a.measure
        h.plot(steps, curves[m], color=COLORS[m], lw=2.0 if main else 1.1, alpha=1.0 if main else 0.85,
               marker="o", ms=4 if main else 3, zorder=3 if main else 2, label=n)
    h.axhline(0, color=MUTED, lw=0.7, zorder=1)
    h.set_xlim(steps[0] - 0.04 * (steps[-1] - steps[0]), steps[-1] + 0.04 * (steps[-1] - steps[0]))
    lo = min(min(v) for v in curves.values())
    h.set_ylim(min(lo, 0) - 0.03, max(max(v) for v in curves.values()) + 0.03)
    h.set_xticks(steps)
    h.set_xticklabels([f"{s:,}" for s in steps])
    h.set_xlabel("Teacher training iterations")
    h.set_ylabel("Correlation of formation\nand circuit importance")
    h.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    h.legend(frameon=False, loc="lower right", fontsize=8, handlelength=1.4, borderaxespad=0.1, labelspacing=0.25)
    panel_label(h, "B")

    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.02)
    if a.out.endswith(".pdf"):
        fig.savefig(a.out[:-4] + ".png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", a.out)
