"""Report figures for the student arms (cross-entropy / distillation, with and without the circuit-importance data
schedule B of scripts/score_windows.py).
Usage: python scripts/plot_students_report.py --out-dir results/text
  students_main.pdf   2x2 (students_main_mean.pdf: mean over seeds, seeds thin): best layer-1 prefix-matching score and validation text loss against training tokens and
                      compute (all seeds; compute = logged train_flops: student steps, a live KD teacher's forwards and
                      the one-off window scoring, not the teacher's own training)
  students_main_full.pdf, students_main_mean_full.pdf (--full): the same with every panel over the full run and
                      the x axes of each column aligned
  bsched_cheap.pdf    1x2: the same against compute for seed 0, with the schedule arms re-costed with a cheaper,
                      hypothetical scoring (same training curve, smaller one-off; estimated below)
Cheaper scoring (estimate, assuming the pool it selects trains the student exactly as well as the post-hoc pool):
  1. no intact pass: the teacher's per-token losses logged during its own training stand in for the intact pass, so
     only the ablated pass runs (x 0.5);
  2. keep spans, not windows: score windows as before but fill the pool with the highest-importance --span-token spans.
     Measured on the per-token importance of scripts/circuit_attribution.py (B_l1, 512 windows): the fraction of
     scored text needed to fill a pool of the same size and mean importance as the top-10% window pool.
Writes a .png next to each .pdf and prints the estimate."""
import argparse
import json
import os

import numpy as np

RUNS = {"ce": ["stu_ce", "stu_ce_s1", "stu_ce_s2"], "bsched": ["stu_bsched", "stu_bsched_s1", "stu_bsched_s2"],
        "kd": ["stu_kd", "stu_kd_s1"], "kdbsched": ["stu_kdbsched", "stu_kdbsched_s1"]}
LABELS = {"ce": "CE", "bsched": "CE + schedule", "kd": "KD", "kdbsched": "KD + schedule"}
COLORS = {"ce": "#8db7e8", "bsched": "#1d5fb4", "kd": "#f2a77c", "kdbsched": "#c0440f"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
POOL_FRAC = 0.1  # top fraction of scored windows kept (train.priority_pool / n_windows)


def load(path):
    rows = [json.loads(l) for l in open(os.path.join(path, "metrics.jsonl"))]
    info = json.load(open(os.path.join(path, "summary.json")))["cost"]
    g = lambda k: np.array([r.get(k, np.nan) for r in rows], dtype=float)
    return dict(step=g("step"), flops=g("train_flops"), loss=g("text_loss"), pm=g("max_induction_l1plus"),
                oneoff=info.get("priority_oneoff_flops", 0.0))


def span_fraction(npz, span):
    """Scored text needed (relative to window scoring) for a pool of equal size and mean importance, built from spans."""
    z = np.load(npz)
    ok, B = ~z["target_eot"], z["B_l1"]
    tot = lambda b, m: (b[m].sum(), m.sum())
    w = np.array([tot(B[i], ok[i]) for i in range(len(B))])
    o = np.argsort(-w[:, 0] / w[:, 1])
    n = np.searchsorted(np.cumsum(w[o, 1]), POOL_FRAC * w[:, 1].sum()) + 1
    target = w[o[:n], 0].sum() / w[o[:n], 1].sum()
    s = np.array([tot(B[i, j:j + span], ok[i, j:j + span]) for i in range(len(B)) for j in range(0, B.shape[1], span)
                  if ok[i, j:j + span].sum() >= span // 2])
    o = np.argsort(-s[:, 0] / s[:, 1])
    mean = np.cumsum(s[o, 0]) / np.cumsum(s[o, 1])
    kept = np.cumsum(s[o, 1]) / s[:, 1].sum()
    return POOL_FRAC / kept[np.nonzero(mean >= target)[0][-1]], target


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.edgecolor": MUTED, "axes.linewidth": 0.7, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                         "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    return plt


def panel_label(ax, s):
    ax.text(-0.17, 1.09, s, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left", color=INK)


def finish(ax, y, x):
    ax.grid(color=GRID, lw=0.6, zorder=0)
    if y == "pm":
        ax.axhline(0.3, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
        ax.set_ylim(0, 0.62)
        ax.set_ylabel("Prefix-matching score")
    else:
        ax.set_ylim(2.2, 2.9)
        ax.set_ylabel("Validation loss (nats)")
    ax.set_xlabel({"tokens": "Training tokens (millions)", "flops": "Compute (10$^{15}$ FLOPs)"}[x])
    ax.margins(x=0)


def save(fig, out):
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out[:-4] + ".png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/text")
    ap.add_argument("--out-dir", default="results/text")
    ap.add_argument("--span", type=int, default=128)
    ap.add_argument("--tokens-per-step", type=int, default=32 * 512)
    ap.add_argument("--formation-steps", type=int, default=10000, help="x range of the prefix-matching panels")
    ap.add_argument("--full", action="store_true", help="every panel over the full run, x axes aligned per column "
                    "(writes students_main_full.pdf, students_main_mean_full.pdf)")
    ap.add_argument("--seed-lw", type=float, default=0.4, help="per-seed lines in students_main_mean")
    ap.add_argument("--seed-alpha", type=float, default=0.3)
    ap.add_argument("--seed-ls", default="solid", choices=["solid", "dotted"])
    a = ap.parse_args()
    runs = {k: [load(os.path.join(a.root, r)) for r in rs] for k, rs in RUNS.items()}
    frac, target = span_fraction(os.path.join(a.root, "attribution_mix.npz"), a.span)
    posthoc = runs["bsched"][0]["oneoff"]
    cheap = posthoc * 0.5 * frac
    print(f"pool mean importance {target:.3f} nats; {a.span}-token spans need {frac:.2f}x the scored text; "
          f"scoring {posthoc:.3e} -> {cheap:.3e} FLOPs ({cheap / posthoc:.2f}x)")
    plt = style()

    # Figure 1: tokens and compute; every seed (students_main) or the mean over seeds drawn over thin per-seed lines
    # (students_main_mean; seeds of an arm share evaluation steps and FLOPs per step)
    xs = {"tokens": lambda r: r["step"] * a.tokens_per_step / 1e6, "flops": lambda r: r["flops"] / 1e15}
    sfx = "_full" if a.full else ""
    for mode, name in (("all", f"students_main{sfx}.pdf"), ("mean", f"students_main_mean{sfx}.pdf")):
        fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.9), gridspec_kw=dict(wspace=0.3, hspace=0.42))
        for i, y in enumerate(("pm", "loss")):
            for j, x in enumerate(("tokens", "flops")):
                g = ax[i, j]
                for k, rs in runs.items():
                    z = 3 if "sched" in k else 2
                    if mode == "all":
                        for n, r in enumerate(rs):
                            g.plot(xs[x](r), r[y], color=COLORS[k], lw=1.3, zorder=z, label=LABELS[k] if n == 0 else None)
                        continue
                    assert all(np.array_equal(r["step"], rs[0]["step"]) for r in rs)
                    v = np.stack([r[y] for r in rs])
                    for r in rs:
                        g.plot(xs[x](r), r[y], color=COLORS[k], lw=a.seed_lw, alpha=a.seed_alpha, zorder=z - 1,
                               ls={"solid": "-", "dotted": (0, (1, 1.5))}[a.seed_ls])
                    g.plot(xs[x](rs[0]), v.mean(0), color=COLORS[k], lw=1.8, zorder=z + 2, label=LABELS[k])
                finish(g, y, x)
                if a.full:  # both rows of a column span the longest arm on that axis
                    g.set_xlim(0, max(np.nanmax(xs[x](r)) for rs in runs.values() for r in rs))
                elif y == "pm":  # formation is early: the first --formation-steps of the slowest-per-step arm
                    g.set_xlim(0, xs[x](runs["kdbsched"][0])[runs["kdbsched"][0]["step"] <= a.formation_steps][-1])
                panel_label(g, "ABCD"[2 * i + j])
        ax[1, 0].legend(frameon=False, loc="upper right", fontsize=8, handlelength=1.6, labelspacing=0.3)
        save(fig, os.path.join(a.out_dir, name))

    # Figure 2: seed 0, compute; the schedule arms only as re-costed with the cheaper scoring (solid: dashes blur
    # into the noisy curves)
    fig, (g, h) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.3))
    for ax_, y in ((g, "pm"), (h, "loss")):
        for k, rs in runs.items():
            r = rs[0]
            ax_.plot((r["flops"] - r["oneoff"] + (cheap if r["oneoff"] else 0)) / 1e15, r[y], color=COLORS[k], lw=1.4,
                     zorder=3 if r["oneoff"] else 2, label=LABELS[k] + (" (est.)" if r["oneoff"] else ""))
        finish(ax_, y, "flops")
    g.set_xlim(0, 20)
    panel_label(g, "A")
    panel_label(h, "B")
    h.legend(frameon=False, loc="upper right", fontsize=8, handlelength=1.6, labelspacing=0.3)
    save(fig, os.path.join(a.out_dir, "bsched_cheap.pdf"))
