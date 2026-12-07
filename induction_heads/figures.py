"""Report figures 2, 3, 5, 6 and 7, and the induction-head numbers quoted in the text.

  python induction_heads/figures.py                                  # from the tracked run data in report_data/
  python induction_heads/figures.py --root results/induction_heads   # from your own runs (run.py)

--root holds teacher/metrics.jsonl, students/<arm>_seed<s>/{metrics.jsonl,summary.json} (arms ce, ce_schedule, kd,
kd_schedule), attribution.{npz,json} (score_passages.py --formation) and heldout_eval.jsonl (evaluate.py).
  Fig. 2  induction-head schematic (no data)
  Fig. 3  formation vs circuit importance of 256 web passages
  Fig. 5  prefix-matching score and validation loss against training tokens and compute; compute = student steps, a
          live KD teacher's forwards and the one-off passage scoring, not the teacher's own training
  Fig. 6  final loss on the training mix and held-out domains, as the share of the CE-to-teacher gap each arm closes
  Fig. 7  Fig. 5's compute panels for seed 0, the schedule arms re-costed with a cheaper, hypothetical scoring:
          (1) the teacher's training losses stand in for the intact forward pass (x0.5); (2) the pool is filled with
          the highest-importance 128-token spans instead of whole passages, which needs less scored text for a pool of
          the same size and mean importance (measured on the per-token importance of Fig. 3's passages)."""
import argparse
import glob
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_data")
ARMS = ["ce", "ce_schedule", "kd", "kd_schedule"]
LABELS = {"ce": "CE", "ce_schedule": "CE + schedule", "kd": "KD", "kd_schedule": "KD + schedule"}
COLORS = {"ce": "#8db7e8", "ce_schedule": "#1d5fb4", "kd": "#f2a77c", "kd_schedule": "#c0440f"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
TOKENS_PER_STEP = 32 * 512
THRESHOLD = 0.3   # prefix-matching score that counts as a formed induction head
POOL_FRAC = 0.1   # top fraction of scored passages in the schedule's pool
SPAN = 128


# ------------------------------------------------------------------------------------------------------------ data --
def load(path):
    rows = [json.loads(l) for l in open(os.path.join(path, "metrics.jsonl"))]
    info = json.load(open(os.path.join(path, "summary.json")))["cost"]
    g = lambda k: np.array([r.get(k, np.nan) for r in rows], dtype=float)
    return dict(step=g("step"), flops=g("train_flops"), loss=g("text_loss"), pm=g("max_induction_l1plus"),
                oneoff=info.get("priority_oneoff_flops", 0.0))


def load_runs(root):
    runs = {}
    for arm in ARMS:
        dirs = sorted(glob.glob(os.path.join(root, "students", f"{arm}_seed*")), key=lambda d: int(d.rsplit("_seed", 1)[1]))
        if dirs:
            runs[arm] = [load(d) for d in dirs]
    return runs


def span_fraction(npz, span):
    """Scored text needed (relative to passage scoring) for a pool of equal size and mean importance, built from spans."""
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


def spearman(a, b):
    r = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return float(np.corrcoef(r(a), r(b))[0, 1])


def formation_step(r, sustain=1):
    """First evaluation step from which the prefix-matching score stays >= THRESHOLD for `sustain` evaluations."""
    ok = r["pm"] >= THRESHOLD
    for i in range(len(ok) - sustain + 1):
        if ok[i:i + sustain].all():
            return int(r["step"][i])
    return None


def print_formation(runs):
    """Steps to a formed induction head (report section 3.2). A run that never forms one is charged its final step."""
    print("\nsteps to prefix-matching score >= 0.3 (first crossing / held for 5 evaluations), per seed:")
    for arm, rs in runs.items():
        print(f"  {LABELS[arm]:<15}" + "   ".join(f"{formation_step(r) or 'never'} / {formation_step(r, 5) or 'never'}"
                                             for r in rs))
    for base, sched in (("ce", "ce_schedule"), ("kd", "kd_schedule")):
        if base not in runs or sched not in runs:
            continue
        for sustain, what in ((1, "first crossing"), (5, "held for 5 evaluations")):
            b = [formation_step(r, sustain) for r in runs[base]]
            s = [formation_step(r, sustain) for r in runs[sched]]
            last = lambda rs, v: [x if x is not None else int(r["step"][-1]) for x, r in zip(v, rs)]
            both = [i for i in range(min(len(b), len(s))) if b[i] is not None and s[i] is not None]
            mb, ms = np.mean(last(runs[base], b)), np.mean(last(runs[sched], s))
            line = f"  {LABELS[sched]} vs {LABELS[base]}, {what}: {100 * (1 - ms / mb):.0f}% fewer steps"
            if len(both) < len(b):
                pb, ps = np.mean([b[i] for i in both]), np.mean([s[i] for i in both])
                line += f" (never charged {int(runs[base][0]['step'][-1]):,}); {100 * (1 - ps / pb):.0f}% on the seeds where both form"
            print(line)


# --------------------------------------------------------------------------------------------------------- figures --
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
        ax.axhline(THRESHOLD, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
        ax.set_ylim(0, 0.62)
        ax.set_ylabel("Prefix-matching score")
    else:
        ax.set_ylim(2.2, 2.9)
        ax.set_ylabel("Validation loss (nats)")
    ax.set_xlabel({"tokens": "Training tokens (millions)", "flops": "Compute (10$^{15}$ FLOPs)"}[x])
    ax.margins(x=0)


def save(fig, out):
    fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out + ".{pdf,png}")


def fig3_attribution(root, out, plt):
    z = dict(np.load(os.path.join(root, "attribution.npz")))
    info = json.load(open(os.path.join(root, "attribution.json")))
    c = info["circuit"]   # "layer.head" of the previous-token head and the two induction heads: 0.7, 1.6, 1.0
    order = ["ind" + c[1], "ind" + c[2], "prev" + c[0], "behavior"]
    names = dict(zip(order, ["Induction head", "Second induction head", "Previous-token head", "Induction behavior"]))
    colors = dict(zip(order, ["#2a78d6", "#1baf7a", "#eda100", "#eb6834"]))
    main = order[0]
    keep = z["corpus"] == 1   # web passages
    steps = [int(s) for s in info["steps"]]
    lr = {int(k): (v or 1.0) for k, v in info["lr"].items()}
    B = z["B_all"][keep]
    A = {m: {s: z[f"A_{m}_{s}"][keep] for s in steps} for m in order}
    x = sum(lr[s] / max(lr.values()) * A[main][s] for s in steps)
    rho = spearman(x, B)
    curves = {m: [spearman(A[m][s], B) for s in steps] for m in order}
    print(f"\nFig. 3: {keep.sum()} web passages; formation importance (learning-rate weighted sum over steps "
          f"{steps[0]}-{steps[-1]}) vs circuit importance: Spearman rho {rho:+.3f}")
    for m in order:
        print(f"  {names[m]:<22}" + "".join(f"{v:+7.3f}" for v in curves[m]))

    fig, (g, h) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.32))
    g.scatter(x, B, s=11, color=colors[main], alpha=0.55, linewidth=0, zorder=2)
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
    for m in order:
        is_main = m == main
        h.plot(steps, curves[m], color=colors[m], lw=2.0 if is_main else 1.1, alpha=1.0 if is_main else 0.85,
               marker="o", ms=4 if is_main else 3, zorder=3 if is_main else 2, label=names[m])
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
    save(fig, out)


def fig5_students(runs, out, plt):
    """Mean over seeds (thick) over the individual seeds (thin); every panel spans the full run."""
    xs = {"tokens": lambda r: r["step"] * TOKENS_PER_STEP / 1e6, "flops": lambda r: r["flops"] / 1e15}
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.9), gridspec_kw=dict(wspace=0.3, hspace=0.42))
    for i, y in enumerate(("pm", "loss")):
        for j, x in enumerate(("tokens", "flops")):
            g = ax[i, j]
            for k, rs in runs.items():
                z = 3 if "schedule" in k else 2
                assert all(np.array_equal(r["step"], rs[0]["step"]) for r in rs)
                v = np.stack([r[y] for r in rs])
                for r in rs:
                    g.plot(xs[x](r), r[y], color=COLORS[k], lw=0.4, alpha=0.3, zorder=z - 1, ls="-")
                g.plot(xs[x](rs[0]), v.mean(0), color=COLORS[k], lw=1.8, zorder=z + 2, label=LABELS[k])
            finish(g, y, x)
            g.set_xlim(0, max(np.nanmax(xs[x](r)) for rs in runs.values() for r in rs))
            panel_label(g, "ABCD"[2 * i + j])
    ax[1, 0].legend(frameon=False, loc="upper right", fontsize=8, handlelength=1.6, labelspacing=0.3)
    save(fig, out)


def fig6_heldout(root, runs_dirs, out, plt):
    SETS = [("tinystories", "TinyStories"), ("web", "Web"), ("wiki", "Wikipedia"), ("books", "Books"),
            ("arxiv", "arXiv"), ("code", "Code")]
    N_TRAIN = 2   # the first sets are the training mix; the rest are held-out domains
    arms = [k for k in ARMS[1:] if k in runs_dirs]   # CE is the 0% reference
    final = {}
    for r in map(json.loads, open(os.path.join(root, "heldout_eval.jsonl"))):
        k = (r["run"], r["set"])
        if k not in final or r["step"] > final[k]["step"]:
            final[k] = r
    val = lambda names, s: np.array([final[(n, s)]["loss"] for n in names])
    ys = {s: -(i + (0.6 if i >= N_TRAIN else 0)) for i, (s, _) in enumerate(SETS)}
    off = dict(zip(arms, (-0.22, 0.0, 0.22)))
    fig, g = plt.subplots(figsize=(3.6, 3.0))
    print("\nFig. 6: share of the CE-to-teacher loss gap closed (mean over seeds; per seed)")
    for s, _ in SETS:
        ce, te = val(runs_dirs["ce"], s).mean(), val(["teacher"], s)[0]
        for k in arms:
            v = 100 * (ce - val(runs_dirs[k], s)) / (ce - te)
            y = ys[s] - off[k]
            g.plot([v.min(), v.max()], [y, y], color=COLORS[k], lw=1.0, alpha=0.6, solid_capstyle="round", zorder=2)
            g.scatter([v.mean()], [y], s=26, color=COLORS[k], edgecolor="white", linewidth=0.8, zorder=3,
                      label=LABELS[k] if s == SETS[0][0] else None)
            print(f"  {s:<12}{LABELS[k]:<15}{v.mean():6.0f}%  " + " ".join(f"{x:.0f}" for x in v))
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
    save(fig, out)


def fig7_cheaper_scoring(root, runs, out, plt):
    frac, target = span_fraction(os.path.join(root, "attribution.npz"), SPAN)
    posthoc = runs["ce_schedule"][0]["oneoff"]
    cheap = posthoc * 0.5 * frac
    print(f"\nFig. 7: passage scoring {posthoc:.3e} FLOPs (report: 8.2e15). Pool mean importance {target:.3f} nats; "
          f"{SPAN}-token spans need {frac:.2f}x the scored text; with the intact pass dropped (x0.5): "
          f"{cheap:.3e} FLOPs ({cheap / posthoc:.2f}x)")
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
    save(fig, out)


def fig2_diagram(out):
    """Schematic of an induction head on a repeated bigram ("... such as Albert Camus. The best known work of Albert"):
    (1) the current token is identified as a bigram prefix seen earlier, (2) the head attends to the token that followed
    that earlier occurrence, (3) the attended token is copied into the next-token distribution."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon
    from matplotlib.textpath import TextPath

    W, H = 1060.0, 380.0          # initial canvas in points (cropped at the end)
    FS, LFS = 17.0, 11.5          # token and label font sizes
    PAD, GAP, GHOST_GAP = 9.0, 5.0, 16.0
    X0, BASE = 26.0, 198.0        # left margin, text baseline of the token row
    BOX_TOP, BOX_BOT = BASE + 19.0, BASE - 9.0
    A, A_FILL = "#2A62B0", "#DDE8F6"                       # prefix ("Albert", step 1)
    B, B_FILL, B_GHOST = "#23894F", "#DAF0E2", "#F1F9F4"   # copied ("Camus", step 3)
    INK_, MUTED_, DARK, EDGE = "#1b1b1b", "#8a8a8a", "#3a3a3a", "#c9c9c9"
    AB_CMAP = LinearSegmentedColormap.from_list("ab", [A, B])
    TOK_FP = FontProperties(family="DejaVu Sans", size=FS)
    LAB_FP = FontProperties(family="DejaVu Sans", size=LFS)

    def ink_width(s, fp, size):
        return TextPath((0, 0), s, size=size, prop=fp).get_extents().width if s.strip() else 0.0

    TOKENS = [("such", None), ("as", None), ("Albert", "match"), ("Camus", "copy"), (".", None), ("The", None),
              ("best", None), ("known", None), ("work", None), ("of", None), ("Albert", "current")]
    fig = plt.figure(figsize=(W / 72.0, H / 72.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.text(X0, BASE, "…", fontproperties=TOK_FP, color=MUTED_, ha="left", va="baseline")
    x = X0 + ink_width("…", TOK_FP, FS) + 10.0
    centers = {}
    for text, role in TOKENS:
        w = max(ink_width(text, TOK_FP, FS), 6.0) + 2 * PAD
        face, ec, lw, tc = {"match": (A_FILL, A, 1.2, A), "copy": (B_FILL, B, 1.2, B),
                            "current": (A_FILL, "#2b2b2b", 2.2, INK_)}.get(role, ("#ffffff", EDGE, 1.0, INK_))
        ax.add_patch(FancyBboxPatch((x, BOX_BOT), w, BOX_TOP - BOX_BOT, boxstyle="round,pad=0,rounding_size=4",
                                    linewidth=lw, edgecolor=ec, facecolor=face, zorder=2))
        ax.text(x + w / 2, BASE, text, fontproperties=TOK_FP, color=tc, ha="center", va="baseline", zorder=3,
                fontweight="bold" if role else "normal")
        if role:
            centers[role] = x + w / 2
        x += w + GAP
    x += GHOST_GAP   # ghosted predicted token
    gw = ink_width("Camus", TOK_FP, FS) + 2 * PAD
    ax.add_patch(FancyBboxPatch((x, BOX_BOT), gw, BOX_TOP - BOX_BOT, boxstyle="round,pad=0,rounding_size=4",
                                linewidth=1.4, edgecolor=B, facecolor=B_GHOST, linestyle=(0, (3, 2.5)), zorder=2))
    ax.text(x + gw / 2, BASE, "Camus", fontproperties=TOK_FP, color=B, ha="center", va="baseline", alpha=0.5, zorder=3,
            fontweight="bold")
    centers["ghost"] = x + gw / 2
    x_right = x + gw
    ax.text(centers["current"], BOX_BOT - 7, "current token", color=MUTED_, ha="center", va="top", fontsize=9.5)
    ax.text(centers["ghost"], BOX_TOP + 6, "next-token prediction", color=MUTED_, ha="center", va="bottom", fontsize=9.5)

    def arrow(p0, p1, rad, color, lw=2.2, shrink_a=2.0, shrink_b=3.0, head_len=10.0, head_w=8.5, n=160):
        """Curved arrow with matplotlib's arc3 geometry; `color` may be a colormap (gradient p0 -> p1). Returns the
        apex height of the arc."""
        (x1, y1), (x2, y2) = p0, p1
        dx, dy = x2 - x1, y2 - y1
        ctrl = np.array([(x1 + x2) / 2 + rad * dy, (y1 + y2) / 2 - rad * dx])
        P0, P2 = np.array(p0, float), np.array(p1, float)
        t = np.linspace(0, 1, 3000)[:, None]
        pts = (1 - t) ** 2 * P0 + 2 * t * (1 - t) * ctrl + t ** 2 * P2
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        total = s[-1]
        tip_s = total - shrink_b   # trim both ends; the stroke stops inside the arrowhead
        keep = (s >= shrink_a) & (s <= tip_s - head_len * 0.7)
        idx = np.linspace(0, keep.sum() - 1, n).astype(int)
        stroke, s_stroke = pts[keep][idx], s[keep][idx]
        tip = pts[np.searchsorted(s, tip_s)]
        hb = pts[np.searchsorted(s, tip_s - head_len)]
        d = (tip - hb) / np.linalg.norm(tip - hb)
        nrm = np.array([-d[1], d[0]])
        head = [tip, hb + nrm * head_w / 2, hb - nrm * head_w / 2]
        if isinstance(color, LinearSegmentedColormap):
            segs = np.stack([stroke[:-1], stroke[1:]], axis=1)
            frac = (s_stroke[:-1] + s_stroke[1:]) / 2 / total
            ax.add_collection(LineCollection(segs, colors=color(frac), linewidths=lw, capstyle="round",
                                             joinstyle="round", zorder=4))
            head_color = color(1.0)
        else:
            ax.plot(stroke[:, 0], stroke[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=4)
            head_color = color
        ax.add_patch(Polygon(head, closed=True, facecolor=head_color, edgecolor=head_color, linewidth=0.8,
                             joinstyle="miter", zorder=4))
        return abs(rad) * abs(dx) / 2

    def badge(cx, cy, n, color, r=8.0):
        if isinstance(color, LinearSegmentedColormap):
            im = ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=color, extent=(cx - r, cx + r, cy - r, cy + r),
                           aspect="auto", zorder=5, interpolation="bilinear")
            im.set_clip_path(Circle((cx, cy), r, transform=ax.transData))
        else:
            ax.add_patch(Circle((cx, cy), r, facecolor=color, edgecolor="none", zorder=5))
        ax.text(cx, cy, str(n), color="white", ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=6)

    def label(cx, top_y, lines, color, n):
        """Numbered caption block, centred on cx, growing downward from top_y; returns its bottom."""
        text_color = DARK if isinstance(color, LinearSegmentedColormap) else color
        wmax = max(ink_width(s, LAB_FP, LFS) for s in lines)
        y = top_y
        for s in lines:
            ax.text(cx, y, s, fontproperties=LAB_FP, color=text_color, ha="center", va="top", zorder=5)
            y -= LFS * 1.3
        badge(cx - wmax / 2 - 15.0, top_y - LFS * 0.45, n, color)
        return y

    # positive rad bends to the right of travel: upward going right -> left, downward going left -> right
    y1 = BOX_TOP + 2   # 1. the current token looks back at its earlier occurrence
    peak1 = arrow((centers["current"], y1), (centers["match"], y1), rad=0.26, color=A, lw=2.4)
    top_label_y = y1 + peak1 + 24
    label((centers["current"] + centers["match"]) / 2, top_label_y, ["identify as a bigram prefix"], A, 1)
    y2 = BOX_BOT - 2   # 2. attend to the token that followed the match
    arrow((centers["match"] + 4, y2), (centers["copy"] - 8, y2), rad=0.6, color=AB_CMAP, lw=2.4)
    label(centers["match"] - 10, BOX_BOT - 30, ["attend to following token", "(prefix matching)"], AB_CMAP, 2)
    peak3 = arrow((centers["copy"] + 8, y2), (centers["ghost"], y2), rad=0.30, color=B, lw=2.4)   # 3. copy
    bottom = label((centers["copy"] + centers["ghost"]) / 2 + 20, y2 - peak3 - 10,
                   ["increase probability of attended token (copying)"], B, 3)
    x_lo, x_hi = 0.0, x_right + X0 + 10.0   # crop to the content
    y_lo, y_hi = bottom - 4.0, top_label_y + 12.0
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    fig.set_size_inches((x_hi - x_lo) / 72.0, (y_hi - y_lo) / 72.0)
    fig.savefig(out + ".png", dpi=300, facecolor="white")
    fig.savefig(out + ".pdf", facecolor="white")
    plt.close(fig)
    print("wrote", out + ".{pdf,png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=ROOT, help="run data (default: the tracked report data)")
    ap.add_argument("--out", default="figures", help="output directory")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out = lambda name: os.path.join(a.out, name)
    fig2_diagram(out("fig2_induction_head"))
    plt = style()
    runs = load_runs(a.root)
    print_formation(runs)
    fig3_attribution(a.root, out("fig3_attribution"), plt)
    fig5_students(runs, out("fig5_students"), plt)
    runs_dirs = {arm: [os.path.basename(d) for d in sorted(glob.glob(os.path.join(a.root, "students", f"{arm}_seed*")),
                                                           key=lambda d: int(d.rsplit("_seed", 1)[1]))] for arm in ARMS}
    fig6_heldout(a.root, {k: v for k, v in runs_dirs.items() if v}, out("fig6_heldout"), plt)
    fig7_cheaper_scoring(a.root, runs, out("fig7_cheaper_scoring"), plt)
