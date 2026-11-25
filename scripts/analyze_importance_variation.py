"""Diagnostic step 2: how much do per-example circuit-importance scores vary across training examples, and what do they
track? Teacher-only; uses TRAIN rows. Writes results/phase3d/variation.json and variation.png.
Usage: python scripts/analyze_importance_variation.py"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = 113
SCORES = ["emb_margin_drop", "logit_margin_drop", "emb_margin_specific", "emb_ce_increase", "logit_ce_increase"]


def adj_r2_groups(x, g):
    """Adjusted R^2 of a one-way ANOVA of x on integer group g."""
    ug, inv = np.unique(g, return_inverse=True)
    n, k = len(x), len(ug)
    ssb = sum(((x[inv == i].mean() - x.mean()) ** 2) * (inv == i).sum() for i in range(k))
    sst = ((x - x.mean()) ** 2).sum()
    r2 = ssb / sst
    return float(1 - (1 - r2) * (n - 1) / (n - k))


out, fig = {}, plt.figure(figsize=(13, 8))
for ci, c in enumerate("ABC"):
    d = np.load(f"results/phase3d/importance_{c}.npz")
    tr = d["train"]; N = len(d["labels"])
    a, b = np.arange(N) // P, np.arange(N) % P
    y = d["labels"]
    r = {}
    for s in SCORES:
        x = d[s][tr]
        r[s] = dict(mean=float(x.mean()), std=float(x.std()), cv=float(x.std() / abs(x.mean())),
                    q05_q95_ratio=float(np.quantile(x, .95) / np.quantile(x, .05)) if np.quantile(x, .05) > 0 else None,
                    quantiles=[float(v) for v in np.quantile(x, [0, .05, .25, .5, .75, .95, 1])])
    rel = d["emb_margin_drop"][tr] / d["margin_full"][tr]
    r["emb_relative_drop"] = dict(cv=float(rel.std() / rel.mean()), median=float(np.median(rel)))
    # what do the scores track? adjusted R^2 on grouping variables, and rank correlations with simple features
    track = {}
    for s in ("emb_margin_drop", "logit_margin_drop"):
        x = d[s][tr]
        track[s] = dict(r2_label=adj_r2_groups(x, y[tr]), r2_a=adj_r2_groups(x, a[tr]), r2_b=adj_r2_groups(x, b[tr]),
                        r2_diff=adj_r2_groups(x, (a[tr] - b[tr]) % P),
                        spearman_margin_full=float(stats.spearmanr(x, d["margin_full"][tr])[0]),
                        spearman_t_entropy=float(stats.spearmanr(x, d["t_entropy"][tr])[0]),
                        spearman_t_logp=float(stats.spearmanr(x, d["t_logp_correct"][tr])[0]),
                        spearman_t_margin_T2=float(stats.spearmanr(x, d["t_margin_T2"][tr])[0]))
    track["spearman_emb_vs_logit"] = float(stats.spearmanr(d["emb_margin_drop"][tr], d["logit_margin_drop"][tr])[0])
    track["spearman_emb_specific_vs_emb"] = float(stats.spearmanr(d["emb_margin_specific"][tr], d["emb_margin_drop"][tr])[0])
    track["random_control_margin_drop_mean_over_train"] = float(d["embrand_margin_drop_mean"][tr].mean())
    r["tracks"] = track
    out[c] = r
    ax = fig.add_subplot(3, 3, ci * 3 + 1); ax.hist(d["emb_margin_drop"][tr], 60, color="C0"); ax.set_title(f"Teacher {c}: embedding-ablation margin drop"); ax.set_xlabel("margin drop")
    ax = fig.add_subplot(3, 3, ci * 3 + 2); ax.hist(d["logit_margin_drop"][tr], 60, color="C1"); ax.set_title("logit-projection margin drop"); ax.set_xlabel("margin drop")
    ax = fig.add_subplot(3, 3, ci * 3 + 3); ax.scatter(d["logit_margin_drop"][tr], d["emb_margin_drop"][tr], s=2, alpha=.3)
    ax.set_xlabel("logit-projection drop"); ax.set_ylabel("embedding-ablation drop"); ax.set_title(f"agreement (Spearman {track['spearman_emb_vs_logit']:.2f})")
fig.tight_layout(); fig.savefig("results/phase3d/variation.png", dpi=110)
json.dump(out, open("results/phase3d/variation.json", "w"), indent=1)
for c in "ABC":
    r = out[c]
    print(c, {s: (round(r[s]["cv"], 3), round(r[s]["quantiles"][3], 2)) for s in SCORES}, "rel", r["emb_relative_drop"])
    for s in ("emb_margin_drop", "logit_margin_drop"):
        print("  ", s, {k: round(v, 3) for k, v in r["tracks"][s].items()})
    print("  agree", round(r["tracks"]["spearman_emb_vs_logit"], 3), "specific~emb", round(r["tracks"]["spearman_emb_specific_vs_emb"], 3), "rand drop", round(r["tracks"]["random_control_margin_drop_mean_over_train"], 3))
