"""Olsson et al. (2022)-style outputs for sequence runs: ICL score over training tokens, and PCA of per-token losses.
Usage: python scripts/plot_olsson.py OUT_PREFIX RUN_DIR [RUN_DIR ...]
Writes OUT_PREFIX_icl.png (ICL score and mean loss over training tokens, all runs, linear and log x), OUT_PREFIX_pca.png (per run:
PC1-PC2 trajectory coloured by step, and PC1/PC2 over training tokens), OUT_PREFIX.json (series, explained variance,
mean loading by token category). Vertical lines / stars mark each run's `icl` (and `lookup`) milestone."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.analysis.token_losses import checkpoint_token_losses, loading_by_category, loss_pca


def nearest(steps, s):
    return None if s is None else int(np.argmin(np.abs(np.asarray(steps) - s)))


if __name__ == "__main__":
    out, runs = sys.argv[1], sys.argv[2:]
    res = {}
    for r in runs:
        name = os.path.basename(r.rstrip("/"))
        d = checkpoint_token_losses(r)
        pca = loss_pca(d["losses"], 3)
        ms = json.load(open(os.path.join(r, "summary.json")))["milestones"]
        tc = d["cfg"].train
        tokens = np.asarray(d["steps"]) * tc.batch_size * d["cfg"].data.seq_len
        res[name] = dict(d=d, pca=pca, ms=ms, tokens=tokens)
        print(name, "explained variance", np.round(pca["explained"], 3), "checkpoints", len(d["steps"]))

    # Linear and log x axes side by side: a log axis compresses late training, so a transition of fixed width looks
    # several times steeper there (here ~4.5x for the induction-only pilot); the linear row shows its true share of
    # training (and the slow drift during the plateau), the log row resolves the earliest steps.
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for name, v in res.items():
        for row, scale in ((0, "linear"), (1, "log")):
            t = v["tokens"] if scale == "linear" else np.maximum(v["tokens"], v["tokens"][1] / 2)
            line, = ax[row, 0].plot(t, v["d"]["icl_olsson"], marker=".", ms=3, label=name)
            ax[row, 1].plot(t, v["d"]["losses"].mean(1), color=line.get_color(), label=name)
            for key, ls in (("icl", "--"), ("lookup", ":")):
                i = nearest(v["d"]["steps"], v["ms"].get(key))
                if i is not None:
                    for a in ax[row]:
                        a.axvline(t[i], color=line.get_color(), ls=ls, lw=0.8)
    for row, scale in ((0, "linear"), (1, "log")):
        ax[row, 0].axhline(0, color="k", lw=0.5)
        ax[row, 0].set_title(f"ICL score: late-token loss - early-token loss (nats), {scale} x")
        ax[row, 1].set_title(f"mean loss on evaluation tokens, {scale} x")
        for a in ax[row]:
            a.set_xscale(scale); a.set_xlabel("training tokens"); a.legend(fontsize=8)
    fig.text(0.5, -0.01, "dashed: icl milestone (50% of the run's final paired gap); dotted: lookup milestone", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(out + "_icl.png", dpi=110, bbox_inches="tight")

    n = len(res)
    fig, ax = plt.subplots(2, n, figsize=(4.5 * n, 8), squeeze=False)
    for j, (name, v) in enumerate(res.items()):
        P, st = v["pca"]["proj"], np.asarray(v["d"]["steps"])
        sc = ax[0, j].scatter(P[:, 0], P[:, 1], c=st, cmap="viridis", s=12)
        ax[0, j].plot(P[:, 0], P[:, 1], color="gray", lw=0.5)
        for key, mk in (("icl", "*"), ("lookup", "P")):
            i = nearest(st, v["ms"].get(key))
            if i is not None:
                ax[0, j].scatter(P[i, 0], P[i, 1], marker=mk, s=160, facecolors="none", edgecolors="red", label=f"{key} milestone")
        ex = v["pca"]["explained"]
        ax[0, j].set_title(f"{name}\nPC1 {ex[0]:.0%}, PC2 {ex[1]:.0%} of variance")
        ax[0, j].set_xlabel("PC1"); ax[0, j].set_ylabel("PC2"); ax[0, j].legend(fontsize=7)
        fig.colorbar(sc, ax=ax[0, j], label="step")
        for k in range(min(3, P.shape[1])):
            ax[1, j].plot(v["tokens"], P[:, k], label=f"PC{k + 1} ({ex[k]:.0%})")
        ax[1, j].set_xlabel("training tokens (linear)"); ax[1, j].legend(fontsize=7)
        ax[1, j].set_title("components over training")
    fig.tight_layout(); fig.savefig(out + "_pca.png", dpi=110)

    summary = {name: dict(steps=v["d"]["steps"], training_tokens=v["tokens"].tolist(), icl_olsson=v["d"]["icl_olsson"],
                          explained=v["pca"]["explained"].tolist(), proj=v["pca"]["proj"].tolist(),
                          loading_by_category=loading_by_category(v["pca"]["components"], v["d"]["categories"]),
                          milestones={k: v["ms"].get(k) for k in ("icl", "lookup", "induction_attn", "lag_attn")})
               for name, v in res.items()}
    json.dump(summary, open(out + ".json", "w"), indent=1)
    for name, s in summary.items():
        print(name, "mean loading by category (PC1, PC2, PC3):")
        for c, l in s["loading_by_category"].items():
            print("   %-22s %s" % (c, " ".join("%+.4f" % x for x in l)))
