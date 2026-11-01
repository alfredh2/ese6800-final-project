import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .plots import load_rows


def load_circuit(out_dir):
    d = json.load(open(f"{out_dir}/circuit_metrics.json"))
    return d["info"], d["rows"]


def _xs(rows):
    return np.array([r["step"] for r in rows])


def plot_circuit_progress(run_dir, out_dir, out_path, title="", conv_step=None):
    """Four panels: accuracy; loss (train/val/restricted/excluded); embedding concentration; weights & neurons."""
    info, rows = load_circuit(out_dir)
    s = _xs(rows)
    g = lambda k: np.array([r[k] for r in rows])
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    ax[0, 0].plot(s, g("full_train_acc"), label="train acc"); ax[0, 0].plot(s, g("full_val_acc"), label="val acc")
    ax[0, 0].plot(s, g("restricted_val_acc"), "--", label="restricted val acc")
    ax[0, 0].plot(s, g("excluded_train_acc"), ":", label="excluded train acc")
    ax[0, 0].set_ylabel("accuracy"); ax[0, 0].set_title(title)
    for k, st, ls in (("full_train_loss", "train loss", "-"), ("full_val_loss", "val loss", "-"),
                      ("restricted_val_loss", "restricted loss (val)", "--"), ("excluded_train_loss", "excluded loss (train)", ":")):
        ax[0, 1].plot(s, g(k), ls, label=st)
    ax[0, 1].set_yscale("log"); ax[0, 1].set_ylabel("cross-entropy")
    ax[1, 0].plot(s, g("emb_top5"), label="embedding top-5 energy share")
    ax[1, 0].plot(s, g("emb_key_frac"), label="embedding energy in key freqs")
    ax[1, 0].plot(s, g("key_logit_energy_frac"), label="logit energy in key (a+b) comps")
    ax[1, 0].plot(s, g("frac_neurons_specialized"), label="neurons ≥85% one-frequency")
    ax[1, 0].set_ylabel("fraction"); ax[1, 0].set_ylim(-0.02, 1.02)
    ax[1, 1].plot(s, g("sum_sq_weights"), color="k", label="sum of squared weights"); ax[1, 1].set_ylabel("sum of squared weights")
    ax[1, 1].set_yscale("log")
    for a in ax.flat:
        a.set_xscale("symlog", linthresh=100); a.set_xlim(left=0); a.set_xlabel("optimization step"); a.legend(fontsize=8)
        if conv_step is not None:
            a.axvline(conv_step, color="gray", ls="--", lw=1)
    fig.suptitle(f"key frequencies {info['key_freqs']} (from {info['key_source']})", fontsize=9)
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)


def plot_spectra(out_dir, out_path, picks=None):
    """Embedding Fourier spectrum (DC excluded, normalized) at selected steps + heatmap over all checkpoints."""
    info, rows = load_circuit(out_dir)
    s = _xs(rows); S = np.array([r["emb_spectrum"] for r in rows]); nf = S.shape[1]
    picks = picks or [0, 100, 1000, 3000, 6000, 8000, 30000]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw=dict(width_ratios=[1.1, 1]))
    for p_ in picks:
        i = int(np.argmin(np.abs(s - p_)))
        ax[0].plot(np.arange(1, nf + 1), S[i], label=f"step {s[i]}", lw=1.2)
    for k in info["key_freqs"]:
        ax[0].axvline(k, color="gray", lw=0.6, ls=":")
    ax[0].set_xlabel("frequency k"); ax[0].set_ylabel("normalized embedding energy (DC excluded)"); ax[0].set_yscale("log"); ax[0].legend(fontsize=7)
    im = ax[1].imshow(S.T, aspect="auto", origin="lower", extent=[0, len(s), 0.5, nf + 0.5], cmap="viridis")
    ax[1].set_xticks(np.linspace(0, len(s) - 1, 6), [str(s[int(i)]) for i in np.linspace(0, len(s) - 1, 6)])
    ax[1].set_xlabel("checkpoint step (index order)"); ax[1].set_ylabel("frequency k"); fig.colorbar(im, ax=ax[1], label="energy share")
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)


def plot_ablation(report_path, out_path, title=""):
    """Bars of validation accuracy / loss / margin: baseline, key set, single key freqs, controls (both spaces)."""
    rep = json.load(open(report_path))
    fig, ax = plt.subplots(2, 3, figsize=(16, 7.5))
    for row, space in enumerate(("logit", "embed")):
        r = rep[space]
        names = ["baseline", "key (all)"] + [f"only {k}" for k in r["key_single"]] + ["energy-matched", "random (mean)"]
        res = [rep["baseline"], r["key_all"]] + list(r["key_single"].values()) + [r["energy_matched_nonkey"]["result"],
               {k: r["random_nonkey"][k]["mean"] for k in rep["baseline"]}]
        cols = ["tab:gray", "tab:red"] + ["tab:orange"] * len(r["key_single"]) + ["tab:blue", "tab:cyan"]
        for j, (k, lab) in enumerate((("val_acc", "validation accuracy"), ("val_loss", "validation loss"), ("val_margin_mean", "mean correct-logit margin"))):
            vals = [x[k] for x in res]
            ax[row, j].bar(range(len(vals)), vals, color=cols)
            ax[row, j].set_xticks(range(len(vals)), names, rotation=45, ha="right", fontsize=8)
            ax[row, j].set_title(f"{space}-space ablation: {lab}", fontsize=9)
            if k == "val_loss":
                ax[row, j].set_yscale("log")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)
