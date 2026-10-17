import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_rows(run_dir):
    return [json.loads(l) for l in open(f"{run_dir}/metrics.jsonl")]


def plot_curves(run_dir, out_path, title="", conv_step=None):
    rows = load_rows(run_dir)
    s = [r["step"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, lbl in (("train", "train"), ("val", "validation")):
        ax[0].plot(s, [r[f"{key}_acc"] for r in rows], label=lbl)
        ax[1].plot(s, [r[f"{key}_loss"] for r in rows], label=lbl)
    ax[0].set_ylabel("accuracy"); ax[1].set_ylabel("cross-entropy loss"); ax[1].set_yscale("log")
    for a in ax:
        a.set_xlabel("optimization step"); a.set_xscale("symlog", linthresh=100); a.set_xlim(left=0); a.legend()
        if conv_step is not None:
            a.axvline(conv_step, color="gray", ls="--", lw=1)
    ax[0].set_title(title)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_comparison(run_dirs, out_path):
    """run_dirs: {label: run_dir}. Train/val accuracy and loss for all runs on shared axes."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = ["tab:blue", "tab:red", "tab:green"]
    for c, (name, d) in zip(colors, run_dirs.items()):
        rows = load_rows(d)
        s = [r["step"] for r in rows]
        for key, ls in (("train", "--"), ("val", "-")):
            ax[0].plot(s, [r[f"{key}_acc"] for r in rows], ls, color=c, label=f"{name} {key}")
            ax[1].plot(s, [r[f"{key}_loss"] for r in rows], ls, color=c, label=f"{name} {key}")
    ax[0].set_ylabel("accuracy"); ax[1].set_ylabel("cross-entropy loss (CE only)"); ax[1].set_yscale("log")
    for a in ax:
        a.set_xlabel("optimization step"); a.set_xscale("symlog", linthresh=100); a.set_xlim(left=0); a.legend()
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
