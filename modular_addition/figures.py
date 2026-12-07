"""Report figures 1 and 4, and the modular-addition numbers quoted in the text.

  python modular_addition/figures.py                                                # from the tracked report data
  python modular_addition/figures.py --analysis results/modular_addition/analysis.json   # from your own runs

  Fig. 1  teacher_seed0: embedding energy per Fourier frequency (key frequencies in red) and validation accuracy with
          the key frequencies removed from the embedding, random non-key frequencies removed, or only key kept
  Fig. 4  student FLOPs to 95% validation accuracy, mean over the five frequency-loss pairs, for KD T = 8, KD T = 8 +
          key-frequency loss, KD T = 8 + random-frequency loss and teacher-only softening (T_s = 2, T_t = 16)"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

REPORT_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_data", "analysis.json")
C = {"T8": "#1b9e77", "tonly": "#7570b3", "key": "#d62728", "rand": "#bbbbbb"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default=REPORT_DATA, help="analysis.json of analyze.py (default: the tracked report data)")
    ap.add_argument("--out", default="figures", help="output directory")
    a = ap.parse_args()
    A = json.load(open(a.analysis))
    from analyze import report
    report(A)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
                         "axes.titlesize": 17, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, name + ".png"), dpi=200)
        fig.savefig(os.path.join(a.out, name + ".pdf"))
        plt.close(fig)
        print("wrote", os.path.join(a.out, name + ".{pdf,png}"))

    # Fig. 1: Fourier identification and causal validation (teacher_seed0)
    F = A["fig1"]
    spec, key = np.array(F["embedding_spectrum"]), F["key"]
    ks = np.arange(1, len(spec) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax[0].bar(ks, spec, color=["#d62728" if k in key else "#9ecae1" for k in ks])
    for k in key:
        ax[0].annotate(str(k), (k, spec[k - 1]), ha="center", va="bottom", fontsize=14, color="#d62728")
    ax[0].set_xlabel("Fourier frequency k"); ax[0].set_ylabel("embedding energy share"); ax[0].set_title("Teacher frequencies")
    v = F["val_acc"]
    vals = [v["intact"], v["remove_key"], v["remove_random"], v["keep_only_key"]]
    ax[1].bar(range(4), vals, color=["#7f7f7f", "#d62728", "#9ecae1", "#1b9e77"])
    for i, x in enumerate(vals):
        ax[1].text(i, x + 0.02, f"{x:.3f}", ha="center", fontsize=14)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["intact", "remove\nkey", "remove\nrandom", "keep\nonly key"], fontsize=13)
    ax[1].set_ylim(0, 1.15); ax[1].set_ylabel("validation accuracy"); ax[1].set_title("Ablation")
    save(fig, "fig1_fourier_circuits")

    # Fig. 4: frequency-guided KD
    R = A["efficiency"]["conditions"]
    items = [("kd_T8", "KD T=8", C["T8"]), ("kd_T8_key", "+ key\nfrequency", C["key"]),
             ("kd_T8_random", "+ random\nfrequency", C["rand"]), ("teacher_only", "teacher-\nonly", C["tonly"])]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    v = [R[k]["mean_flops"] / 1e12 for k, _, _ in items]
    ax.bar(range(len(items)), v, color=[c for *_, c in items])
    for i in range(len(items)):
        ax.text(i, v[i] + .05, f"{v[i]:.2f}", ha="center", fontsize=14)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([n for _, n, _ in items], fontsize=13.5)
    ax.set_ylabel("student FLOPs (x1e12)")
    fl = R["kd_T8_key"]["mean_flops"] / R["kd_T8"]["mean_flops"] - 1
    wc = R["kd_T8_key"]["mean_wallclock_s"] / R["kd_T8"]["mean_wallclock_s"] - 1
    ax.set_ylim(0, 4.8)
    ax.text(0.5, 0.94, f"Key-frequency alignment vs tuned KD:  {fl:+.0%} student FLOPs, {wc:+.0%} wall-clock",
            transform=ax.transAxes, ha="center", fontsize=13, bbox=dict(boxstyle="round", fc="#fff3cd", ec="#d62728"))
    ax.set_title("Frequency-guided KD (5-pair pilot)", fontsize=16)
    save(fig, "fig4_frequency_kd")
