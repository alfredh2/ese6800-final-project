"""Plot training trajectories of sequence runs from their online metrics (works while runs are still training).
Usage: python scripts/plot_seq_progress.py OUT.png RUN_DIR [RUN_DIR ...]
Panels: paired induction gap (symlog), lookup solved, loss on induction sequences, layer-0 previous-token score
(summed over heads), best lag-head score in layer 0 (dashed) and layer 1 (solid), best layer-1 induction score."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows_of(run):
    return [json.loads(l) for l in open(os.path.join(run, "metrics.jsonl"))]


if __name__ == "__main__":
    out, runs = sys.argv[1], sys.argv[2:]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    ax = ax.ravel()
    for run in runs:
        rows = rows_of(run)
        name = os.path.basename(run.rstrip("/"))
        st = [r["step"] for r in rows]
        line, = ax[0].plot(st, [r["gap"] for r in rows], label=f"{name} ({st[-1]})")
        col = line.get_color()
        if "lookup_solved" in rows[0]:
            ax[1].plot(st, [r["lookup_solved"] for r in rows], color=col, label=name)
            ax[4].plot(st, [max(r["lag_scores"][1]) for r in rows], color=col, label=f"{name} L1")
            ax[4].plot(st, [max(r["lag_scores"][0]) for r in rows], color=col, ls="--", lw=1)
        ax[2].plot(st, [r["loss"] for r in rows], color=col, label=name)
        ax[3].plot(st, [sum(r["prev_token_scores"][0]) for r in rows], color=col, label=name)
        ax[5].plot(st, [r["max_induction_l1plus"] for r in rows], color=col, label=name)
    ax[0].set_yscale("symlog", linthresh=0.05)
    ax[0].axhline(2.0, color="k", lw=0.6, ls=":")
    titles = ["paired induction gap (nats, symlog; dotted = 2-nat threshold)", "lookup solved (1 = optimal)",
              "loss on induction sequences", "layer-0 previous-token score (sum over heads)",
              "best lag-head score: layer 1 (solid), layer 0 (dashed)", "best layer-1 induction (prefix-matching) score"]
    for a, t in zip(ax, titles):
        a.set_title(t, fontsize=10)
        a.set_xlabel("step")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=105)
    print(out)
