"""Plot natural-language (text-mode) runs from their online metrics, against training tokens on a linear axis (as in
Olsson et al. 2022). Works while runs are still training.
Usage: python scripts/plot_text_progress.py OUT.png RUN_DIR [RUN_DIR ...] [--xmax BILLIONS]
  (the first run gets per-head detail; --xmax limits the x-axis, e.g. to compare a young run with an older one)
Panels: text loss; text ICL score (story position, late minus early; negative = in-context learning); paired probe
gap (repeated random tokens vs shuffled control); per-head layer-0 previous-token scores; per-head layer-1 induction
scores; probe loss on aligned repeats vs the shuffled control (first run). If RUN_DIR/text_repeat.jsonl exists
(scripts/text_repeat_probe.py) or the metrics carry the repeated-text probe, a third row shows it: induction and copy
gaps on repeated real text, per-head layer-1 prefix-matching scores on it, and its three losses (first run).
Text loss is not directly comparable across vocabularies: a compact vocabulary merges rare tokens into UNK."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]     # fixed categorical order (one per run)
INK, MUTED = "#2b2b2b", "#8a8a85"


def load(run, xmax=None):
    rows = [json.loads(l) for l in open(os.path.join(run, "metrics.jsonl"))]
    tc = json.load(open(os.path.join(run, "run_info.json")))["config"]
    tok_per_step = tc["train"]["batch_size"] * tc["data"]["seq_len"]
    if xmax:
        rows = [r for r in rows if r["step"] * tok_per_step / 1e9 <= xmax]
    return rows, [r["step"] * tok_per_step / 1e9 for r in rows], tc


def rep_rows(run, rows):
    if "text_rep_ind_gap" in rows[-1]:
        return [r for r in rows if "text_rep_ind_gap" in r]
    p = os.path.join(run, "text_repeat.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def label(run, tc):
    m = tc["model"]
    return (f"{os.path.basename(run.rstrip('/'))} (d{m['d_model']}, vocab {tc['data']['vocab']}, "
            f"{'LN' if m.get('layer_norm') else 'no LN'}, lr {tc['train']['lr']:g})")


if __name__ == "__main__":
    args = sys.argv[1:]
    xmax = None
    if "--xmax" in args:
        k = args.index("--xmax")
        xmax = float(args[k + 1])
        args = args[:k] + args[k + 2:]
    out, runs = args[0], args[1:]
    fig, ax = plt.subplots(3, 3, figsize=(17, 13.5))
    ax = ax.ravel()
    for i, run in enumerate(runs):
        rows, x, tc = load(run, xmax)
        c, name = COLORS[i], label(run, tc)
        ax[0].plot(x, [r["text_loss"] for r in rows], color=c, lw=2, label=name)
        ax[1].plot(x, [r["text_icl"] for r in rows], color=c, lw=2, label=name)
        ax[2].plot(x, [r["gap"] for r in rows], color=c, lw=2, label=name)
        if i == 0:
            n_h = len(rows[0]["prev_token_scores"][0])
            for h in range(n_h):
                ax[3].plot(x, [r["prev_token_scores"][0][h] for r in rows], color=c, lw=0.8, alpha=0.55,
                           label=f"{name}: each head" if h == 0 else None)
                ax[4].plot(x, [r["induction_scores"][1][h] for r in rows], color=c, lw=0.8, alpha=0.55,
                           label=f"{name}: each head" if h == 0 else None)
            ax[5].plot(x, [r["loss_induction"] for r in rows], color=c, lw=2, label="aligned repeats")
            ax[5].plot(x, [r["loss_control_matched"] for r in rows], color=MUTED, lw=2, label="shuffled control")
        else:
            ax[3].plot(x, [r["max_prev_token_l0"] for r in rows], color=c, lw=2, label=f"{name}: best head")
            ax[4].plot(x, [r["max_induction_l1plus"] for r in rows], color=c, lw=2, label=f"{name}: best head")
        rp = rep_rows(run, rows)
        tps = tc["train"]["batch_size"] * tc["data"]["seq_len"]
        if xmax:
            rp = [r for r in rp if r["step"] * tps / 1e9 <= xmax]
        if rp:
            xr = [r["step"] * tps / 1e9 for r in rp]
            ax[6].plot(xr, [r["text_rep_ind_gap"] for r in rp], color=c, lw=2, label=f"{name}: induction (order)")
            ax[6].plot(xr, [r["text_rep_copy_gap"] for r in rp], color=c, lw=1.2, ls="--", label=f"{name}: copy (tokens)")
            if i == 0:
                for h in range(len(rp[0]["text_rep_ind_scores"][1])):
                    ax[7].plot(xr, [r["text_rep_ind_scores"][1][h] for r in rp], color=c, lw=0.9, alpha=0.6,
                               label=f"{name}: each head" if h == 0 else None)
                for key, col, lab in (("fresh", MUTED, "after other text"), ("shuffled", COLORS[3], "after shuffled copy"),
                                      ("repeat", c, "after exact copy")):
                    ax[8].plot(xr, [r[f"text_rep_loss_{key}"] for r in rp], color=col, lw=2, label=lab)
            else:
                ax[7].plot(xr, [r["text_rep_max_ind_l1plus"] for r in rp], color=c, lw=2, label=f"{name}: best head")
    titles = ["Text loss (validation, nats)", "Text ICL score (loss at story pos 150-400 minus 10-30)",
              "Probe induction gap (shuffled minus aligned, nats)", "Layer-0 previous-token score per head",
              "Layer-1 induction (prefix-matching) score per head", f"Probe loss, second half: {os.path.basename(runs[0].rstrip('/'))}",
              "Repeated real text: gain from order vs from tokens (nats)", "Repeated real text: layer-1 prefix-matching per head",
              f"Repeated real text, loss on 2nd copy: {os.path.basename(runs[0].rstrip('/'))}"]
    for a, t in zip(ax, titles):
        a.set_title(t, fontsize=11, color=INK, loc="left")
        a.set_xlabel("training tokens (billions)", color=MUTED)
        a.grid(True, color="#e6e5e0", lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(MUTED)
        a.tick_params(colors=MUTED)
        a.legend(fontsize=8, frameon=False, labelcolor=INK)
    ax[0].set_ylim(1.0, 5.0)
    ax[1].axhline(0, color=MUTED, lw=0.8)
    ax[2].axhline(0, color=MUTED, lw=0.8)
    ax[6].axhline(0, color=MUTED, lw=0.8)
    for a in (ax[3], ax[4], ax[7]):
        a.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("wrote", out)
