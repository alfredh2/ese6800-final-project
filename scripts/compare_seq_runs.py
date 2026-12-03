"""Compare sequence runs: milestones, trajectories at selected steps, final per-head roles, and a figure.
Usage: python scripts/compare_seq_runs.py OUT_PREFIX RUN_DIR [RUN_DIR ...]
Writes OUT_PREFIX.md and OUT_PREFIX.png. Milestones come from the online metrics (no attribution): the gap milestone
is reported relative to each run's own final gap (as in summary.json) and at a fixed absolute threshold
(GAP_ABS nats), which does not depend on when a run stops."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.analysis.progress import first_sustained

GAP_ABS, WINDOW = 2.0, 100
STEPS = [0, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000]


def load(run):
    rows = [json.loads(l) for l in open(os.path.join(run, "metrics.jsonl"))]
    return rows, json.load(open(os.path.join(run, "summary.json")))


def fmt(v, f="%.2f"):
    return "—" if v is None else (f % v if isinstance(v, float) else str(v))


if __name__ == "__main__":
    out, runs = sys.argv[1], sys.argv[2:]
    data = {os.path.basename(r.rstrip("/")): load(r) for r in runs}
    L = ["# Sequence-run comparison", "", f"Window {WINDOW} steps; absolute gap threshold {GAP_ABS} nats.", "",
         f"| run | final loss | final gap | lookup solved | icl (50% own gap) | gap >= {GAP_ABS:.1f} | icl_raw | induction_attn | prev_token | lookup | lag_attn |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, (rows, s) in data.items():
        ms, f = s["milestones"], rows[-1]
        gabs = first_sustained(rows, lambda r: r["gap"] >= GAP_ABS, WINDOW)
        L.append(f"| {name} | {f['loss']:.3f} | {f['gap']:.2f} | {fmt(f.get('lookup_solved'))} | {fmt(ms['icl'])} | {fmt(gabs)} | "
                 f"{fmt(ms['icl_raw'])} | {fmt(ms['induction_attn'])} | {fmt(ms['prev_token'])} | {fmt(ms.get('lookup'))} | {fmt(ms.get('lag_attn'))} |")
    L += ["", "## Trajectories (gap / lookup_solved / L0 prev-token total / max L1 induction)", "",
          "| step | " + " | ".join(data) + " |", "|---|" + "---|" * len(data)]
    for st in STEPS:
        cells = []
        for rows, _ in data.values():
            r = next((x for x in rows if x["step"] == st), None)
            cells.append("—" if r is None else "%.2f / %s / %.2f / %.2f" % (
                r["gap"], fmt(r.get("lookup_solved")), r.get("prev_token_total_l0", sum(r["prev_token_scores"][0])),
                r["max_induction_l1plus"]))
        L.append(f"| {st} | " + " | ".join(cells) + " |")
    L += ["", "## Final per-head roles", "",
          "prev = previous-token score on induction sequences; ind = induction (prefix-matching) score; lag = lag score on lookup sequences.", ""]
    for name, (rows, _) in data.items():
        r = rows[-1]
        L += [f"**{name}**", "", "| head | prev | ind | lag |", "|---|---|---|---|"]
        for l, (p, i) in enumerate(zip(r["prev_token_scores"], r["induction_scores"])):
            lag = r.get("lag_scores", [[None] * len(p)] * len(r["prev_token_scores"]))[l]
            for h in range(len(p)):
                L.append(f"| L{l}H{h} | {p[h]:.2f} | {i[h]:.2f} | {fmt(lag[h])} |")
        L.append("")
    open(out + ".md", "w").write("\n".join(L) + "\n")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, (rows, _) in data.items():
        st = [r["step"] for r in rows]
        ax[0].plot(st, [r["gap"] for r in rows], label=name)
        if "lookup_solved" in rows[0]:
            ax[1].plot(st, [r["lookup_solved"] for r in rows], label=name)
        ax[2].plot(st, [r["loss"] for r in rows], label=name)
    for a, t in zip(ax, ["paired induction gap (nats)", "lookup solved (1 - loss / ln V)", "loss on induction sequences"]):
        a.set_title(t); a.set_xlabel("step"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out + ".png", dpi=110)
    print("\n".join(L))
