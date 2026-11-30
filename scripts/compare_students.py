"""Compare student arms (several seeds each) on circuit formation and final capability, in steps, tokens, FLOPs and
wall-clock time.
Usage: python scripts/compare_students.py ce=results/text/stu_ce,results/text/stu_ce_s1 \
           bsched=results/text/stu_bsched,results/text/stu_bsched_s1 kd=results/text/stu_kd --plot OUT.png
For every run and threshold, the first evaluation at which the metric reaches it:
  step, tokens, FLOPs  = the logged train_flops, which already include a live KD teacher and the one-off FLOPs
                         (cost.teacher_oneoff_flops, e.g. the teacher's window scoring for a priority schedule)
  time (min)           = wall-clock elapsed_s (training + evaluation, same eval schedule in every arm) + one-off
                         seconds (the priority file's "seconds", or --oneoff-s FILE=SECONDS for files written before
                         that key existed)
Arms print the mean over their runs (and min-max when there are several). Runs that never reach a threshold count as
missing (shown as n/N reached)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.seq_train import run_seq_config

THRESH = [("max_induction_l1plus", 0.3, "L1 prefix-match >= 0.3"), ("text_rep_ind_gap", 0.2, "induction gain >= 0.2"),
          ("text_rep_ind_gap", 0.3, "induction gain >= 0.3"), ("max_prev_token_l0", 0.5, "prev-token >= 0.5")]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def load(run, oneoff_s):
    rows = [json.loads(l) for l in open(os.path.join(run, "metrics.jsonl"))]
    s = json.load(open(os.path.join(run, "summary.json"))) if os.path.exists(os.path.join(run, "summary.json")) else {}
    tc = run_seq_config(run).train
    flops0 = s.get("cost", {}).get("teacher_oneoff_flops", 0.0)
    secs0 = 0.0
    if tc.priority_file:  # path relative to the repository root, like the run itself
        pz = np.load(tc.priority_file) if os.path.exists(tc.priority_file) else {}
        secs0 = float(pz["seconds"]) if "seconds" in pz else oneoff_s.get(os.path.basename(tc.priority_file), 0.0)
        if not s:  # unfinished run: no cost summary yet
            flops0 = float(pz["flops"]) if "flops" in pz else 0.0
    tok = tc.batch_size * run_seq_config(run).data.seq_len
    step = np.array([r["step"] for r in rows])
    out = dict(step=step, tokens=step * tok, flops=np.array([r["train_flops"] for r in rows], dtype=float),
               time=(np.array([r["elapsed_s"] for r in rows]) + secs0) / 60, rows=rows, secs0=secs0, flops0=flops0,
               done=bool(s))
    for k in ("text_loss", "text_rep_ind_gap", "max_induction_l1plus", "max_prev_token_l0"):
        out[k] = np.array([r.get(k, np.nan) for r in rows], dtype=float)
    return out


def first(d, key, v):
    i = np.nonzero(d[key] >= v)[0]
    return None if len(i) == 0 else int(i[0])


def fmt(vals, f):
    v = [x for x in vals if x is not None]
    if not v:
        return f"{'never':>22}"
    s = f(np.mean(v)) + (f" [{f(min(v))}-{f(max(v))}]" if len(v) > 1 else "")
    return f"{s:>22}" + ("" if len(v) == len(vals) else f" ({len(v)}/{len(vals)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="name=run_dir[,run_dir...]")
    ap.add_argument("--oneoff-s", nargs="*", default=[], help="priority file basename=seconds")
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    oneoff = {k: float(v) for k, v in (x.split("=") for x in a.oneoff_s)}
    arms = [(n, [load(r, oneoff) for r in rs.split(",")]) for n, rs in (x.split("=", 1) for x in a.arms)]
    for n, runs in arms:
        print(f"{n}: {len(runs)} run(s); one-off {runs[0]['flops0']:.2e} FLOPs, {runs[0]['secs0'] / 60:.1f} min; "
              f"finished {sum(r['done'] for r in runs)}/{len(runs)}")
    for key, v, label in THRESH:
        print(f"\n{label}\n{'arm':<10}{'step':>22}{'tokens (M)':>22}{'FLOPs (1e15)':>22}{'time (min)':>22}")
        for n, runs in arms:
            idx = [first(r, key, v) for r in runs]
            get = lambda f: [None if i is None else r[f][i] for r, i in zip(runs, idx)]
            print(f"{n:<10}{fmt(get('step'), lambda x: f'{x:.0f}')}{fmt(get('tokens'), lambda x: f'{x / 1e6:.0f}')}"
                  f"{fmt(get('flops'), lambda x: f'{x / 1e15:.1f}')}{fmt(get('time'), lambda x: f'{x:.1f}')}")
    print(f"\nfinal (last evaluation)\n{'arm':<10}{'step':>22}{'text loss':>22}{'induction gain':>22}"
          f"{'FLOPs (1e15)':>22}{'time (min)':>22}")
    for n, runs in arms:
        last = lambda f: [r[f][-1] for r in runs]
        print(f"{n:<10}{fmt(last('step'), lambda x: f'{x:.0f}')}{fmt(last('text_loss'), lambda x: f'{x:.3f}')}"
              f"{fmt(last('text_rep_ind_gap'), lambda x: f'{x:+.3f}')}{fmt(last('flops'), lambda x: f'{x / 1e15:.1f}')}"
              f"{fmt(last('time'), lambda x: f'{x:.1f}')}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [("tokens", "tokens (M)", 1e6), ("flops", "FLOPs incl. one-off (1e15)", 1e15), ("time", "wall-clock incl. one-off (min)", 1)]
        ys = [("text_rep_ind_gap", "induction gain on repeated text (nats)"), ("max_induction_l1plus", "best L1 prefix-matching score"),
              ("text_loss", "text loss")]
        fig, ax = plt.subplots(len(ys), len(xs), figsize=(15, 11), squeeze=False)
        for i, (yk, yl) in enumerate(ys):
            for j, (xk, xl, sc) in enumerate(xs):
                g = ax[i, j]
                for c, (n, runs) in zip(COLORS, arms):
                    for k, r in enumerate(runs):
                        g.plot(r[xk] / sc, r[yk], color=c, lw=2 if k == 0 else 1.2, alpha=1 if k == 0 else 0.6,
                               label=f"{n} ({len(runs)})" if k == 0 else None)
                g.set_xlabel(xl)
                g.set_ylabel(yl)
                g.grid(color="#e5e5e5", lw=0.6)
                g.spines[["top", "right"]].set_visible(False)
                if yk == "text_loss":
                    g.set_ylim(2.2, 3.0)
                else:  # formation happens early: show up to step 10,000
                    g.set_xlim(0, max(r[xk][r["step"] <= 10000][-1] for _, rs in arms for r in rs) / sc)
        ax[0, 0].legend(frameon=False, title="arm (runs)")
        fig.suptitle("Student arms: circuit formation and text loss against tokens, FLOPs and wall-clock "
                     "(thick = seed 0, thin = other seeds)", x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=110)
        print("wrote", a.plot)
