"""Watch sequence runs while they train: one line per run with progress, ETA and the key progress measures.
Usage: python scripts/watch_seq_runs.py RUN_DIR [RUN_DIR ...] [--reference RUN_DIR] [--every SECONDS]
  --reference  a finished run (e.g. the noise control) whose induction gap at the same step is shown alongside
  --every      refresh every N seconds until all runs reach their budget (default: print once)
Columns: gap = paired induction gap (nats; the noise control passes 2 at ~step 1,900); ref = the reference run's gap
at the same step; solved = lookup score (1 = optimal); prevL0 sum / max = summed (0..n_heads) and best (0..1) previous-token score of the layer-0 heads on
induction sequences; lag L0/L1 = best lag-head score per layer on lookup sequences; indL1 = best induction score."""
import argparse
import json
import os
import time


def rows_of(run):
    p = os.path.join(run, "metrics.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def at(rows, step):
    best = None
    for r in rows:
        if r["step"] <= step:
            best = r
    return best


def line(run, ref_rows):
    rows = rows_of(run)
    if not rows:
        return f"{os.path.basename(run):<18} (no metrics yet)"
    info = json.load(open(os.path.join(run, "run_info.json")))
    budget = info["config"]["train"]["steps"]
    start = info.get("resumes", [{}])[-1].get("from_step", 0) if info.get("resumes") else 0
    r = rows[-1]
    wall = os.path.getmtime(os.path.join(run, "metrics.jsonl")) - os.path.getmtime(os.path.join(run, "run_info.json"))
    done = r["step"] - start
    rate = done / wall * 60 if wall > 0 and done > 0 else float("nan")
    eta = (budget - r["step"]) / rate if rate == rate and rate > 0 else float("nan")
    ref = at(ref_rows, r["step"]) if ref_rows else None
    lag = r.get("lag_scores")
    fmt = lambda v: "   -" if v is None else f"{v:4.2f}"
    text = (f"text loss {r['text_loss']:5.2f}  text ICL {r['text_icl']:+5.2f} | " if "text_loss" in r else "")
    return (f"{os.path.basename(run):<18} {r['step']:>6}/{budget:<6} {rate:5.0f}/min  ETA {eta:5.1f} min | {text}"
            f"gap {r['gap']:5.2f}  ref {fmt(ref['gap'] if ref else None)} | solved {fmt(r.get('lookup_solved'))} | "
            f"prevL0 sum {sum(r['prev_token_scores'][0]):4.2f} max {max(r['prev_token_scores'][0]):4.2f}  lag L0/L1 {fmt(max(lag[0]) if lag else None)}/"
            f"{fmt(max(lag[1]) if lag else None)}  indL1 {r['max_induction_l1plus']:4.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--every", type=float, default=0)
    a = ap.parse_args()
    ref_rows = rows_of(a.reference) if a.reference else []
    while True:
        print(time.strftime("%H:%M:%S"))
        for run in a.runs:
            print("  " + line(run, ref_rows))
        finished = all(rows_of(r) and rows_of(r)[-1]["step"] >= json.load(open(os.path.join(r, "run_info.json")))["config"]["train"]["steps"]
                       for r in a.runs)
        if not a.every or finished:
            break
        time.sleep(a.every)
