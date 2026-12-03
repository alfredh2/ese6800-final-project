"""Run the repeated-text induction probe (src.analysis.text.text_repeat_progress) post hoc on a text run's checkpoints,
e.g. runs trained before the probe joined the online evaluation. Writes RUN_DIR/text_repeat.jsonl (one row per
checkpoint) and prints a table.
Usage: python scripts/text_repeat_probe.py RUN_DIR [--points 60] [--n 32] [--device cuda]
  --points  evaluate about this many checkpoints, evenly spread over the run (always the first and last)
The probe batch uses the run's eval_seed + 3, the same batch the online evaluation uses."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.analysis.loading import checkpoint_steps
from src.analysis.text import text_repeat_progress
from src.seq_train import load_seq_model, run_seq_config
from src.text_data import text_repeat_batch

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--points", type=int, default=60)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    cfg = run_seq_config(a.run)
    steps = checkpoint_steps(a.run)
    if len(steps) > a.points:
        idx = sorted({round(i * (len(steps) - 1) / (a.points - 1)) for i in range(a.points)})
        steps = [steps[i] for i in idx]
    batch = text_repeat_batch(cfg.data, a.n, torch.Generator().manual_seed(cfg.train.eval_seed + 3), a.device)
    out = os.path.join(a.run, "text_repeat.jsonl")
    print(f"{'step':>7} {'fresh':>6} {'shuf':>6} {'repeat':>6} {'copy':>6} {'ind':>6} {'prevL0':>6} {'indL1':>6}")
    with open(out, "w") as f:
        for s in steps:
            m, _ = load_seq_model(a.run, s, device=a.device)
            r = dict(step=s, **text_repeat_progress(m, batch))
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{s:>7} {r['text_rep_loss_fresh']:6.2f} {r['text_rep_loss_shuffled']:6.2f} "
                  f"{r['text_rep_loss_repeat']:6.2f} {r['text_rep_copy_gap']:+6.2f} {r['text_rep_ind_gap']:+6.2f} "
                  f"{r['text_rep_max_prev_l0']:6.2f} {r['text_rep_max_ind_l1plus']:6.2f}", flush=True)
    print("wrote", out)
