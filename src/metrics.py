"""Metric logging (JSONL + CSV) and sustained-threshold convergence detection."""
import csv
import json
import os


class MetricsLogger:
    def __init__(self, run_dir):
        self.jsonl_path = os.path.join(run_dir, "metrics.jsonl")
        self.csv_path = os.path.join(run_dir, "metrics.csv")
        self.rows = []

    def log(self, row):
        self.rows.append(row)
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def write_csv(self):
        if not self.rows:
            return
        with open(self.csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            w.writeheader()
            w.writerows(self.rows)


def first_sustained_step(steps, accs, target, sustain):
    """First step starting a run of `sustain` consecutive evals with acc >= target.
    Returns None if never reached (never fabricate a convergence step)."""
    run = 0
    for i, a in enumerate(accs):
        run = run + 1 if a >= target else 0
        if run >= sustain:
            return steps[i - sustain + 1]
    return None


def first_sustained_by_window(steps, accs, target, window=400):
    """First eval step that starts an uninterrupted run of evals with acc >= target spanning at least `window` steps.
    Equals first_sustained_step(sustain=5) for 100-step eval spacing, and is consistent when eval spacing varies
    (dense early evaluation). None if never reached."""
    start = None
    for s, a in zip(steps, accs):
        if a >= target:
            start = s if start is None else start
            if s - start >= window:
                return start
        else:
            start = None
    return None
