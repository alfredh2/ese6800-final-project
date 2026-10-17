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
