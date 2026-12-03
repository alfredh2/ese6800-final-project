"""Post-hoc checkpoint sweep with a fixed circuit (selected at the final checkpoint unless given).
Usage: python scripts/analyze_seq_run.py RUN_DIR [--reference-from TEACHER_DIR] [--circuit 0,1 1,3] [--mode mean|zero]"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.analysis.seq_runs import final_gap, sweep_run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--reference-from", default=None, help="run whose final paired gap defines 100%% (e.g. the teacher)")
    ap.add_argument("--circuit", nargs="*", default=None, help="heads as layer,head")
    ap.add_argument("--mode", default="mean", choices=["mean", "zero"])
    a = ap.parse_args()
    circuit = [tuple(int(x) for x in c.split(",")) for c in a.circuit] if a.circuit else None
    ref = final_gap(a.reference_from) if a.reference_from else None
    _, ms = sweep_run(a.run_dir, circuit, ref, mode=a.mode)
    print(json.dumps(ms, indent=2))
