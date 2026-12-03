"""Train one sequence (induction-head) model, or continue one.
Usage: python scripts/run_seq.py configs/seq_student.yaml [section.key=value ...]
       python scripts/run_seq.py --resume RUN_DIR train.steps=12000 [section.key=value ...]
       python scripts/run_seq.py --fork SRC_DIR --at 6000 train.run_dir=NEW_DIR train.steps=12000 train.lr=3e-3
KD student example: ... train.loss=kd train.teacher_dir=results/seq/teacher train.run_dir=results/seq/student_kd
--resume continues RUN_DIR from its latest checkpoint with optimizer state, using the run's own config plus the
overrides (at least a larger train.steps), and replays the data stream so the continuation is exact. Changed
hyperparameters (lr, weight decay, betas) apply from the resume step. --fork branches SRC_DIR at checkpoint --at into
NEW_DIR (given as train.run_dir=...) and continues it there; SRC_DIR is untouched."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.seq_train import load_seq_config, train_seq

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("args", nargs="*", help="config path then overrides; with --resume, overrides only")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    ap.add_argument("--fork", default=None, metavar="SRC_DIR")
    ap.add_argument("--at", type=int, default=None, help="checkpoint step to fork from")
    a = ap.parse_args()
    if a.fork:
        from src.seq_train import fork_run
        dst = next(o.split("=", 1)[1] for o in a.args if o.startswith("train.run_dir="))
        fork_run(a.fork, dst, a.at)
        base = json.load(open(os.path.join(dst, "run_info.json")))["config"]
        _, rows, summary = train_seq(load_seq_config(None, a.args, base=base), resume=True)
    elif a.resume:
        base = json.load(open(os.path.join(a.resume, "run_info.json")))["config"]
        cfg = load_seq_config(None, a.args + [f"train.run_dir={a.resume}"], base=base)
        _, rows, summary = train_seq(cfg, resume=True)
    else:
        _, rows, summary = train_seq(load_seq_config(a.args[0], a.args[1:]))
    print(json.dumps({"milestones": summary["milestones"], "final_gap": summary["final"]["gap"],
                      "final_loss": summary["final"]["loss"], "train_time_s": summary["cost"]["student_train_time_s"]}, indent=2))
